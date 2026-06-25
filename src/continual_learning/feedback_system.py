import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

DB_FILE = "feedback_db.json"


def load_feedback() -> List[Dict]:
    """Load all feedback entries from the JSON database."""
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_feedback(entry: Dict) -> None:
    """Append a single feedback entry to the JSON database."""
    data = load_feedback()
    data.append(entry)
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def write_feedback(entries: List[Dict]) -> None:
    """Persist the entire feedback collection to the JSON database."""
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=4)


def upsert_feedback_entry(entry: Dict, match_keys: Tuple[str, ...]) -> None:
    """Insert or replace one feedback record identified by a key tuple."""
    data = load_feedback()
    replaced = False

    for idx, existing in enumerate(data):
        if all(existing.get(key) == entry.get(key) for key in match_keys):
            data[idx] = entry
            replaced = True
            break

    if not replaced:
        data.append(entry)

    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def interpret_feedback(text: str) -> str:
    """Map free-text feedback to a normalized label.

    Returns one of: 'incorrect', 'correct', 'manipulated', 'genuine', 'unknown'.
    """
    text = text.lower()

    if "wrong" in text:
        return "incorrect"

    if "correct" in text:
        return "correct"

    if "fake" in text or "manipulated" in text:
        return "manipulated"

    if "real" in text or "genuine" in text:
        return "genuine"

    return "unknown"


def _to_binary_label(entry: Dict) -> Optional[int]:
    """Convert heterogeneous feedback payloads to binary labels.

    Returns 0 for genuine, 1 for manipulated, or None if unavailable.
    """
    if "target_label" in entry:
        try:
            label = int(entry["target_label"])
            if label in (0, 1):
                return label
        except (TypeError, ValueError):
            pass

    if "user_label" in entry:
        try:
            label = int(entry["user_label"])
            if label in (0, 1):
                return label
        except (TypeError, ValueError):
            pass

    for key in ("final_prediction", "prediction", "model_prediction"):
        if key not in entry:
            continue
        value = entry[key]

        if isinstance(value, bool):
            return int(value)

        if isinstance(value, int):
            if value in (0, 1):
                return value
            continue

        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ("genuine", "real"):
                return 0
            if normalized in ("manipulated", "fake"):
                return 1

    feedback_text = entry.get("feedback")
    if isinstance(feedback_text, str):
        normalized = interpret_feedback(feedback_text)
        if normalized == "genuine":
            return 0
        if normalized == "manipulated":
            return 1

    return None


class FeedbackCollector:
    """Collect feedback and write it to JSON storage."""

    def __init__(self, storage_path: str = DB_FILE):
        self.storage_path = storage_path

    def add_feedback(
        self,
        image_path: str,
        user_label: int,
        prediction: int,
        confidence: float,
        explanation: Dict,
        metadata: Dict = None,
    ) -> None:
        entry = {
            "image": image_path,
            "user_label": int(user_label),
            "model_prediction": int(prediction),
            "model_confidence": float(confidence),
            "explanation": explanation or {},
            "metadata": metadata or {},
            "disagreement": int(user_label) != int(prediction),
        }
        save_feedback(entry)

    def get_disagreements(self) -> List[Dict]:
        return [f for f in load_feedback() if f.get("disagreement")]


class ContinualLearner:
    """Lightweight continual-learning loop based on user feedback."""

    def __init__(
        self,
        retrain_interval: int = 50,
        learning_rate: float = 1e-4,
        epochs: int = 1,
        max_samples: int = 64,
    ):
        self.retrain_interval = max(1, int(retrain_interval))
        self.learning_rate = float(learning_rate)
        self.epochs = max(1, int(epochs))
        self.max_samples = max(1, int(max_samples))

    def _collect_training_samples(self) -> List[Tuple[str, int]]:
        samples: List[Tuple[str, int]] = []

        for entry in reversed(load_feedback()):
            if entry.get("record_type") == "user_vote":
                continue
            if entry.get("record_type") == "consensus_feedback" and not entry.get("consensus_reached"):
                continue

            image_path = entry.get("image")
            label = _to_binary_label(entry)

            if not image_path or label is None:
                continue
            if not os.path.exists(image_path):
                continue

            samples.append((image_path, label))
            if len(samples) >= self.max_samples:
                break

        samples.reverse()
        return samples

    def should_retrain(self) -> bool:
        samples = self._collect_training_samples()
        return len(samples) >= self.retrain_interval and len(samples) % self.retrain_interval == 0

    def _extract_fused_features(self, detection_engine, image_path: str) -> torch.Tensor:
        """Extract fused features for one image with frozen feature extractors."""
        device = detection_engine.device
        image, metadata = detection_engine.preprocessor.preprocess(image_path)
        handcrafted = detection_engine.handcrafted_extractor.extract_all(image, metadata)

        image_tensor = torch.from_numpy(image).float()
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
        else:
            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
        image_tensor = image_tensor.to(device)

        with torch.no_grad():
            cnn_features, _ = detection_engine.cnn_extractor(image_tensor, return_maps=False)

            jpeg_ghost_map = None
            if detection_engine.jpeg_ghost_detector is not None:
                jpeg_ghost_map, _ = detection_engine.jpeg_ghost_detector.detect(image)

            prepared = detection_engine.fusion.prepare_features(cnn_features, handcrafted, jpeg_ghost_map)
            prepared = {key: value.to(device) for key, value in prepared.items()}
            fused_features, _ = detection_engine.fusion(prepared)

        return fused_features

    def update_on_sample(self, detection_engine, image_path: str, label: int, steps: int = 8) -> bool:
        """Apply an immediate online update for a single feedback sample."""
        if not os.path.exists(image_path):
            return False
        if int(label) not in (0, 1):
            return False

        device = detection_engine.device
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(detection_engine.classifier.parameters(), lr=self.learning_rate)

        detection_engine.classifier.train()
        detection_engine.fusion.eval()
        detection_engine.cnn_extractor.eval()

        fused_features = self._extract_fused_features(detection_engine, image_path)
        target = torch.tensor([int(label)], dtype=torch.long, device=device)

        for _ in range(max(1, int(steps))):
            logits = detection_engine.classifier(fused_features)
            loss = criterion(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        detection_engine.classifier.eval()
        return True

    def update_from_feedback(self, detection_engine) -> bool:
        samples = self._collect_training_samples()
        if not samples:
            return False

        device = detection_engine.device
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(detection_engine.classifier.parameters(), lr=self.learning_rate)

        detection_engine.classifier.train()
        detection_engine.fusion.eval()
        detection_engine.cnn_extractor.eval()

        trained_steps = 0

        for _ in range(self.epochs):
            for image_path, label in samples:
                fused_features = self._extract_fused_features(detection_engine, image_path)

                logits = detection_engine.classifier(fused_features)
                target = torch.tensor([label], dtype=torch.long, device=device)

                loss = criterion(logits, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                trained_steps += 1

        detection_engine.classifier.eval()
        return trained_steps > 0
