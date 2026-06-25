"""
Colab-ready training script for image forgery detection.

Exports:
- models/pretrained/cnn_extractor.pth
- models/pretrained/classifier.pth
- models/pretrained/fusion.pth

Usage (Google Colab):
1) Place project folder in Colab (or mount Drive and cd into project root)
2) Install requirements
3) Run:
   python train_colab.py --base-dir "Final Dataset" --epochs 12 --batch-size 8
"""

import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.detection_engine.classifier import ForgeryClassifier
from src.detection_engine.multi_cue_fusion import MultiCueFusion
from src.features.cnn_features import DenseNetFeatureExtractor
from src.features.handcrafted_features import HandcraftedFeatureExtractor
from src.features.jpeg_ghost import JPEGGhostDetector
from src.preprocessing.data_preprocessor import DataPreprocessor
from utils.config_loader import load_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Sample:
    image_path: str
    label: int  # 0 genuine, 1 manipulated


class RealFakeDataset(Dataset):
    def __init__(self, samples: Sequence[Sample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        sample = self.samples[idx]
        return sample.image_path, sample.label


def collate_paths(batch: Sequence[Tuple[str, int]]) -> Tuple[List[str], torch.Tensor]:
    paths, labels = zip(*batch)
    return list(paths), torch.tensor(labels, dtype=torch.long)


def build_samples(base_dir: str) -> List[Sample]:
    def has_real_fake_dirs(root: Path) -> bool:
        if not root.exists() or not root.is_dir():
            return False
        names = {p.name.lower() for p in root.iterdir() if p.is_dir()}
        return "real" in names and "fake" in names

    def find_real_fake_root(start: Path, max_depth: int = 4) -> Optional[Path]:
        if not start.exists() or not start.is_dir():
            return None
        if has_real_fake_dirs(start):
            return start

        # Bounded BFS to avoid deep recursive scans.
        queue: List[Tuple[Path, int]] = [(start, 0)]
        while queue:
            cur, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for child in cur.iterdir():
                if not child.is_dir():
                    continue
                if has_real_fake_dirs(child):
                    return child
                queue.append((child, depth + 1))
        return None

    # Candidate roots in priority order.
    candidates = [
        Path(base_dir),
        Path.cwd() / base_dir,
        Path("/content") / base_dir,
        Path("/content/Final Dataset"),
    ]

    resolved_base: Optional[Path] = None
    for cand in candidates:
        found = find_real_fake_root(cand)
        if found is not None:
            resolved_base = found
            break

    if resolved_base is None:
        raise FileNotFoundError(
            "Could not locate dataset root containing 'Real' and 'Fake' folders. "
            f"Tried: {[str(c) for c in candidates]}"
        )

    print(f"Resolved dataset root: {resolved_base}")
    real_dir = resolved_base / "Real"
    fake_dir = resolved_base / "Fake"

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    samples: List[Sample] = []

    for p in real_dir.rglob("*"):
        if p.suffix.lower() in image_exts:
            samples.append(Sample(str(p), 0))

    for p in fake_dir.rglob("*"):
        if p.suffix.lower() in image_exts:
            samples.append(Sample(str(p), 1))

    if not samples:
        raise RuntimeError("No images found in dataset.")

    return samples


def to_image_tensor(img_np: np.ndarray) -> torch.Tensor:
    # img_np is expected as (H, W, C) in [0,1]
    return torch.from_numpy(img_np).float().permute(2, 0, 1)


def maybe_freeze_cnn(cnn_extractor: nn.Module, freeze: bool) -> None:
    for p in cnn_extractor.features.parameters():
        p.requires_grad = not freeze


def move_fusion_to_device(fusion, device: torch.device):
    """
    Move fusion module to device with backward compatibility.
    Supports both nn.Module-based and wrapper-style fusion implementations.
    """
    if hasattr(fusion, "to") and callable(getattr(fusion, "to")):
        try:
            return fusion.to(device)
        except Exception:
            pass

    for attr_name in ("fusion_net", "model", "network"):
        inner = getattr(fusion, attr_name, None)
        if inner is not None and hasattr(inner, "to"):
            setattr(fusion, attr_name, inner.to(device))
            break
    return fusion


def set_fusion_mode(fusion, train: bool) -> None:
    """Set train/eval mode for fusion with compatibility fallbacks."""
    if hasattr(fusion, "train") and callable(getattr(fusion, "train")):
        fusion.train(mode=train)
    else:
        for attr_name in ("fusion_net", "model", "network"):
            inner = getattr(fusion, attr_name, None)
            if inner is not None and hasattr(inner, "train"):
                inner.train(mode=train)
                break


def run_fusion_forward(fusion, prepared: Dict[str, torch.Tensor]):
    """Forward pass through fusion with compatibility fallbacks."""
    if callable(fusion):
        return fusion(prepared)
    if hasattr(fusion, "fuse") and callable(getattr(fusion, "fuse")):
        return fusion.fuse(prepared)
    if hasattr(fusion, "forward") and callable(getattr(fusion, "forward")):
        return fusion.forward(prepared)
    if hasattr(fusion, "fusion_net") and callable(fusion.fusion_net):
        return fusion.fusion_net(prepared)
    raise RuntimeError("Fusion module does not expose a callable forward path.")


def fusion_trainable_params(fusion) -> List[torch.nn.Parameter]:
    """Collect trainable params from whichever fusion variant is available."""
    if hasattr(fusion, "parameters") and callable(getattr(fusion, "parameters")):
        params = list(fusion.parameters())
        if params:
            return params
    for attr_name in ("fusion_net", "model", "network"):
        inner = getattr(fusion, attr_name, None)
        if inner is not None and hasattr(inner, "parameters"):
            params = list(inner.parameters())
            if params:
                return params
    return []


def build_fusion(fusion_cfg: Dict):
    """
    Instantiate MultiCueFusion across different project versions:
    - MultiCueFusion(attention_dim=...)
    - MultiCueFusion(config_dict)
    """
    attention_dim = int(fusion_cfg.get("attention_dim", 256))
    try:
        return MultiCueFusion(attention_dim=attention_dim)
    except TypeError:
        # Older implementations expect the full config dict.
        return MultiCueFusion(fusion_cfg)


def run_epoch(
    loader: DataLoader,
    train: bool,
    device: torch.device,
    preprocessor: DataPreprocessor,
    handcrafted_extractor: HandcraftedFeatureExtractor,
    jpeg_detector: Optional[JPEGGhostDetector],
    cnn_extractor: DenseNetFeatureExtractor,
    fusion: MultiCueFusion,
    classifier: ForgeryClassifier,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    use_jpeg: bool,
) -> Tuple[float, float, float]:
    if train:
        cnn_extractor.train()
        set_fusion_mode(fusion, train=True)
        classifier.train()
    else:
        cnn_extractor.eval()
        set_fusion_mode(fusion, train=False)
        classifier.eval()

    total_loss = 0.0
    all_targets: List[int] = []
    all_preds: List[int] = []
    total_seen = 0

    pbar = tqdm(loader, desc="Train" if train else "Val", leave=False)

    for batch_paths, batch_labels in pbar:
        batch_size = len(batch_paths)
        batch_labels = batch_labels.to(device)

        imgs: List[torch.Tensor] = []
        handcrafted_batch: List[Dict] = []
        jpeg_maps: List[Optional[np.ndarray]] = []

        for img_path in batch_paths:
            img_np, metadata = preprocessor.preprocess(img_path, apply_augmentation=train)
            hc_feats = handcrafted_extractor.extract_all(img_np, metadata)

            jpeg_map = None
            if use_jpeg and jpeg_detector is not None:
                jpeg_map, _ = jpeg_detector.detect(img_np)

            imgs.append(to_image_tensor(img_np))
            handcrafted_batch.append(hc_feats)
            jpeg_maps.append(jpeg_map)

        imgs_tensor = torch.stack(imgs, dim=0).to(device)

        if train and optimizer is not None:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            cnn_features, _ = cnn_extractor(imgs_tensor, return_maps=False)

            fused_features_list = []
            for i in range(batch_size):
                prepared = fusion.prepare_features(
                    cnn_features[i : i + 1],
                    handcrafted_batch[i],
                    jpeg_maps[i],
                )
                prepared = {k: v.to(device) for k, v in prepared.items()}
                fused_i, _ = run_fusion_forward(fusion, prepared)
                fused_features_list.append(fused_i)

            fused_batch = torch.cat(fused_features_list, dim=0)
            logits = classifier(fused_batch)
            loss = criterion(logits, batch_labels)

            if train and optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(cnn_extractor.parameters()) + fusion_trainable_params(fusion) + list(classifier.parameters()), max_norm=1.0)
                optimizer.step()

        total_loss += loss.item() * batch_size
        total_seen += batch_size
        preds = torch.argmax(logits, dim=1)

        all_targets.extend(batch_labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())

        running_loss = total_loss / max(total_seen, 1)
        running_acc = accuracy_score(all_targets, all_preds) * 100.0
        pbar.set_postfix({"loss": f"{running_loss:.4f}", "acc": f"{running_acc:.2f}%"})

    avg_loss = total_loss / max(total_seen, 1)
    avg_acc = accuracy_score(all_targets, all_preds) * 100.0
    avg_f1 = f1_score(all_targets, all_preds, zero_division=0) * 100.0
    return avg_loss, avg_acc, avg_f1


def save_checkpoints(
    output_dir: str,
    cnn_extractor: DenseNetFeatureExtractor,
    classifier: ForgeryClassifier,
    fusion: MultiCueFusion,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    cnn_path = os.path.join(output_dir, "cnn_extractor.pth")
    clf_path = os.path.join(output_dir, "classifier.pth")
    fusion_path = os.path.join(output_dir, "fusion.pth")

    torch.save(cnn_extractor.state_dict(), cnn_path)
    torch.save(classifier.state_dict(), clf_path)
    if hasattr(fusion, "fusion_net") and hasattr(fusion.fusion_net, "state_dict"):
        fusion_state = fusion.fusion_net.state_dict()
    elif hasattr(fusion, "state_dict") and callable(getattr(fusion, "state_dict")):
        fusion_state = fusion.state_dict()
    elif hasattr(fusion, "model") and hasattr(fusion.model, "state_dict"):
        fusion_state = fusion.model.state_dict()
    elif hasattr(fusion, "network") and hasattr(fusion.network, "state_dict"):
        fusion_state = fusion.network.state_dict()
    else:
        raise RuntimeError("Could not find fusion state_dict to save.")

    torch.save(fusion_state, fusion_path)

    print("Saved model files:")
    print(f" - {cnn_path}")
    print(f" - {clf_path}")
    print(f" - {fusion_path}")


def plot_training_curves(history: Dict[str, List[float]], plot_path: str, show_plot: bool = False) -> None:
    os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)

    epochs = history["epochs"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], marker="o", label="Val Acc")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"Saved training curves: {plot_path}")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def main(cli_args=None) -> None:
    parser = argparse.ArgumentParser(description="Train forgery detection models for Colab")
    parser.add_argument("--base-dir", type=str, default="Final Dataset", help="Dataset root with Real/ and Fake/")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Config path")
    parser.add_argument("--epochs", type=int, default=12, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="models/pretrained", help="Checkpoint output folder")
    parser.add_argument("--disable-jpeg", action="store_true", help="Disable JPEG ghost cue for faster training")
    parser.add_argument("--freeze-cnn-epochs", type=int, default=2, help="Freeze DenseNet backbone for initial epochs")
    parser.add_argument("--early-stop-patience", type=int, default=4, help="Stop if val F1 does not improve")
    parser.add_argument("--plot-path", type=str, default="", help="Path to save training curves image")
    parser.add_argument("--show-plot", action="store_true", help="Display training plot inline (useful in Colab)")
    # In notebooks, Jupyter injects extra args (e.g., -f kernel.json).
    # parse_known_args keeps training script robust in both CLI and Colab cells.
    args, unknown = parser.parse_known_args(cli_args)
    if unknown:
        print(f"Ignoring unknown args: {unknown}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = load_config(args.config)

    pre_cfg = config.get("preprocessing", {})
    preprocessor = DataPreprocessor(
        target_size=tuple(pre_cfg.get("target_size", [128, 128])),
        normalize=pre_cfg.get("normalize", True),
        augmentation_config=pre_cfg.get("augmentation", {}),
    )

    feat_cfg = config.get("features", {})
    handcrafted_extractor = HandcraftedFeatureExtractor(feat_cfg)

    model_cfg = config.get("model", {})
    cnn_extractor = DenseNetFeatureExtractor(
        pretrained=model_cfg.get("pretrained", True),
        feature_dim=1024,
    ).to(device)

    jpeg_cfg = config.get("jpeg_ghost", {})
    jpeg_detector = None
    if (not args.disable_jpeg) and jpeg_cfg.get("enabled", True):
        jpeg_detector = JPEGGhostDetector(
            quality_range=tuple(jpeg_cfg.get("quality_range", [40, 100])),
            quality_step=jpeg_cfg.get("quality_step", 5),
            color_space=jpeg_cfg.get("color_space", "YCbCr"),
            gaussian_filter_size=jpeg_cfg.get("gaussian_filter_size", 5),
            gaussian_sigma=jpeg_cfg.get("gaussian_sigma", 1.0),
        )

    fusion_cfg = config.get("fusion", {})
    fusion = build_fusion(fusion_cfg)
    fusion = move_fusion_to_device(fusion, device)

    classifier = ForgeryClassifier(
        input_dim=fusion_cfg.get("attention_dim", 256),
        num_classes=model_cfg.get("num_classes", 2),
        dropout=model_cfg.get("dropout", 0.5),
    ).to(device)

    samples = build_samples(args.base_dir)
    labels = [s.label for s in samples]
    idx = list(range(len(samples)))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=args.val_split,
        random_state=args.seed,
        stratify=labels,
    )
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]

    train_ds = RealFakeDataset(train_samples)
    val_ds = RealFakeDataset(val_samples)

    print(f"Train size: {len(train_ds)} | Val size: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_paths,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_paths,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        list(cnn_extractor.parameters()) + fusion_trainable_params(fusion) + list(classifier.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_val_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    history = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(1, args.epochs + 1):
        freeze = epoch <= args.freeze_cnn_epochs
        maybe_freeze_cnn(cnn_extractor, freeze=freeze)

        print(f"\nEpoch {epoch}/{args.epochs} | freeze_backbone={freeze}")
        train_loss, train_acc, train_f1 = run_epoch(
            loader=train_loader,
            train=True,
            device=device,
            preprocessor=preprocessor,
            handcrafted_extractor=handcrafted_extractor,
            jpeg_detector=jpeg_detector,
            cnn_extractor=cnn_extractor,
            fusion=fusion,
            classifier=classifier,
            criterion=criterion,
            optimizer=optimizer,
            use_jpeg=(not args.disable_jpeg),
        )

        val_loss, val_acc, val_f1 = run_epoch(
            loader=val_loader,
            train=False,
            device=device,
            preprocessor=preprocessor,
            handcrafted_extractor=handcrafted_extractor,
            jpeg_detector=jpeg_detector,
            cnn_extractor=cnn_extractor,
            fusion=fusion,
            classifier=classifier,
            criterion=criterion,
            optimizer=None,
            use_jpeg=(not args.disable_jpeg),
        )

        scheduler.step(val_f1)

        print(
            f"Train loss={train_loss:.4f} acc={train_acc:.2f}% f1={train_f1:.2f}% | "
            f"Val loss={val_loss:.4f} acc={val_acc:.2f}% f1={val_f1:.2f}%"
        )
        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            save_checkpoints(args.output_dir, cnn_extractor, classifier, fusion)
            print(f"New best checkpoint saved (val_f1={best_val_f1:.2f}%)")
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}, best val_f1={best_val_f1:.2f}%)")
                break

    default_plot_path = os.path.join(args.output_dir, "training_curves.png")
    plot_path = args.plot_path if args.plot_path.strip() else default_plot_path
    plot_training_curves(history, plot_path=plot_path, show_plot=args.show_plot)

    print(f"\nTraining complete. Best epoch={best_epoch}, best val_f1={best_val_f1:.2f}%")


if __name__ == "__main__":
    main()
