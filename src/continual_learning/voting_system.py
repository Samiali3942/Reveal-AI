import hashlib
from typing import Dict, List, Optional

from src.continual_learning.feedback_system import load_feedback, upsert_feedback_entry


DEMO_USER_EMAILS = [
    "reviewer01.demo@gmail.com",
    "reviewer02.demo@gmail.com",
    "reviewer03.demo@gmail.com",
    "reviewer04.demo@gmail.com",
    "reviewer05.demo@gmail.com",
    "reviewer06.demo@gmail.com",
]


def generate_image_id(file_bytes: bytes) -> str:
    """Create a stable identifier for an uploaded image."""
    return hashlib.sha256(file_bytes).hexdigest()


def feedback_choice_to_target_label(feedback_label: str, model_prediction: int) -> Optional[int]:
    """Map Streamlit feedback text to a binary supervised target."""
    if feedback_label == "Looks fake / manipulated":
        return 1
    if feedback_label == "Looks real / genuine":
        return 0
    if feedback_label == "Model prediction was correct":
        return int(model_prediction)
    if feedback_label == "Model prediction was wrong":
        return 1 - int(model_prediction)
    return None


def _normalize_vote_entry(entry: Dict) -> Optional[Dict]:
    if entry.get("record_type") != "user_vote":
        return None

    voter_email = entry.get("voter_email")
    image_id = entry.get("image_id")

    try:
        target_label = int(entry.get("target_label"))
    except (TypeError, ValueError):
        return None

    if voter_email not in DEMO_USER_EMAILS or target_label not in (0, 1) or not image_id:
        return None

    return {
        "image_id": image_id,
        "image": entry.get("image"),
        "uploaded_name": entry.get("uploaded_name"),
        "voter_email": voter_email,
        "original_prediction": entry.get("original_prediction"),
        "target_label": target_label,
        "feedback_label": entry.get("feedback_label"),
        "confidence": float(entry.get("confidence", 0.0)),
    }


def get_image_votes(image_id: str) -> List[Dict]:
    """Return the latest valid vote for each demo reviewer on an image."""
    votes_by_user: Dict[str, Dict] = {}

    for entry in load_feedback():
        normalized = _normalize_vote_entry(entry)
        if not normalized or normalized["image_id"] != image_id:
            continue
        votes_by_user[normalized["voter_email"]] = normalized

    return list(votes_by_user.values())


def summarize_consensus(image_id: str) -> Dict:
    """Build a majority summary for one image against the full demo reviewer pool."""
    votes = get_image_votes(image_id)
    genuine_votes = sum(1 for vote in votes if vote["target_label"] == 0)
    manipulated_votes = sum(1 for vote in votes if vote["target_label"] == 1)
    total_reviewers = len(DEMO_USER_EMAILS)
    majority_threshold = (total_reviewers // 2) + 1

    consensus_label = None
    if genuine_votes >= majority_threshold:
        consensus_label = 0
    elif manipulated_votes >= majority_threshold:
        consensus_label = 1

    votes_received = len(votes)
    winning_votes = max(genuine_votes, manipulated_votes)
    consensus_strength = winning_votes / float(total_reviewers) if total_reviewers else 0.0

    return {
        "image_id": image_id,
        "votes": votes,
        "votes_received": votes_received,
        "total_reviewers": total_reviewers,
        "majority_threshold": majority_threshold,
        "genuine_votes": genuine_votes,
        "manipulated_votes": manipulated_votes,
        "consensus_reached": consensus_label is not None,
        "consensus_label": consensus_label,
        "consensus_strength": consensus_strength,
        "pending_votes": max(total_reviewers - votes_received, 0),
    }


def save_user_vote(
    *,
    image_id: str,
    image_path: str,
    uploaded_name: str,
    voter_email: str,
    original_prediction: int,
    feedback_label: str,
    confidence: float,
) -> Dict:
    """Save or replace a reviewer's vote for a specific image and return consensus."""
    target_label = feedback_choice_to_target_label(feedback_label, original_prediction)
    if target_label is None:
        raise ValueError("Unsupported feedback label for voting.")
    if voter_email not in DEMO_USER_EMAILS:
        raise ValueError("Unknown reviewer email.")

    vote_entry = {
        "record_type": "user_vote",
        "image_id": image_id,
        "image": image_path,
        "uploaded_name": uploaded_name,
        "voter_email": voter_email,
        "original_prediction": int(original_prediction),
        "target_label": int(target_label),
        "feedback_label": feedback_label,
        "confidence": float(confidence),
    }
    upsert_feedback_entry(vote_entry, ("record_type", "image_id", "voter_email"))

    consensus = summarize_consensus(image_id)
    representative_vote = consensus["votes"][0] if consensus["votes"] else {}
    consensus_entry = {
        "record_type": "consensus_feedback",
        "image_id": image_id,
        "image": representative_vote.get("image", image_path),
        "uploaded_name": representative_vote.get("uploaded_name", uploaded_name),
        "original_prediction": int(original_prediction),
        "target_label": consensus.get("consensus_label"),
        "feedback_label": "consensus_majority",
        "confidence": float(consensus.get("consensus_strength", 0.0)),
        "genuine_votes": consensus["genuine_votes"],
        "manipulated_votes": consensus["manipulated_votes"],
        "votes_received": consensus["votes_received"],
        "total_reviewers": consensus["total_reviewers"],
        "majority_threshold": consensus["majority_threshold"],
        "consensus_reached": consensus["consensus_reached"],
    }
    upsert_feedback_entry(consensus_entry, ("record_type", "image_id"))

    return consensus


def apply_consensus_to_result(result: Dict, consensus: Dict) -> Dict:
    """Return a copy of the result adjusted by majority consensus when available."""
    adjusted = dict(result)
    adjusted["prediction"] = int(result["prediction"])
    adjusted["confidence"] = float(result["confidence"])
    adjusted["probabilities"] = dict(result.get("probabilities", {}))

    if not consensus.get("consensus_reached"):
        return adjusted

    consensus_label = int(consensus["consensus_label"])
    support_ratio = float(consensus.get("consensus_strength", 0.0))
    boosted_confidence = min(1.0, max(adjusted["confidence"], support_ratio) + 0.1)

    adjusted["prediction"] = consensus_label
    adjusted["confidence"] = boosted_confidence
    adjusted["probabilities"] = {
        "genuine": boosted_confidence if consensus_label == 0 else 1.0 - boosted_confidence,
        "manipulated": boosted_confidence if consensus_label == 1 else 1.0 - boosted_confidence,
    }

    return adjusted
