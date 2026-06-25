import os
import json
import shutil

from src.continual_learning import feedback_system
from src.continual_learning.decision import adjust_prediction


def main():
    db_file = feedback_system.DB_FILE
    print(f"Using feedback DB file: {db_file}")

    # Backup existing DB if present
    backup = None
    if os.path.exists(db_file):
        backup = db_file + ".bak"
        shutil.copy2(db_file, backup)
        print(f"Existing DB backed up to {backup}")

    # Start with a clean DB for this test
    if os.path.exists(db_file):
        os.remove(db_file)

    # 1) Simulate model prediction and user saying "wrong"
    orig_pred_label = "genuine"
    orig_conf = 0.65

    label = feedback_system.interpret_feedback("this is wrong")
    print("interpret_feedback('this is wrong') ->", label)

    new_pred, new_conf = adjust_prediction(orig_pred_label, orig_conf, label)
    print("adjust_prediction ->", new_pred, new_conf)

    feedback_system.save_feedback(
        {
            "image": "data/raw/test_image.jpg",
            "original_prediction": orig_pred_label,
            "final_prediction": new_pred,
            "confidence": new_conf,
            "feedback": "this is wrong",
        }
    )

    # 2) Simulate user saying "looks real"
    label2 = feedback_system.interpret_feedback("looks real")
    print("interpret_feedback('looks real') ->", label2)

    new_pred2, new_conf2 = adjust_prediction(new_pred, new_conf, label2)
    print("adjust_prediction ->", new_pred2, new_conf2)

    feedback_system.save_feedback(
        {
            "image": "data/raw/test_image.jpg",
            "original_prediction": new_pred,
            "final_prediction": new_pred2,
            "confidence": new_conf2,
            "feedback": "looks real",
        }
    )

    # Load DB and show contents
    entries = feedback_system.load_feedback()
    print("\nFeedback DB entries (test run):")
    print(json.dumps(entries, indent=2))

    # Clean up: restore original DB
    if backup and os.path.exists(backup):
        os.remove(db_file)
        shutil.move(backup, db_file)
        print(f"\nRestored original DB from {backup}")


if __name__ == "__main__":
    main()

