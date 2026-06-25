"""Main entry point for Image Forgery Detection System."""

import argparse
import sys
from pathlib import Path

import cv2

from src.continual_learning.decision import adjust_prediction
from src.continual_learning.feedback_system import ContinualLearner, interpret_feedback, save_feedback
from src.detection_engine.detection_engine import DetectionEngine
from src.detection_engine.evaluator import Evaluator


def feedback_to_target_label(feedback_label: str, model_prediction: int):
    """Map normalized feedback label to supervised target class."""
    if feedback_label == "manipulated":
        return 1
    if feedback_label == "genuine":
        return 0
    if feedback_label == "correct":
        return int(model_prediction)
    if feedback_label == "incorrect":
        return 1 - int(model_prediction)
    return None


def main():
    parser = argparse.ArgumentParser(description="Image Forgery Detection System")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to configuration file")
    parser.add_argument("--mode", type=str, choices=["detect", "evaluate", "train"], default="detect", help="Operation mode")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"], default=None, help="Device to use")
    args = parser.parse_args()

    print("Initializing Detection Engine...")
    engine = DetectionEngine(config_path=args.config, device=args.device)

    continual_cfg = engine.config.get("continual_learning", {})
    continual_learner = ContinualLearner(
        retrain_interval=continual_cfg.get("retrain_interval", 50),
        learning_rate=continual_cfg.get("learning_rate", 1e-4),
        epochs=1,
        max_samples=continual_cfg.get("feedback_buffer_size", 100),
    )

    if args.mode == "detect":
        if not args.image:
            print("Error: --image required for detection mode")
            sys.exit(1)

        if not Path(args.image).exists():
            print(f"Error: Image not found: {args.image}")
            sys.exit(1)

        print()
        print(f"Detecting forgery in: {args.image}")
        result = engine.detect(args.image, return_explanation=True)

        prediction = "manipulated" if result["prediction"] == 1 else "genuine"
        confidence = result["confidence"]

        print()
        print("=" * 60)
        print("DETECTION RESULT")
        print("=" * 60)
        print(f"Prediction: {prediction.upper()}")
        print(f"Confidence: {confidence:.2%}")

        print()
        print("Probabilities:")
        print(f"  Genuine:     {result['probabilities']['genuine']:.2%}")
        print(f"  Manipulated: {result['probabilities']['manipulated']:.2%}")

        if "explanation" in result:
            print()
            print("Explanation:")
            print(result["explanation"]["textual_explanation"])

            output_dir = Path("output")
            output_dir.mkdir(exist_ok=True)

            heatmap_path = output_dir / "heatmap.png"
            overlaid_path = output_dir / "overlaid.png"

            cv2.imwrite(str(heatmap_path), (result["explanation"]["heatmap"] * 255).astype("uint8"))
            cv2.imwrite(str(overlaid_path), cv2.cvtColor(result["explanation"]["overlaid_image"], cv2.COLOR_BGR2RGB))

            print()
            print("Output saved to:")
            print(f"  Heatmap:  {heatmap_path}")
            print(f"  Overlaid: {overlaid_path}")

        print()
        print("-" * 60)
        user_input = input("Feedback (correct / wrong / looks fake / looks real / skip): ").strip()

        if user_input.lower() != "skip":
            label = interpret_feedback(user_input)

            if label != "unknown":
                prediction, confidence = adjust_prediction(prediction, confidence, label)
                target_label = feedback_to_target_label(label, result["prediction"])

                save_feedback(
                    {
                        "image": args.image,
                        "original_prediction": result["prediction"],
                        "final_prediction": prediction,
                        "target_label": target_label,
                        "feedback_label": label,
                        "confidence": confidence,
                        "feedback": user_input,
                    }
                )

                print()
                print("UPDATED DECISION")
                print("-" * 60)
                print("Prediction :", prediction.upper())
                print("Confidence :", f"{confidence:.2%}")

                if continual_cfg.get("enabled", True) and target_label is not None:
                    print()
                    print("Applying immediate online update from feedback...")
                    updated = continual_learner.update_on_sample(engine, args.image, target_label, steps=10)
                    if updated:
                        model_dir = engine.config.get("paths", {}).get("pretrained_models", "models/pretrained")
                        engine.save_models(model_dir)
                        print("Online update complete. Models updated.")
                    else:
                        print("Online update skipped due to invalid sample.")

                if continual_cfg.get("enabled", True) and continual_learner.should_retrain():
                    print()
                    print("Applying periodic replay update from feedback buffer...")
                    replay_updated = continual_learner.update_from_feedback(engine)
                    if replay_updated:
                        model_dir = engine.config.get("paths", {}).get("pretrained_models", "models/pretrained")
                        engine.save_models(model_dir)
                        print("Replay update complete. Models updated.")
            else:
                print("Feedback not recognized - skipped.")

        print("=" * 60)

    elif args.mode == "evaluate":
        print("Evaluation mode - implement dataset evaluation here")
        evaluator = Evaluator()
        print("Evaluator initialized. Add dataset evaluation logic.")

    elif args.mode == "train":
        print("Training mode - implement training pipeline here")
        print("Training pipeline not yet implemented.")

    print()
    print("Done!")


if __name__ == "__main__":
    main()
