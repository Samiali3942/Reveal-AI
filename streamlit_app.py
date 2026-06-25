import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.continual_learning.feedback_system import ContinualLearner
from src.continual_learning.voting_system import (
    DEMO_USER_EMAILS,
    apply_consensus_to_result,
    generate_image_id,
    save_user_vote,
    summarize_consensus,
)
from src.detection_engine.detection_engine import DetectionEngine


@st.cache_resource
def load_engine(config_path: str, device: str):
    return DetectionEngine(config_path=config_path, device=device)


def render_result(result: dict):
    prediction_idx = int(result["prediction"])
    prediction_label = "MANIPULATED" if prediction_idx == 1 else "GENUINE"

    st.subheader("Detection Result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Prediction", prediction_label)
    col2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
    col3.metric("Device", str(st.session_state.get("device", "auto")))

    st.write("Class probabilities")
    st.progress(float(result["probabilities"]["genuine"]), text=f"Genuine: {result['probabilities']['genuine'] * 100:.2f}%")
    st.progress(float(result["probabilities"]["manipulated"]), text=f"Manipulated: {result['probabilities']['manipulated'] * 100:.2f}%")

    explanation = result.get("explanation")
    if not explanation:
        return

    st.subheader("Explainable Output")
    st.write(explanation.get("textual_explanation", ""))

    heatmap = explanation.get("heatmap")
    overlaid = explanation.get("overlaid_image")

    vis_col1, vis_col2 = st.columns(2)
    if heatmap is not None:
        heatmap_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
        vis_col1.image(heatmap_u8, caption="Heatmap", use_container_width=True)

    if overlaid is not None:
        if len(overlaid.shape) == 3 and overlaid.shape[2] == 3:
            overlaid_rgb = cv2.cvtColor(overlaid.astype(np.uint8), cv2.COLOR_BGR2RGB)
        else:
            overlaid_rgb = overlaid
        vis_col2.image(overlaid_rgb, caption="Overlay", use_container_width=True)

    suspicious_regions = explanation.get("suspicious_regions", [])
    if suspicious_regions:
        st.write(f"Suspicious regions found: {len(suspicious_regions)}")
        st.dataframe(suspicious_regions, use_container_width=True)


def render_consensus_panel(consensus: dict, original_result: dict):
    st.subheader("Reviewer Consensus")

    genuine_votes = int(consensus.get("genuine_votes", 0))
    manipulated_votes = int(consensus.get("manipulated_votes", 0))
    votes_received = int(consensus.get("votes_received", 0))
    total_reviewers = int(consensus.get("total_reviewers", 0))
    threshold = int(consensus.get("majority_threshold", 0))

    col1, col2, col3 = st.columns(3)
    col1.metric("Genuine Votes", f"{genuine_votes}/{total_reviewers}")
    col2.metric("Manipulated Votes", f"{manipulated_votes}/{total_reviewers}")
    col3.metric("Votes Submitted", f"{votes_received}/{total_reviewers}")

    st.caption(f"Majority threshold: {threshold} matching votes out of {total_reviewers} demo reviewers.")

    if consensus.get("consensus_reached"):
        adjusted = apply_consensus_to_result(original_result, consensus)
        adjusted_label = "GENUINE" if int(adjusted["prediction"]) == 0 else "MANIPULATED"
        st.success(
            f"Consensus reached. Output is now aligned to {adjusted_label} with "
            f"{adjusted['confidence'] * 100:.2f}% confidence."
        )
    else:
        st.info("Consensus not reached yet. The original model output remains unchanged.")

    votes = consensus.get("votes", [])
    if votes:
        vote_rows = [
            {
                "Reviewer Email": vote["voter_email"],
                "Vote": "GENUINE" if int(vote["target_label"]) == 0 else "MANIPULATED",
            }
            for vote in votes
        ]
        st.dataframe(vote_rows, use_container_width=True)


def main():
    st.set_page_config(page_title="Image Forgery Detection", layout="wide")
    st.title("Image Forgery Detection Dashboard")

    with st.sidebar:
        st.header("Settings")
        config_path = st.text_input("Config path", value="config/config.yaml")
        device_option = st.selectbox("Device", options=["auto", "cpu", "cuda"], index=0)
        use_device = None if device_option == "auto" else device_option
        st.session_state["device"] = device_option

        st.divider()
        st.caption("Model files expected in models/pretrained/")

        st.divider()
        st.header("Demo Reviewer Login")
        selected_email = st.selectbox("Choose reviewer email", options=DEMO_USER_EMAILS)

        login_col1, login_col2 = st.columns(2)
        if login_col1.button("Log In"):
            st.session_state["current_user_email"] = selected_email
        if login_col2.button("Log Out"):
            st.session_state.pop("current_user_email", None)

        active_email = st.session_state.get("current_user_email")
        if active_email:
            st.success(f"Logged in as {active_email}")
        else:
            st.warning("Log in with one of the demo reviewer emails to submit feedback.")

    try:
        engine = load_engine(config_path, use_device)
    except Exception as e:
        st.error(f"Failed to initialize detection engine: {e}")
        st.stop()

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"])
    active_email = st.session_state.get("current_user_email")

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        st.image(file_bytes, caption="Input Image", use_container_width=False)

        if not active_email:
            st.warning("Please log in with a demo reviewer email before running detection.")

        detect_clicked = st.button("Run Detection", type="primary", disabled=not active_email)

        if detect_clicked:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix or ".jpg") as tmp:
                tmp.write(file_bytes)
                temp_path = tmp.name

            try:
                with st.spinner("Running detection pipeline..."):
                    result = engine.detect(temp_path, return_explanation=True)
                st.session_state["last_result"] = result
                st.session_state["last_image_path"] = temp_path
                st.session_state["last_uploaded_name"] = uploaded.name
                st.session_state["last_image_id"] = generate_image_id(file_bytes)
                st.success("Detection completed")
            except Exception as e:
                st.error(f"Detection failed: {e}")

    if "last_result" in st.session_state:
        base_result = st.session_state["last_result"]
        image_id = st.session_state.get("last_image_id")
        consensus = summarize_consensus(image_id) if image_id else None
        display_result = apply_consensus_to_result(base_result, consensus) if consensus else base_result

        if consensus and consensus.get("consensus_reached"):
            st.caption("The result below has been adjusted using majority reviewer feedback.")
        render_result(display_result)

        if consensus:
            render_consensus_panel(consensus, base_result)

        st.subheader("Feedback and Continual Update")
        feedback_choice = st.radio(
            "How do you rate this prediction?",
            options=[
                "Model prediction was correct",
                "Model prediction was wrong",
                "Looks fake / manipulated",
                "Looks real / genuine",
                "Skip",
            ],
            horizontal=False,
        )

        if st.button("Submit Feedback"):
            if not active_email:
                st.error("Please log in with a demo reviewer email before submitting feedback.")
                st.stop()

            if feedback_choice == "Skip":
                st.info("Feedback skipped")
            else:
                result = st.session_state["last_result"]
                img_path = st.session_state.get("last_image_path")
                image_id = st.session_state.get("last_image_id")
                uploaded_name = st.session_state.get("last_uploaded_name", "uploaded_image")

                consensus = save_user_vote(
                    image_id=image_id,
                    image_path=img_path,
                    uploaded_name=uploaded_name,
                    voter_email=active_email,
                    original_prediction=int(result["prediction"]),
                    feedback_label=feedback_choice,
                    confidence=float(result["confidence"]),
                )
                st.session_state["latest_consensus"] = consensus

                continual_cfg = engine.config.get("continual_learning", {})
                learner = ContinualLearner(
                    retrain_interval=continual_cfg.get("retrain_interval", 50),
                    learning_rate=continual_cfg.get("learning_rate", 1e-4),
                    epochs=1,
                    max_samples=continual_cfg.get("feedback_buffer_size", 100),
                )

                updated = False
                consensus_label = consensus.get("consensus_label")
                if consensus.get("consensus_reached") and consensus_label is not None and img_path and os.path.exists(img_path):
                    with st.spinner("Applying immediate online update..."):
                        updated = learner.update_on_sample(engine, img_path, int(consensus_label), steps=10)

                if continual_cfg.get("enabled", True) and learner.should_retrain():
                    with st.spinner("Applying periodic replay update..."):
                        learner.update_from_feedback(engine)
                        updated = True

                if updated:
                    model_dir = engine.config.get("paths", {}).get("pretrained_models", "models/pretrained")
                    engine.save_models(model_dir)
                    st.success("Vote saved, consensus checked, and models updated from majority feedback")
                else:
                    if consensus.get("consensus_reached"):
                        st.info("Vote saved and majority consensus applied to the output")
                    else:
                        st.warning("Vote saved, but the majority threshold has not been reached yet")


if __name__ == "__main__":
    main()
