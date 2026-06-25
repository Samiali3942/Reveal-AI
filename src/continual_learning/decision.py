def adjust_prediction(prediction, confidence, feedback_label):
    
    if feedback_label == "incorrect":
        prediction = "manipulated" if prediction == "genuine" else "genuine"
        confidence = min(confidence + 0.2, 1.0)

    elif feedback_label in ["manipulated", "genuine"]:
        prediction = feedback_label
        confidence = 1.0

    return prediction, confidence
