import os
import joblib

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "complaint_classifier.joblib"
)


def load_model():
    """Load the saved classification pipeline for API predictions."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    return joblib.load(MODEL_PATH)


classifier = load_model()


def classify_complaint(text: str):
    """Predict the department and return probabilities for all six classes."""

    probabilities = classifier.predict_proba([text])[0]
    departments = classifier.classes_

    scores = [
        {
            "department": str(department),
            "score": round(float(score), 4)
        }
        for department, score in zip(departments, probabilities)
    ]

    scores.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return {
        "assigned_department": scores[0]["department"],
        "confidence": scores[0]["score"],
        "all_scores": scores
    }
