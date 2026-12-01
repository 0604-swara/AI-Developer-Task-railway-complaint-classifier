
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "data/railway_complaints.csv"
MODEL_PATH = "models/complaint_classifier.joblib"

# Curated examples representing different railway complaint categories.
DEPARTMENT_DATA = {
    "Cleanliness & Sanitation": [
        "The toilet in coach S2 is extremely dirty.",
        "Garbage is scattered throughout the railway compartment.",
        "The railway platform is not being cleaned properly.",
        "There is a bad smell coming from the train washroom.",
        "Dustbins are overflowing at the railway station.",
        "The coach floor is covered with food waste.",
        "The washroom has not been cleaned for several hours.",
        "The train compartment is unhygienic and dirty.",
        "There are insects inside the passenger toilet.",
        "The station waiting room needs proper cleaning.",
        "Water is leaking from the dirty bathroom floor.",
        "The garbage collection service is not working."
    ],

    "Electrical & AC Maintenance": [
        "The air conditioner in coach B3 is not cooling.",
        "There is no electricity in my railway compartment.",
        "The charging sockets are not working.",
        "The coach lights are not functioning properly.",
        "The fan in sleeper coach S4 has stopped working.",
        "The AC is leaking water inside the compartment.",
        "The electrical switchboard is damaged.",
        "There is no power supply in the train coach.",
        "The air conditioning system is making unusual noise.",
        "The lights in the passenger compartment are flickering.",
        "The charging point near my seat is dead.",
        "The coach ventilation system is not functioning."
    ],

    "Ticketing & Refunds": [
        "My ticket booking payment was deducted but no ticket was issued.",
        "I have not received my cancelled ticket refund.",
        "The railway reservation website is showing payment failure.",
        "My train ticket was booked twice accidentally.",
        "I want to cancel my reservation and receive a refund.",
        "The ticket price was deducted incorrectly.",
        "My PNR ticket status is not updating.",
        "The ticket counter is charging extra money.",
        "My online railway booking transaction is pending.",
        "I received an incorrect ticket after booking.",
        "The refund for my cancelled reservation is delayed.",
        "I cannot download my confirmed railway ticket."
    ],

    "Security & RPF": [
        "Someone stole my luggage during the train journey.",
        "A passenger is harassing other passengers in the coach.",
        "There is no railway police security near the platform.",
        "My mobile phone was stolen from my seat.",
        "Unauthorized people are entering the reserved compartment.",
        "I want to report suspicious activity inside the train.",
        "A person is threatening passengers in the coach.",
        "There is no security checking at the railway station.",
        "Someone is trying to steal passengers' belongings.",
        "The railway police are not responding to my complaint.",
        "An unknown person is disturbing female passengers.",
        "My bag went missing during the journey."
    ],

    "Catering & Pantry": [
        "The food served in the train is cold and tasteless.",
        "The pantry staff charged extra for bottled water.",
        "The meal served in my coach was unhygienic.",
        "The food quality on the train is very poor.",
        "The catering vendor is refusing to provide a bill.",
        "The tea served by the pantry is overpriced.",
        "The food delivery service did not reach my seat.",
        "The pantry staff behaved rudely with passengers.",
        "I found an insect inside the food packet.",
        "The train pantry is not providing drinking water.",
        "The food order was cancelled without a refund.",
        "The vendor is selling food above the approved price."
    ],

    "Punctuality & Train Operations": [
        "My train is running three hours late.",
        "The train departed before the scheduled departure time.",
        "The railway train was cancelled without prior notice.",
        "The train stopped between stations for a long time.",
        "The platform number was changed without announcement.",
        "The train is delayed and no information is available.",
        "The railway station announcement system is not working.",
        "My connecting train was missed because of a delay.",
        "The train has not arrived at the scheduled time.",
        "There is no information about the train cancellation.",
        "The train is moving very slowly without any explanation.",
        "The railway timetable information is incorrect."
    ]
}


def create_dataset():
    """Create and save the curated complaint dataset for model training."""
    os.makedirs("data", exist_ok=True)

    rows = []

    for department, complaints in DEPARTMENT_DATA.items():
        for complaint in complaints:
            rows.append({
                "complaint": complaint,
                "department": department
            })

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(DATA_PATH, index=False)

    print(f"Dataset created with {len(dataframe)} complaints.")
    return dataframe


def train_model():
    """Train and evaluate the TF-IDF and Logistic Regression pipeline."""
    dataframe = create_dataset()

    X = dataframe["complaint"]
    y = dataframe["department"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # TF-IDF converts complaint text into numerical word features.
    # Logistic Regression learns to map these features to departments.
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    print("\nModel Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
