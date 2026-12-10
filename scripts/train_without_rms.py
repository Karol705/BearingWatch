from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import joblib


PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURES = ["crest_factor", "kurtosis"]


def main():
    df = pd.read_csv(PROJECT_DIR / "data/processed/features_v2.csv")

    train = df[df["load_hp"] == 0].copy()
    validation = df[df["load_hp"] == 1].copy()

    if train.empty or validation.empty:
        raise ValueError("Brakuje danych treningowych lub walidacyjnych.")

    assert set(train["recording_id"]).isdisjoint(
        set(validation["recording_id"])
    )
    assert set(train["label"]) == set(validation["label"])

    X_train = train[FEATURES]
    y_train = train["label"]

    X_val = validation[FEATURES]
    y_val = validation["label"]

    model = DecisionTreeClassifier(
        max_depth=4,
        random_state=42,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    validation["prediction"] = predictions

    validation["correct"] = (
        validation["label"] == validation["prediction"]
    )

    print("\nTrafność według klasy i rozmiaru defektu:")
    print(
        validation.groupby(
            ["recording_id", "label", "fault_diameter_inch"]
        )["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
    )

    print("\nAccuracy treningowa:")
    print(f"{model.score(X_train, y_train):.3f}")

    output = PROJECT_DIR / "reports/baseline_v2_without_rms_validation.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    validation.to_csv(output, index=False)

    print("Reguła wyuczona na danych 0 HP:")
    print(export_text(model, feature_names=FEATURES, decimals=4))

    print(f"Accuracy na danych 1 HP: {accuracy_score(y_val, predictions):.3f}")

    print("\nRaport klasyfikacji:")
    print(classification_report(y_val, predictions, zero_division=0))

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=model.classes_,
    )

    print("Macierz pomyłek — wiersze: rzeczywiste, kolumny: przewidziane")
    print(pd.DataFrame(
        matrix,
        index=model.classes_,
        columns=model.classes_,
    ))

    model_path = PROJECT_DIR / "models/baseline_v2_without_rms.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "window_size": 2048,
            "sample_rate_hz": 12_000,
            "train_recording_ids": sorted(train["recording_id"].unique().tolist()),
            "validation_recording_ids": sorted(
                validation["recording_id"].unique().tolist()
            ),
        },
        model_path,
    )

    print(f"Zapisano model: {model_path}")


if __name__ == "__main__":
    main()