from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]


def main():
    artifact = joblib.load(PROJECT_DIR / "models/baseline_v1.joblib")
    model = artifact["model"]
    features = artifact["features"]

    df = pd.read_csv(PROJECT_DIR / "data/processed/features.csv")
    test = df[df["load_hp"] == 2].copy()

    if test.empty:
        raise ValueError("Brakuje danych dla 2 HP.")

    used_ids = set(
        artifact["train_recording_ids"]
        + artifact["validation_recording_ids"]
    )

    if used_ids.intersection(test["recording_id"]):
        raise ValueError("Nagrania testowe występowały w treningu lub walidacji.")

    if set(test["label"]) != set(model.classes_):
        raise ValueError("Zestaw klas testowych nie odpowiada klasom modelu.")

    if not (test["sample_rate_hz"] == artifact["sample_rate_hz"]).all():
        raise ValueError("Nieprawidłowe próbkowanie danych testowych.")

    X_test = test[features]
    y_test = test["label"]

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    predictions = model.predict(X_test)

    print("Ocena na 2 HP — zapisany model, bez ponownego treningu")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(
        f"Macro-F1: "
        f"{f1_score(y_test, predictions, average='macro', zero_division=0):.3f}"
    )

    print("\nRaport klasyfikacji:")
    print(classification_report(
        y_test,
        predictions,
        labels=model.classes_,
        zero_division=0,
    ))

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_,
    )

    print("Wiersze: rzeczywiste; kolumny: przewidziane")
    print(pd.DataFrame(
        matrix,
        index=model.classes_,
        columns=model.classes_,
    ))

    test["prediction"] = predictions
    test["correct"] = test["label"] == test["prediction"]

    output = PROJECT_DIR / "reports/baseline_v1_test_2hp.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(output, index=False)

    print(f"\nZapisano predykcje: {output}")


if __name__ == "__main__":
    main()