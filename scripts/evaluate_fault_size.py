from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from scripts.explore_data import calculate_window_features


PROJECT_DIR = Path(__file__).resolve().parents[1]

RECORDINGS = [
    {"id": 169, "label": "inner_race"},
    {"id": 185, "label": "ball"},
    {"id": 197, "label": "outer_race"},
]


def main():
    artifact = joblib.load(
        PROJECT_DIR / "models/baseline_v1.joblib"
    )
    model = artifact["model"]
    feature_names = artifact["features"]
    window_size = artifact["window_size"]

    if artifact["sample_rate_hz"] != 12_000:
        raise ValueError("Te nagrania mają próbkowanie DE 12 kHz.")

    used_ids = set(
        artifact["train_recording_ids"]
        + artifact["validation_recording_ids"]
    )

    rows = []

    for recording in RECORDINGS:
        recording_id = recording["id"]

        if recording_id in used_ids:
            raise ValueError("Nagranie było użyte w rozwoju modelu.")

        path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"
        data = loadmat(path)
        signal = data[f"X{recording_id}_DE_time"].ravel()

        rms_values, crest_values, kurtosis_values = (
            calculate_window_features(signal, window_size)
        )

        for window_id, (rms, crest, kurt) in enumerate(
            zip(rms_values, crest_values, kurtosis_values)
        ):
            rows.append({
                "recording_id": recording_id,
                "load_hp": 0,
                "fault_diameter_inch": 0.014,
                "window_id": window_id,
                "rms": rms,
                "crest_factor": crest,
                "kurtosis": kurt,
                "label": recording["label"],
            })

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError("Nie utworzono żadnych pełnych okien.")

    X = df[feature_names]

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    df["prediction"] = model.predict(X)
    df["correct"] = df["label"] == df["prediction"]

    print("Nowy rozmiar defektu: 0.014 cala, obciążenie: 0 HP")
    print(f"Accuracy: {accuracy_score(df['label'], df['prediction']):.3f}")

    labels = model.classes_

    print("\nRaport klasyfikacji:")
    print(classification_report(
        df["label"],
        df["prediction"],
        labels=labels,
        zero_division=0,
    ))

    matrix = confusion_matrix(
        df["label"],
        df["prediction"],
        labels=labels,
    )

    print("Wiersze: rzeczywiste; kolumny: przewidziane")
    print(pd.DataFrame(matrix, index=labels, columns=labels))

    print("\nMediany cech dla nowych nagrań:")
    print(df.groupby("label")[feature_names].median().round(4))

    print("\nTrafność dla każdego nagrania:")
    print(df.groupby(["recording_id", "label"])["correct"].mean())

    output = PROJECT_DIR / "reports/baseline_v1_fault_size_014.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print(f"\nZapisano predykcje: {output}")


if __name__ == "__main__":
    main()