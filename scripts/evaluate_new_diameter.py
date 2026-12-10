from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from scripts.explore_data import calculate_window_features
from scripts.explore_frequency_features import calculate_band_features


PROJECT_DIR = Path(__file__).resolve().parents[1]

# Kolejność nagrań w każdej grupie: 0, 1, 2, 3 HP.
RECORDINGS = {
    "inner_race": [209, 210, 211, 212],
    "ball": [222, 223, 224, 225],
    "outer_race": [234, 235, 236, 237],
}

BAND_FEATURES = [
    "band_0_1000",
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]


def main():
    artifact = joblib.load(
        PROJECT_DIR / "models/random_forest_all_loads.joblib"
    )

    model = artifact["model"]
    features = artifact["features"]
    fs = artifact["sample_rate_hz"]
    window_size = artifact["window_size"]

    if fs != 12_000 or window_size != 2048:
        raise ValueError("Nieoczekiwana konfiguracja modelu.")

    test_ids = {
        recording_id
        for ids in RECORDINGS.values()
        for recording_id in ids
    }

    if test_ids.intersection(artifact["train_recording_ids"]):
        raise ValueError("Nagrania testowe były użyte do treningu.")

    missing = [
        f"{recording_id}.mat"
        for recording_id in sorted(test_ids)
        if not (
            PROJECT_DIR / "data/raw" / f"{recording_id}.mat"
        ).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Brakuje plików w data/raw: " + ", ".join(missing)
        )

    rows = []

    for label, recording_ids in RECORDINGS.items():
        for load_hp, recording_id in enumerate(recording_ids):
            path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"
            data = loadmat(path)

            # Wybieramy kanał DE, bez zakładania numeru w nazwie klucza.
            keys = [key for key in data if key.endswith("_DE_time")]
            if len(keys) != 1:
                raise ValueError(
                    f"{path.name}: oczekiwano jednego kanału DE, "
                    f"znaleziono {keys}"
                )

            raw = np.asarray(data[keys[0]])
            if raw.ndim != 2 or 1 not in raw.shape:
                raise ValueError(f"{path.name}: nieprawidłowy kształt.")

            signal = raw.ravel().astype(float)

            if len(signal) < window_size or not np.isfinite(signal).all():
                raise ValueError(f"{path.name}: nieprawidłowy sygnał.")

            # Te nagrania mają źródłowo 12 kHz — bez resamplingu.
            rms_values, crest_values, kurtosis_values = (
                calculate_window_features(signal, window_size)
            )

            for window_id, (rms, crest, kurt) in enumerate(
                zip(rms_values, crest_values, kurtosis_values)
            ):
                start = window_id * window_size
                window = signal[start:start + window_size]

                _, _, shares = calculate_band_features(window, fs)

                row = {
                    "recording_id": recording_id,
                    "load_hp": load_hp,
                    "label": label,
                    "fault_diameter_inch": 0.021,
                    "window_id": window_id,
                    "start_s": start / fs,
                    "rms": rms,
                    "crest_factor": crest,
                    "kurtosis": kurt,
                }
                row.update(dict(zip(BAND_FEATURES, shares)))
                rows.append(row)

            print(f"{recording_id}: {len(rms_values)} okien")

    df = pd.DataFrame(rows)
    X = df[features]

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    if not np.allclose(df[BAND_FEATURES].sum(axis=1), 1.0):
        raise ValueError("Udziały mocy nie sumują się do 1.")

    # Wyłącznie predykcja — nigdzie nie wywołujemy fit().
    df["prediction"] = model.predict(X)
    df["correct"] = df["label"] == df["prediction"]

    y_true = df["label"]
    y_pred = df["prediction"]

    # W tym teście występują trzy rzeczywiste klasy uszkodzeń.
    fault_labels = sorted(RECORDINGS)

    print("\nNowy rozmiar defektu: 0.021 cala")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(
        "Macro-F1 dla trzech klas uszkodzeń: "
        f"{f1_score(y_true, y_pred, labels=fault_labels, average='macro', zero_division=0):.4f}"
    )

    print("\nRaport klasyfikacji:")
    print(classification_report(
        y_true,
        y_pred,
        labels=model.classes_,
        digits=4,
        zero_division=0,
    ))

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=model.classes_,
    )

    print("Wiersze: rzeczywiste; kolumny: przewidziane")
    print(pd.DataFrame(
        matrix,
        index=model.classes_,
        columns=model.classes_,
    ))

    per_recording = (
        df.groupby(["load_hp", "recording_id", "label"])["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
    )

    print("\nTrafność według nagrań:")
    print(per_recording.round(4).to_string())

    false_normal = df["prediction"].eq("normal").sum()
    print(f"\nUszkodzone okna uznane za zdrowe: {false_normal}/{len(df)}")

    output_dir = PROJECT_DIR / "reports/new_diameter_021"
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "predictions.csv", index=False)
    per_recording.to_csv(output_dir / "per_recording.csv")

    print(f"\nZapisano wyniki: {output_dir}")


if __name__ == "__main__":
    main()