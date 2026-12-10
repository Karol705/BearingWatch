from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from scripts.explore_data import calculate_window_features
from scripts.explore_frequency_features import calculate_band_features


PROJECT_DIR = Path(__file__).resolve().parents[1]

BAND_FEATURES = [
    "band_0_1000",
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]

RECORDINGS = [
    {"id": 100, "label": "normal",     "size": 0.000, "source_fs": 48_000},
    {"id": 108, "label": "inner_race", "size": 0.007, "source_fs": 12_000},
    {"id": 121, "label": "ball",       "size": 0.007, "source_fs": 12_000},
    {"id": 133, "label": "outer_race", "size": 0.007, "source_fs": 12_000},
    {"id": 172, "label": "inner_race", "size": 0.014, "source_fs": 12_000},
    {"id": 188, "label": "ball",       "size": 0.014, "source_fs": 12_000},
    {"id": 200, "label": "outer_race", "size": 0.014, "source_fs": 12_000},
]


def main():
    model_path = PROJECT_DIR / "models/baseline_v3.joblib"
    artifact = joblib.load(model_path)

    model = artifact["model"]
    features = artifact["features"]
    fs = artifact["sample_rate_hz"]
    window_size = artifact["window_size"]

    expected_features = [
        "rms", "crest_factor", "kurtosis", *BAND_FEATURES
    ]

    if features != expected_features:
        raise ValueError("To nie jest oczekiwany zestaw dziewięciu cech V3.")

    if fs != 12_000 or window_size != 2048:
        raise ValueError("Nieoczekiwane próbkowanie lub długość okna.")

    expected_spectral_config = {
        "method": "welch",
        "window": "hann",
        "nperseg": 1024,
        "noverlap": 512,
        "detrend": "constant",
        "scaling": "density",
        "band_edges_hz": [0, 1000, 2000, 3000, 4000, 5000, 6000],
        "integration": "trapezoid_with_interpolated_edges",
        "normalization": "divide_by_sum_of_band_powers",
    }

    if artifact["spectral_config"] != expected_spectral_config:
        raise ValueError("Konfiguracja widma nie odpowiada temu eksperymentowi.")

    used_ids = set(
        artifact["train_recording_ids"]
        + artifact["validation_recording_ids"]
    )

    test_ids = {recording["id"] for recording in RECORDINGS}

    if used_ids & test_ids:
        raise ValueError("Nagrania testowe były użyte w treningu lub walidacji.")

    rows = []

    for recording in RECORDINGS:
        recording_id = recording["id"]
        path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"

        data = loadmat(path)
        signal = data[f"X{recording_id}_DE_time"].ravel().astype(float)

        if not np.isfinite(signal).all():
            raise ValueError(f"Niepoprawne próbki w nagraniu {recording_id}.")

        if recording["source_fs"] == 48_000:
            signal = resample_poly(signal, up=1, down=4)

        if len(signal) < window_size:
            raise ValueError(f"Nagranie {recording_id} jest za krótkie.")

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
                "load_hp": 3,
                "fault_diameter_inch": recording["size"],
                "source_fs": recording["source_fs"],
                "sample_rate_hz": fs,
                "window_id": window_id,
                "start_s": start / fs,
                "label": recording["label"],
                "rms": rms,
                "crest_factor": crest,
                "kurtosis": kurt,
            }
            row.update(dict(zip(BAND_FEATURES, shares)))
            rows.append(row)

    test = pd.DataFrame(rows)
    X_test = test[features]
    y_test = test["label"]

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    if not np.allclose(
        test[BAND_FEATURES].sum(axis=1),
        1.0,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("Udziały pasm nie sumują się do 1.")

    # Tylko predykcja — nigdzie nie wywołujemy fit().
    predictions = model.predict(X_test)

    test["prediction"] = predictions
    test["correct"] = y_test == predictions

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=model.classes_,
        average="macro",
        zero_division=0,
    )

    print("Zamrożony model V3 — test na 3 HP")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nRaport klasyfikacji:")
    print(classification_report(
        y_test,
        predictions,
        labels=model.classes_,
        digits=4,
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

    print("\nTrafność według nagrań:")
    print(
        test.groupby(
            ["recording_id", "label", "fault_diameter_inch"]
        )["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
    )

    reports = PROJECT_DIR / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    test.to_csv(reports / "baseline_v3_test_3hp.csv", index=False)

    # Skrót pozwala zidentyfikować dokładny plik ocenianego modelu.
    summary = {
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "test_recording_ids": sorted(test_ids),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "n_windows": len(test),
        "classes": model.classes_.tolist(),
        "confusion_matrix": matrix.tolist(),
    }

    (reports / "baseline_v3_test_3hp_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()