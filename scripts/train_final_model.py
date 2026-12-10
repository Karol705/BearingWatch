from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier


PROJECT_DIR = Path(__file__).resolve().parents[1]

FEATURES = [
    "rms",
    "crest_factor",
    "kurtosis",
    "band_0_1000",
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": -1,
}


def main():
    dataset_path = (
        PROJECT_DIR / "data/processed/features_all_loads.csv"
    )
    df = pd.read_csv(dataset_path)

    # Sprawdzamy, czy trenujemy na ustalonym zbiorze.
    if df["recording_id"].nunique() != 28:
        raise ValueError("Oczekiwano 28 nagrań treningowych.")

    if set(df["load_hp"]) != {0, 1, 2, 3}:
        raise ValueError("Oczekiwano obciążeń 0, 1, 2 i 3 HP.")

    expected_labels = {"normal", "ball", "inner_race", "outer_race"}
    if set(df["label"]) != expected_labels:
        raise ValueError("Nieprawidłowy zestaw klas.")

    diameters = df["fault_diameter_inch"].to_numpy()
    allowed_diameters = np.array([0.0, 0.007, 0.014])

    allowed = np.isclose(
        diameters[:, None],
        allowed_diameters[None, :],
        rtol=0,
        atol=1e-8,
    ).any(axis=1)

    if not allowed.all():
        raise ValueError(
            "Zbiór zawiera nieoczekiwany rozmiar defektu. "
            "Dane 0.021 cala muszą pozostać poza treningiem."
        )

    if not df["sample_rate_hz"].eq(12_000).all():
        raise ValueError("Wszystkie okna muszą mieć próbkowanie 12 kHz.")

    if not df["window_size"].eq(2048).all():
        raise ValueError("Wszystkie okna muszą mieć 2048 próbek.")

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Znaleziono powtórzone okna.")

    X = df[FEATURES]
    y = df["label"]

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(X, y)

    print(f"Nagrania treningowe: {df['recording_id'].nunique()}")
    print(f"Okna treningowe: {len(df)}")
    print(f"Liczba cech: {len(FEATURES)}")

    print("\nLiczba okien według klasy:")
    print(y.value_counts().sort_index().to_string())

    print(f"\nAccuracy treningowa: {model.score(X, y):.4f}")
    print("To wynik na danych treningowych, nie ocena generalizacji.")

    artifact = {
        "model": model,
        "features": FEATURES,
        "model_params": MODEL_PARAMS,
        "classes": model.classes_.tolist(),
        "window_size": 2048,
        "window_step": 2048,
        "sample_rate_hz": 12_000,
        "train_recording_ids": sorted(
            df["recording_id"].unique().tolist()
        ),
        "train_loads_hp": [0, 1, 2, 3],
        "train_fault_diameters_inch": [0.0, 0.007, 0.014],
        "training_dataset": str(
            dataset_path.relative_to(PROJECT_DIR)
        ),
        "training_windows": len(df),
        "sklearn_version": sklearn.__version__,
        "signal_channel": "DE",
        "resampling_config": {
            "method": "scipy.signal.resample_poly",
            "source_48000_hz": {"up": 1, "down": 4},
            "source_12000_hz": "unchanged",
        },
        "time_feature_config": {
            "rms": "sqrt(mean(x**2))",
            "crest_factor": "max(abs(x)) / rms",
            "kurtosis": {"fisher": False, "bias": False},
        },
        "spectral_config": {
            "method": "welch",
            "window": "hann",
            "nperseg": 1024,
            "noverlap": 512,
            "detrend": "constant",
            "scaling": "density",
            "band_edges_hz": [
                0, 1000, 2000, 3000, 4000, 5000, 6000
            ],
            "integration": "trapezoid_with_interpolated_edges",
            "normalization": "divide_by_sum_of_band_powers",
        },
    }

    model_path = (
        PROJECT_DIR / "models/random_forest_all_loads.joblib"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    print(f"\nZapisano model: {model_path}")
    print("Nagrania 0.021 cala nie zostały użyte w tym treningu.")


if __name__ == "__main__":
    main()