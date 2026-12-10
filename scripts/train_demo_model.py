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

EXPECTED_RECORDING_IDS = {
    97, 98, 99, 100,
    105, 106, 107, 108,
    118, 119, 120, 121,
    130, 131, 132, 133,
    169, 170, 171, 172,
    185, 186, 187, 188,
    197, 198, 199, 200,
    209, 210, 211, 212,
    222, 223, 224, 225,
    234, 235, 236, 237,
}


def main():
    dataset_path = (
        PROJECT_DIR / "data/processed/features_base.csv"
    )
    df = pd.read_csv(dataset_path)

    required_columns = {
        "recording_id",
        "load_hp",
        "label",
        "fault_diameter_inch",
        "window_id",
        *FEATURES,
    }
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Brakuje kolumn: {sorted(missing_columns)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Dane zawierają brakujące wartości.")

    if set(df["recording_id"]) != EXPECTED_RECORDING_IDS:
        raise ValueError(
            "Zbiór nie zawiera oczekiwanego zestawu 40 nagrań."
        )

    if set(df["load_hp"]) != {0, 1, 2, 3}:
        raise ValueError("Oczekiwano obciążeń 0, 1, 2 i 3 HP.")

    expected_labels = {"normal", "ball", "inner_race", "outer_race"}
    if set(df["label"]) != expected_labels:
        raise ValueError("Nieprawidłowy zestaw klas.")

    diameters = df["fault_diameter_inch"].to_numpy()
    allowed_diameters = np.array([0.0, 0.007, 0.014, 0.021])

    allowed = np.isclose(
        diameters[:, None],
        allowed_diameters[None, :],
        rtol=0,
        atol=1e-8,
    ).any(axis=1)

    if not allowed.all():
        raise ValueError(
            "Zbiór zawiera nieoczekiwany rozmiar defektu."
        )

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Znaleziono powtórzone okna.")

    metadata_counts = df.groupby("recording_id")[
        ["load_hp", "label", "fault_diameter_inch"]
    ].nunique()

    if metadata_counts.gt(1).any().any():
        raise ValueError(
            "Okna jednego nagrania mają niespójne metadane."
        )

    # CSV zawiera również cechy obwiedni.
    # Do treningu wybieramy wyłącznie dziewięć bazowych cech.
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

    # Konfiguracja ekstrakcji użyta przy budowie tabeli cech.
    # Zapisanie jej dokumentuje wymagania dla późniejszej predykcji.
    artifact = {
        "model_name": "random_forest_demo_v1",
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
        "train_fault_diameters_inch": [0.0, 0.007, 0.014, 0.021],
        "training_dataset": str(
            dataset_path.relative_to(PROJECT_DIR)
        ),
        "training_windows": len(df),
        "sklearn_version": sklearn.__version__,
        "signal_channel": "DE",
        "evaluation_reference": "reports/all_sizes_by_load",
        "evaluation_protocol": "leave_one_load_out",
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
                0, 1000, 2000, 3000, 4000, 5000, 6000,
            ],
            "integration": "trapezoid_with_interpolated_edges",
            "normalization": "divide_by_sum_of_band_powers",
        },
    }

    model_path = (
        PROJECT_DIR / "models/random_forest_demo_v1.joblib"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    print(f"\nZapisano model: {model_path}")
    print("Model demonstracyjny wytrenowany na wszystkich 40 nagraniach.")
    print("Ocena między obciążeniami: reports/all_sizes_by_load")
    print("Wynik treningowy nie jest nową walidacją.")


if __name__ == "__main__":
    main()