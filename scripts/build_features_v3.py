from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

from scripts.explore_data import calculate_window_features
from scripts.explore_frequency_features import calculate_band_features

PROJECT_DIR = Path(__file__).resolve().parents[1]
WINDOW_SIZE = 2048
SAMPLE_RATE = 12_000

RECORDINGS = [
    # Sprawne łożyska
    {
        "id": 97, "load_hp": 0, "label": "normal",
        "signal_key": "X097_DE_time", "source_fs": 48_000,
        "fault_diameter_inch": 0.0,
    },
    {
        "id": 98, "load_hp": 1, "label": "normal",
        "signal_key": "X098_DE_time", "source_fs": 48_000,
        "fault_diameter_inch": 0.0,
    },

    # Defekty 0.007 cala
    {
        "id": 105, "load_hp": 0, "label": "inner_race",
        "signal_key": "X105_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.007,
    },
    {
        "id": 106, "load_hp": 1, "label": "inner_race",
        "signal_key": "X106_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.007,
    },
    {
        "id": 118, "load_hp": 0, "label": "ball",
        "signal_key": "X118_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.007,
    },
    {
        "id": 119, "load_hp": 1, "label": "ball",
        "signal_key": "X119_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.007,
    },
    {
        "id": 130, "load_hp": 0, "label": "outer_race",
        "signal_key": "X130_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.007,
    },
    {
        "id": 131, "load_hp": 1, "label": "outer_race",
        "signal_key": "X131_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.007,
    },

    # Defekty 0.014 cala
    {
        "id": 169, "load_hp": 0, "label": "inner_race",
        "signal_key": "X169_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.014,
    },
    {
        "id": 170, "load_hp": 1, "label": "inner_race",
        "signal_key": "X170_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.014,
    },
    {
        "id": 185, "load_hp": 0, "label": "ball",
        "signal_key": "X185_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.014,
    },
    {
        "id": 186, "load_hp": 1, "label": "ball",
        "signal_key": "X186_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.014,
    },
    {
        "id": 197, "load_hp": 0, "label": "outer_race",
        "signal_key": "X197_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.014,
    },
    {
        "id": 198, "load_hp": 1, "label": "outer_race",
        "signal_key": "X198_DE_time", "source_fs": 12_000,
        "fault_diameter_inch": 0.014,
    },
]

BAND_FEATURES = [
    "band_0_1000",
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]

def main():
    rows = []

    for recording in RECORDINGS:
        recording_id = recording["id"]
        path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"

        data = loadmat(path)
        signal = data[recording["signal_key"]].ravel().astype(float)

        source_fs = recording["source_fs"]
        duration_before = len(signal) / source_fs

        if source_fs == 48_000:
            signal = resample_poly(signal, up=1, down=4)
        elif source_fs != SAMPLE_RATE:
            raise ValueError(f"Nieobsługiwane próbkowanie: {source_fs}")

        duration_after = len(signal) / SAMPLE_RATE

        print(
            f"{recording_id}: {source_fs} → {SAMPLE_RATE} Hz | "
            f"czas przed={duration_before:.4f} s, "
            f"po={duration_after:.4f} s"
        )

        rms_values, crest_values, kurtosis_values = (
            calculate_window_features(signal, WINDOW_SIZE)
        )

        for window_id, (rms, crest, kurt) in enumerate(
            zip(rms_values, crest_values, kurtosis_values)
        ):
            start = window_id * WINDOW_SIZE
            window = signal[start:start + WINDOW_SIZE]

            _, _, band_shares = calculate_band_features(window, SAMPLE_RATE)

            row = {
                "recording_id": recording_id,
                "load_hp": recording["load_hp"],
                "fault_diameter_inch": recording["fault_diameter_inch"],
                "window_id": window_id,
                "start_s": start / SAMPLE_RATE,
                "rms": rms,
                "crest_factor": crest,
                "kurtosis": kurt,
                "label": recording["label"],
                "source_fs": source_fs,
                "sample_rate_hz": SAMPLE_RATE,
            }

            row.update(dict(zip(BAND_FEATURES, band_shares)))
            rows.append(row)

    df = pd.DataFrame(rows)

    feature_columns = [
        "rms",
        "crest_factor",
        "kurtosis",
        *BAND_FEATURES,
    ]

    if not np.isfinite(df[feature_columns].to_numpy()).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")
    
    band_sums = df[BAND_FEATURES].sum(axis=1)

    if not np.allclose(band_sums, 1.0, atol=1e-8, rtol=0):
        raise ValueError("Udziały pasm nie sumują się do 1.")

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("W tabeli powtarzają się identyfikatory okien.")

    output = PROJECT_DIR / "data/processed/features_v3.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print(df.head().to_string(index=False))
    print("\nLiczba okien dla każdego nagrania:")
    print(df.groupby(["recording_id", "label", "load_hp"]).size())
    print(f"\nZapisano {len(df)} wierszy do: {output}")


if __name__ == "__main__":
    main()