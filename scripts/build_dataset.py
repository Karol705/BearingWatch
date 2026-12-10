from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

from scripts.explore_data import calculate_window_features
from scripts.explore_frequency_features import calculate_band_features


PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 12_000
WINDOW_SIZE = 2048

BAND_FEATURES = [
    "band_0_1000",
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]

FEATURES = [
    "rms",
    "crest_factor",
    "kurtosis",
    *BAND_FEATURES,
]


def load_recording(recording):
    data = loadmat(PROJECT_DIR / recording.path)
    signal = data[recording.signal_key].ravel().astype(float)

    if not np.isfinite(signal).all():
        raise ValueError(
            f"Niepoprawne próbki: nagranie {recording.recording_id}"
        )

    if recording.source_fs == 48_000:
        signal = resample_poly(signal, up=1, down=4)
    elif recording.source_fs != SAMPLE_RATE:
        raise ValueError(
            f"Nieobsługiwane próbkowanie: {recording.source_fs}"
        )

    return signal


def main():
    catalog = pd.read_csv(PROJECT_DIR / "data/recordings.csv")

    if len(catalog) != 28 or catalog["recording_id"].duplicated().any():
        raise ValueError("Oczekiwano 28 unikalnych nagrań.")

    rows = []

    for recording in catalog.itertuples(index=False):
        signal = load_recording(recording)

        if len(signal) < WINDOW_SIZE:
            raise ValueError(
                f"Za krótkie nagranie: {recording.recording_id}"
            )

        rms_values, crest_values, kurtosis_values = (
            calculate_window_features(signal, WINDOW_SIZE)
        )

        for window_id, (rms, crest, kurt) in enumerate(
            zip(rms_values, crest_values, kurtosis_values)
        ):
            start = window_id * WINDOW_SIZE
            window = signal[start:start + WINDOW_SIZE]

            _, _, band_shares = calculate_band_features(
                window, SAMPLE_RATE
            )

            row = {
                "recording_id": recording.recording_id,
                "load_hp": recording.load_hp,
                "label": recording.label,
                "fault_diameter_inch": recording.fault_diameter_inch,
                "window_id": window_id,
                "start_s": start / SAMPLE_RATE,
                "source_fs": recording.source_fs,
                "sample_rate_hz": SAMPLE_RATE,
                "window_size": WINDOW_SIZE,
                "rms": rms,
                "crest_factor": crest,
                "kurtosis": kurt,
            }

            row.update(dict(zip(BAND_FEATURES, band_shares)))
            rows.append(row)

        print(
            f"{recording.recording_id}: "
            f"{len(rms_values)} okien, "
            f"pominięto {len(signal) % WINDOW_SIZE} końcowych próbek"
        )

    df = pd.DataFrame(rows)

    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Powtarzające się identyfikatory okien.")

    if set(df["recording_id"]) != set(catalog["recording_id"]):
        raise ValueError("Nie wszystkie nagrania trafiły do tabeli.")

    if not np.allclose(
        df[BAND_FEATURES].sum(axis=1),
        1.0,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("Udziały pasm nie sumują się do 1.")

    output = PROJECT_DIR / "data/processed/features_all_loads.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("\nLiczba okien według klasy i obciążenia:")
    print(pd.crosstab(df["label"], df["load_hp"]))

    print(f"\nNagrania: {df['recording_id'].nunique()}")
    print(f"Okna: {len(df)}")
    print(f"Cechy modelu: {len(FEATURES)}")
    print(f"Zapisano: {output}")


if __name__ == "__main__":
    main()