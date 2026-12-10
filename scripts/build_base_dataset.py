"""Build the 40-recording baseline feature table directly from raw CWRU files."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from bearingwatch.config import FEATURES, BAND_FEATURES
from bearingwatch.data import load_signal
from bearingwatch.inference import extract_features


PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 12_000
WINDOW_SIZE = 2048

# Within each group, recording IDs correspond to loads 0, 1, 2, 3 HP.
# Outer-race recordings use the 6 o'clock position.
GROUPS = [
    ("normal", 0.000, 48_000, [97, 98, 99, 100]),
    ("inner_race", 0.007, 12_000, [105, 106, 107, 108]),
    ("ball", 0.007, 12_000, [118, 119, 120, 121]),
    ("outer_race", 0.007, 12_000, [130, 131, 132, 133]),
    ("inner_race", 0.014, 12_000, [169, 170, 171, 172]),
    ("ball", 0.014, 12_000, [185, 186, 187, 188]),
    ("outer_race", 0.014, 12_000, [197, 198, 199, 200]),
    ("inner_race", 0.021, 12_000, [209, 210, 211, 212]),
    ("ball", 0.021, 12_000, [222, 223, 224, 225]),
    ("outer_race", 0.021, 12_000, [234, 235, 236, 237]),
]


def main():
    recording_ids = [rid for _, _, _, ids in GROUPS for rid in ids]
    if len(recording_ids) != 40 or len(set(recording_ids)) != 40:
        raise ValueError("Nieprawidłowa definicja zestawu nagrań.")

    missing = [
        f"{rid}.mat" for rid in recording_ids
        if not (PROJECT_DIR / "data/raw" / f"{rid}.mat").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Brakuje plików w data/raw: " + ", ".join(missing)
        )

    tables = []
    catalog_rows = []

    for label, diameter, source_fs, ids in GROUPS:
        for load_hp, recording_id in enumerate(ids):
            relative_path = Path("data/raw") / f"{recording_id}.mat"
            path = PROJECT_DIR / relative_path
            signal_key = f"X{recording_id:03d}_DE_time"

            # Select the exact recording key; 99.mat has multiple DE variables.
            raw_data = loadmat(path, variable_names=[signal_key])
            if signal_key not in raw_data:
                raise ValueError(f"{path.name}: brak {signal_key}.")
            n_samples_raw = raw_data[signal_key].size

            signal = load_signal(path, signal_key, source_fs, SAMPLE_RATE)
            table = extract_features(signal, SAMPLE_RATE, WINDOW_SIZE)

            table["recording_id"] = recording_id
            table["load_hp"] = load_hp
            table["label"] = label
            table["fault_diameter_inch"] = diameter
            table["source_fs"] = source_fs
            table["sample_rate_hz"] = SAMPLE_RATE
            table["window_size"] = WINDOW_SIZE
            tables.append(table)

            catalog_rows.append({
                "recording_id": recording_id,
                "path": relative_path.as_posix(),
                "signal_key": signal_key,
                "channel": "DE",
                "label": label,
                "load_hp": load_hp,
                "fault_diameter_inch": diameter,
                "outer_race_position": (
                    "6_oclock" if label == "outer_race" else "not_applicable"
                ),
                "source_fs": source_fs,
                "n_samples_raw": n_samples_raw,
                "duration_s": n_samples_raw / source_fs,
                "sample_rate_hz": SAMPLE_RATE,
                "n_samples_processed": len(signal),
                "n_windows": len(table),
                "discarded_samples": len(signal) % WINDOW_SIZE,
            })
            print(f"{recording_id}: {len(table)} okien | {source_fs} → {SAMPLE_RATE} Hz")

    metadata = [
        "recording_id", "load_hp", "label", "fault_diameter_inch",
        "window_id", "start_s", "end_s", "source_fs",
        "sample_rate_hz", "window_size",
    ]
    result = (
        pd.concat(tables, ignore_index=True)[metadata + FEATURES]
        .sort_values(["recording_id", "window_id"])
        .reset_index(drop=True)
    )
    catalog = pd.DataFrame(catalog_rows).sort_values("recording_id")

    if result.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Powtórzone okna.")
    if not np.isfinite(result[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")
    if not np.allclose(result[BAND_FEATURES].sum(axis=1), 1, atol=1e-8, rtol=0):
        raise ValueError("Udziały mocy nie sumują się do 1.")

    # Regression check against the earlier table, when it is available.
    # The old table is not needed to build this dataset.
    previous_path = PROJECT_DIR / "data/processed/features_with_envelope.csv"
    if previous_path.is_file():
        previous = pd.read_csv(previous_path)
        keys = ["recording_id", "window_id"]
        old = previous.set_index(keys).sort_index()
        new = result.set_index(keys).sort_index()
        if not old.index.is_unique or not old.index.equals(new.index):
            raise ValueError("Nowa i poprzednia tabela zawierają różne okna.")
        pd.testing.assert_frame_equal(
            old[["label", "load_hp", "fault_diameter_inch"]],
            new[["label", "load_hp", "fault_diameter_inch"]],
            check_dtype=False,
        )
        np.testing.assert_allclose(
            new[FEATURES].to_numpy(), old[FEATURES].to_numpy(),
            rtol=1e-10, atol=1e-12,
            err_msg="Nowe cechy różnią się od poprzedniej tabeli.",
        )
        print("\nZgodność z poprzednią tabelą: OK (9 cech i te same okna).")
    else:
        print("\nBrak poprzedniej tabeli — pomijam kontrolę porównawczą.")

    output = PROJECT_DIR / "data/processed/features_base.csv"
    catalog_path = PROJECT_DIR / "data/recordings_all.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    catalog.to_csv(catalog_path, index=False)

    print("\nLiczba okien według klasy i obciążenia:")
    print(pd.crosstab(result["label"], result["load_hp"]))
    print(f"\nNagrania: {len(catalog)} | Okna: {len(result)} | Cechy: {len(FEATURES)}")
    print(f"Zapisano tabelę: {output}")
    print(f"Zapisano katalog: {catalog_path}")


if __name__ == "__main__":
    main()
