from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


PROJECT_DIR = Path(__file__).resolve().parents[1]

# Kolejność identyfikatorów w każdej grupie: 0, 1, 2, 3 HP.
GROUPS = [
    {
        "ids": [97, 98, 99, 100],
        "label": "normal",
        "fault_size": 0.000,
        "source_fs": 48_000,
    },
    {
        "ids": [105, 106, 107, 108],
        "label": "inner_race",
        "fault_size": 0.007,
        "source_fs": 12_000,
    },
    {
        "ids": [118, 119, 120, 121],
        "label": "ball",
        "fault_size": 0.007,
        "source_fs": 12_000,
    },
    {
        "ids": [130, 131, 132, 133],
        "label": "outer_race",
        "fault_size": 0.007,
        "source_fs": 12_000,
    },
    {
        "ids": [169, 170, 171, 172],
        "label": "inner_race",
        "fault_size": 0.014,
        "source_fs": 12_000,
    },
    {
        "ids": [185, 186, 187, 188],
        "label": "ball",
        "fault_size": 0.014,
        "source_fs": 12_000,
    },
    {
        "ids": [197, 198, 199, 200],
        "label": "outer_race",
        "fault_size": 0.014,
        "source_fs": 12_000,
    },
]


def main():
    rows = []

    for group in GROUPS:
        for load_hp, recording_id in enumerate(group["ids"]):
            relative_path = f"data/raw/{recording_id}.mat"
            path = PROJECT_DIR / relative_path

            # 97 → X097_DE_time; 105 → X105_DE_time.
            signal_key = f"X{recording_id:03d}_DE_time"

            if not path.is_file():
                raise FileNotFoundError(f"Brakuje pliku: {path}")

            data = loadmat(path)

            if signal_key not in data:
                available = [
                    key for key in data if not key.startswith("__")
                ]
                raise ValueError(
                    f"{path.name}: brak {signal_key}. "
                    f"Dostępne zmienne: {available}"
                )

            raw = np.asarray(data[signal_key])

            if raw.ndim != 2 or 1 not in raw.shape:
                raise ValueError(
                    f"{path.name}: oczekiwano wektora, "
                    f"otrzymano kształt {raw.shape}."
                )

            signal = raw.ravel()

            if signal.size < 2 or not np.isfinite(signal).all():
                raise ValueError(
                    f"{path.name}: sygnał pusty, za krótki lub niepoprawny."
                )

            source_fs = group["source_fs"]

            rows.append({
                "recording_id": recording_id,
                "path": relative_path,
                "signal_key": signal_key,
                "channel": "DE",
                "label": group["label"],
                "load_hp": load_hp,
                "fault_diameter_inch": group["fault_size"],
                "outer_race_position": (
                    "6_oclock" if group["label"] == "outer_race"
                    else "not_applicable"
                ),
                "source_fs": source_fs,
                "n_samples_raw": signal.size,
                "duration_s": signal.size / source_fs,
            })

    catalog = pd.DataFrame(rows).sort_values("recording_id")

    if len(catalog) != 28:
        raise ValueError("Oczekiwano 28 nagrań.")

    if catalog["recording_id"].duplicated().any():
        raise ValueError("Powtarzające się identyfikatory nagrań.")

    output = PROJECT_DIR / "data/recordings.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output, index=False)

    print("Liczba nagrań według klasy i obciążenia:")
    print(pd.crosstab(catalog["label"], catalog["load_hp"]))

    print("\nCzas nagrań:")
    print(
        catalog[
            ["recording_id", "label", "load_hp", "duration_s"]
        ].to_string(index=False)
    )

    print(f"\nZapisano {len(catalog)} nagrań do: {output}")


if __name__ == "__main__":
    main()