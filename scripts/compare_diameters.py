from pathlib import Path

import pandas as pd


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


def main():
    train = pd.read_csv(
        PROJECT_DIR / "data/processed/features_all_loads.csv"
    )
    test = pd.read_csv(
        PROJECT_DIR / "reports/new_diameter_021/predictions.csv"
    )

    if not test["fault_diameter_inch"].eq(0.021).all():
        raise ValueError(
            "Raport testowy nie zawiera wyłącznie rozmiaru 0.021."
        )

    combined = pd.concat([train, test], ignore_index=True)

    selected = combined[
        (combined["load_hp"] == 0)
        & (combined["label"] != "normal")
    ]

    medians = selected.groupby(
        ["label", "fault_diameter_inch", "recording_id"]
    )[FEATURES].median()

    print("Mediany cech przy 0 HP — porównanie rozmiarów:\n")
    print(medians.round(4).to_string())


if __name__ == "__main__":
    main()