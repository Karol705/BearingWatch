from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch


PROJECT_DIR = Path(__file__).resolve().parents[1]

CLASSES = ["ball", "inner_race", "outer_race"]
CLASS_NAMES = ["Kulka", "Bieżnia wewnętrzna", "Bieżnia zewnętrzna"]
FEATURES = ["rms", "crest_factor", "kurtosis"]
FEATURE_NAMES = ["RMS", "Crest factor", "Kurtoza Pearsona"]


def main():
    original = pd.read_csv(
        PROJECT_DIR / "data/processed/features.csv"
    )
    larger = pd.read_csv(
        PROJECT_DIR / "reports/baseline_v1_fault_size_014.csv"
    )

    # Z pierwszej tabeli wybieramy tylko uszkodzenia przy 0 HP.
    original = original[
        (original["load_hp"] == 0)
        & original["label"].isin(CLASSES)
    ].copy()

    larger = larger[
        (larger["load_hp"] == 0)
        & larger["label"].isin(CLASSES)
    ].copy()

    original["fault_diameter_inch"] = 0.007

    combined = pd.concat([original, larger], ignore_index=True)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        constrained_layout=True,
    )

    colors = ["lightblue", "peachpuff"]
    positions = [1, 2, 4, 5, 7, 8]

    for ax, feature, title in zip(axes, FEATURES, FEATURE_NAMES):
        groups = []

        for label in CLASSES:
            for size in [0.007, 0.014]:
                values = combined.loc[
                    (combined["label"] == label)
                    & (combined["fault_diameter_inch"] == size),
                    feature,
                ].dropna()

                if values.empty:
                    raise ValueError(f"Brak danych: {label}, {size}, {feature}")

                groups.append(values.to_numpy())

        boxes = ax.boxplot(
            groups,
            positions=positions,
            widths=0.65,
            patch_artist=True,
        )

        for index, box in enumerate(boxes["boxes"]):
            box.set_facecolor(colors[index % 2])

        ax.set_xticks([1.5, 4.5, 7.5])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

        # Progi zapisanej wersji modelu — służą wyłącznie jako odniesienie.
        if feature == "rms":
            ax.axhline(0.1015, color="red", linestyle="--", linewidth=1)

        if feature == "kurtosis":
            for threshold in [4.0978, 6.5630]:
                ax.axhline(
                    threshold,
                    color="red",
                    linestyle="--",
                    linewidth=1,
                )

    axes[0].set_ylabel("Jednostki źródłowe")
    axes[1].set_ylabel("Bez jednostki")
    axes[2].set_ylabel("Kurtoza Pearsona")

    axes[0].legend(handles=[
        Patch(facecolor=colors[0], label="Defekt 0,007 cala"),
        Patch(facecolor=colors[1], label="Defekt 0,014 cala"),
    ])

    fig.suptitle("Zmiana rozkładów cech przy większym defekcie — 0 HP")

    output = PROJECT_DIR / "reports/compare_fault_sizes.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print("Mediany cech:")
    print(
        combined.groupby(["label", "fault_diameter_inch"])[FEATURES]
        .median()
        .round(4)
    )
    print(f"\nZapisano wykres: {output}")


if __name__ == "__main__":
    main()