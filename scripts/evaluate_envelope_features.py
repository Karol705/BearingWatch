from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from scripts.build_envelope_features import (
    BASE_FEATURES,
    ENVELOPE_FEATURES,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
FAULT_LABELS = ["ball", "inner_race", "outer_race"]

FEATURE_SETS = {
    "base": BASE_FEATURES,
    "with_envelope": BASE_FEATURES + ENVELOPE_FEATURES,
    "envelope_only": ENVELOPE_FEATURES,
}


def main():
    df = pd.read_csv(
        PROJECT_DIR / "data/processed/features_with_envelope.csv"
    )

    df["diameter_mils"] = (
        df["fault_diameter_inch"] * 1000
    ).round().astype(int)

    if set(df["diameter_mils"]) != {0, 7, 14, 21}:
        raise ValueError("Nieoczekiwany zestaw rozmiarów.")

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Powtórzone okna.")

    all_features = BASE_FEATURES + ENVELOPE_FEATURES
    if not np.isfinite(df[all_features].to_numpy(dtype=float)).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    results = []
    prediction_tables = []

    for held_out in [7, 14, 21]:
        train = df[df["diameter_mils"] != held_out].copy()
        validation = df[df["diameter_mils"] == held_out].copy()

        if not set(train["recording_id"]).isdisjoint(
            validation["recording_id"]
        ):
            raise ValueError("Nagranie występuje w obu zbiorach.")

        if set(validation["label"]) != set(FAULT_LABELS):
            raise ValueError("Brakuje klasy uszkodzenia w walidacji.")

        print(f"\nOdłożony rozmiar: {held_out / 1000:.3f} cala")

        for variant, features in FEATURE_SETS.items():
            model = RandomForestClassifier(
                n_estimators=300,
                max_depth=4,
                max_features="sqrt",
                bootstrap=True,
                random_state=42,
                n_jobs=-1,
            )

            model.fit(train[features], train["label"])

            predictions = model.predict(validation[features])

            accuracy = accuracy_score(
                validation["label"],
                predictions,
            )
            macro_f1 = f1_score(
                validation["label"],
                predictions,
                labels=FAULT_LABELS,
                average="macro",
                zero_division=0,
            )
            false_normal = int(np.sum(predictions == "normal"))

            results.append({
                "variant": variant,
                "held_out_diameter_inch": held_out / 1000,
                "train_accuracy": model.score(
                    train[features], train["label"]
                ),
                "validation_accuracy": accuracy,
                "macro_f1_faults": macro_f1,
                "false_normal": false_normal,
            })

            details = validation[
                [
                    "recording_id",
                    "load_hp",
                    "label",
                    "fault_diameter_inch",
                    "window_id",
                ]
            ].copy()

            details["variant"] = variant
            details["prediction"] = predictions
            details["correct"] = (
                details["label"] == details["prediction"]
            )
            prediction_tables.append(details)

            print(
                f"{variant}: accuracy={accuracy:.4f}, "
                f"macro-F1={macro_f1:.4f}, "
                f"uszkodzone uznane za zdrowe={false_normal}"
            )

            print(
                details.groupby("label")["correct"]
                .mean()
                .round(4)
                .to_string()
            )

    results = pd.DataFrame(results)
    predictions = pd.concat(prediction_tables, ignore_index=True)

    per_recording = (
        predictions.groupby(
            [
                "variant",
                "fault_diameter_inch",
                "load_hp",
                "recording_id",
                "label",
            ]
        )["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
    )

    comparison = results.pivot(
        index="held_out_diameter_inch",
        columns="variant",
        values="macro_f1_faults",
    )
    comparison["difference"] = (
        comparison["with_envelope"] - comparison["base"]
    )

    output_dir = PROJECT_DIR / "reports/envelope_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    per_recording.to_csv(output_dir / "per_recording.csv")
    comparison.to_csv(output_dir / "comparison.csv")

    print("\nWszystkie wyniki:")
    print(results.round(4).to_string(index=False))

    print("\nPorównanie macro-F1 — dodatnia różnica oznacza poprawę:")
    print(comparison.round(4).to_string())

    print(f"\nZapisano raporty: {output_dir}")


if __name__ == "__main__":
    main()