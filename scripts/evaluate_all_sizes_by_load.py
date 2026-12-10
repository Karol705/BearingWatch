from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from bearingwatch.config import FEATURES as BASE_FEATURES


PROJECT_DIR = Path(__file__).resolve().parents[1]
LABELS = ["ball", "inner_race", "normal", "outer_race"]


def main():
    df = pd.read_csv(
        PROJECT_DIR / "data/processed/features_base.csv"
    )

    if df["recording_id"].nunique() != 40:
        raise ValueError("Oczekiwano 40 nagrań.")

    if set(df["load_hp"]) != {0, 1, 2, 3}:
        raise ValueError("Oczekiwano obciążeń 0, 1, 2 i 3 HP.")

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Powtórzone okna.")

    if df.groupby("recording_id")["load_hp"].nunique().gt(1).any():
        raise ValueError("Nagranie ma przypisane różne obciążenia.")

    if not np.isfinite(
        df[BASE_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    df["diameter_mils"] = (
        df["fault_diameter_inch"] * 1000
    ).round().astype(int)

    expected_groups = {
        ("normal", 0),
        *{
            (label, diameter)
            for label in ["ball", "inner_race", "outer_race"]
            for diameter in [7, 14, 21]
        },
    }

    for load_hp, group in df.groupby("load_hp"):
        actual_groups = set(zip(
            group["label"], group["diameter_mils"]
        ))
        if actual_groups != expected_groups:
            raise ValueError(
                f"Nieprawidłowy zestaw klas i rozmiarów dla {load_hp} HP."
            )

    results = []
    prediction_tables = []

    for held_out_load in [0, 1, 2, 3]:
        train = df[df["load_hp"] != held_out_load].copy()
        validation = df[df["load_hp"] == held_out_load].copy()

        if not set(train["recording_id"]).isdisjoint(
            validation["recording_id"]
        ):
            raise ValueError("Nagranie występuje w obu zbiorach.")

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(train[BASE_FEATURES], train["label"])

        predictions = model.predict(validation[BASE_FEATURES])

        accuracy = accuracy_score(
            validation["label"], predictions
        )
        macro_f1 = f1_score(
            validation["label"],
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )
        train_accuracy = model.score(
            train[BASE_FEATURES], train["label"]
        )

        results.append({
            "held_out_load_hp": held_out_load,
            "train_accuracy": train_accuracy,
            "validation_accuracy": accuracy,
            "macro_f1": macro_f1,
            "validation_windows": len(validation),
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

        details["prediction"] = predictions
        details["correct"] = (
            details["label"] == details["prediction"]
        )
        prediction_tables.append(details)

        print(f"\nWalidacja: {held_out_load} HP")
        print(
            f"Trening: {train['recording_id'].nunique()} nagrań | "
            f"Walidacja: {validation['recording_id'].nunique()} nagrań"
        )
        print(f"Accuracy treningowa: {train_accuracy:.4f}")
        print(f"Accuracy walidacyjna: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")

        print("\nRaport klasyfikacji:")
        print(classification_report(
            validation["label"],
            predictions,
            labels=LABELS,
            digits=4,
            zero_division=0,
        ))

    results = pd.DataFrame(results)
    predictions = pd.concat(prediction_tables, ignore_index=True)

    per_recording = (
        predictions.groupby(
            ["load_hp", "recording_id", "label", "fault_diameter_inch"]
        )["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
    )

    matrix = confusion_matrix(
        predictions["label"],
        predictions["prediction"],
        labels=LABELS,
    )
    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    )

    output_dir = PROJECT_DIR / "reports/all_sizes_by_load"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    per_recording.to_csv(output_dir / "per_recording.csv")
    matrix_df.to_csv(output_dir / "confusion_matrix.csv")

    print("\nPodsumowanie podziałów:")
    print(results.round(4).to_string(index=False))

    print(
        "\nŚrednie macro-F1: "
        f"{results['macro_f1'].mean():.4f}"
    )
    print(
        "Najgorsze macro-F1: "
        f"{results['macro_f1'].min():.4f}"
    )

    print("\nŁączna macierz pomyłek z czterech walidacji:")
    print("Wiersze: rzeczywiste; kolumny: przewidziane")
    print(matrix_df)

    print("\nNagrania z błędami:")
    print(
        per_recording[per_recording["accuracy"] < 1]
        .round(4)
        .to_string()
    )

    print(f"\nZapisano raporty: {output_dir}")


if __name__ == "__main__":
    main()