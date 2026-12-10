from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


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

FAULT_LABELS = ["ball", "inner_race", "outer_race"]


def main():
    known = pd.read_csv(
        PROJECT_DIR / "data/processed/features_all_loads.csv"
    )
    new = pd.read_csv(
        PROJECT_DIR / "reports/new_diameter_021/predictions.csv"
    )

    columns = [
        "recording_id",
        "load_hp",
        "label",
        "fault_diameter_inch",
        "window_id",
        *FEATURES,
    ]

    # Nie przenosimy wcześniejszych predykcji ani kolumny correct.
    df = pd.concat(
        [known[columns], new[columns]],
        ignore_index=True,
    )

    # Rozmiar w tysięcznych cala: 0, 7, 14, 21.
    df["diameter_mils"] = (
        df["fault_diameter_inch"] * 1000
    ).round().astype(int)

    if set(df["diameter_mils"]) != {0, 7, 14, 21}:
        raise ValueError("Nieoczekiwany zestaw rozmiarów.")

    if df.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Powtórzone okna w zbiorze.")

    results = []
    prediction_tables = []

    for held_out in [7, 14, 21]:
        # Zdrowe nagrania (rozmiar 0) pozostają w treningu.
        train = df[df["diameter_mils"] != held_out].copy()
        validation = df[df["diameter_mils"] == held_out].copy()

        if not set(train["recording_id"]).isdisjoint(
            validation["recording_id"]
        ):
            raise ValueError("Nagranie występuje w obu zbiorach.")

        if set(validation["label"]) != set(FAULT_LABELS):
            raise ValueError("Brakuje klasy uszkodzenia w walidacji.")

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(train[FEATURES], train["label"])

        validation["prediction"] = model.predict(
            validation[FEATURES]
        )
        validation["correct"] = (
            validation["label"] == validation["prediction"]
        )

        accuracy = accuracy_score(
            validation["label"],
            validation["prediction"],
        )
        macro_f1 = f1_score(
            validation["label"],
            validation["prediction"],
            labels=FAULT_LABELS,
            average="macro",
            zero_division=0,
        )
        false_normal = validation["prediction"].eq("normal").sum()

        results.append({
            "held_out_diameter_inch": held_out / 1000,
            "train_accuracy": model.score(
                train[FEATURES], train["label"]
            ),
            "validation_accuracy": accuracy,
            "macro_f1_faults": macro_f1,
            "fault_windows_predicted_normal": int(false_normal),
            "validation_windows": len(validation),
        })

        prediction_tables.append(validation)

        print(f"\nOdłożony rozmiar: {held_out / 1000:.3f} cala")
        print(
            f"Trening: {train['recording_id'].nunique()} nagrań | "
            f"Walidacja: {validation['recording_id'].nunique()} nagrań"
        )
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1 trzech klas uszkodzeń: {macro_f1:.4f}")
        print(f"Uszkodzone uznane za zdrowe: {false_normal}")

        print("\nTrafność według klasy:")
        print(
            validation.groupby("label")["correct"]
            .mean()
            .round(4)
            .to_string()
        )

    results = pd.DataFrame(results)
    predictions = pd.concat(prediction_tables, ignore_index=True)

    per_recording = (
        predictions.groupby(
            ["fault_diameter_inch", "load_hp", "recording_id", "label"]
        )["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
    )

    output_dir = PROJECT_DIR / "reports/diameter_generalization"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    per_recording.to_csv(output_dir / "per_recording.csv")

    print("\nPodsumowanie:")
    print(results.round(4).to_string(index=False))
    print(f"\nZapisano raporty: {output_dir}")


if __name__ == "__main__":
    main()