from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier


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

MODELS = {
    "decision_tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=4,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
    ),
}


def main():
    df = pd.read_csv(
        PROJECT_DIR / "data/processed/features_all_loads.csv"
    )

    if set(df["load_hp"]) != {0, 1, 2, 3}:
        raise ValueError("Oczekiwano obciążeń 0, 1, 2 i 3 HP.")

    if df.groupby("recording_id")["load_hp"].nunique().gt(1).any():
        raise ValueError("Jedno nagranie ma przypisane różne obciążenia.")

    labels = sorted(df["label"].unique())
    fold_results = []
    prediction_tables = []

    for held_out_load in sorted(df["load_hp"].unique()):
        train = df[df["load_hp"] != held_out_load].copy()
        validation = df[df["load_hp"] == held_out_load].copy()

        if not set(train["recording_id"]).isdisjoint(
            validation["recording_id"]
        ):
            raise ValueError("Nagranie występuje w obu zbiorach.")

        if set(train["label"]) != set(validation["label"]):
            raise ValueError("Zbiory zawierają różne klasy.")

        X_train = train[FEATURES]
        y_train = train["label"]
        X_val = validation[FEATURES]
        y_val = validation["label"]

        print(f"\nWalidacja: {held_out_load} HP")
        print(
            f"Trening: {len(train)} okien, "
            f"{train['recording_id'].nunique()} nagrań"
        )
        print(
            f"Walidacja: {len(validation)} okien, "
            f"{validation['recording_id'].nunique()} nagrań"
        )

        for model_name, template in MODELS.items():
            # Nowy, niewytrenowany model dla każdego podziału.
            model = clone(template)
            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            train_accuracy = model.score(X_train, y_train)
            val_accuracy = accuracy_score(y_val, predictions)
            macro_f1 = f1_score(
                y_val,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )

            fold_results.append({
                "model": model_name,
                "held_out_load_hp": held_out_load,
                "train_accuracy": train_accuracy,
                "validation_accuracy": val_accuracy,
                "macro_f1": macro_f1,
            })

            details = validation[
                [
                    "recording_id",
                    "load_hp",
                    "fault_diameter_inch",
                    "window_id",
                    "label",
                ]
            ].copy()

            details["model"] = model_name
            details["prediction"] = predictions
            details["correct"] = (
                details["label"] == details["prediction"]
            )
            prediction_tables.append(details)

            print(
                f"{model_name}: "
                f"train accuracy={train_accuracy:.3f}, "
                f"val accuracy={val_accuracy:.3f}, "
                f"macro-F1={macro_f1:.3f}"
            )

    results = pd.DataFrame(fold_results)
    predictions = pd.concat(prediction_tables, ignore_index=True)

    summary = results.groupby("model").agg(
        mean_accuracy=("validation_accuracy", "mean"),
        mean_macro_f1=("macro_f1", "mean"),
        worst_macro_f1=("macro_f1", "min"),
    )

    per_recording = (
        predictions.groupby(
            [
                "model",
                "load_hp",
                "recording_id",
                "label",
                "fault_diameter_inch",
            ]
        )["correct"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "accuracy", "count": "windows"})
        .reset_index()
    )

    output_dir = PROJECT_DIR / "reports/load_generalization"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv")
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    per_recording.to_csv(
        output_dir / "per_recording.csv",
        index=False,
    )

    print("\nWyniki poszczególnych podziałów:")
    print(results.round(4).to_string(index=False))

    print("\nPodsumowanie czterech podziałów:")
    print(summary.round(4).to_string())

    print(f"\nZapisano raporty: {output_dir}")


if __name__ == "__main__":
    main()