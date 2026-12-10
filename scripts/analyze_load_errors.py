from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "reports/load_generalization"


def main():
    df = pd.read_csv(REPORT_DIR / "predictions.csv")
    forest = df[df["model"] == "random_forest"].copy()

    forest["correct"] = forest["label"] == forest["prediction"]

    per_recording = (
        forest.groupby(
            ["load_hp", "recording_id", "label", "fault_diameter_inch"]
        )["correct"]
        .agg(["mean", "count", "sum"])
        .rename(columns={
            "mean": "accuracy",
            "count": "windows",
            "sum": "correct_windows",
        })
    )
    per_recording["errors"] = (
        per_recording["windows"] - per_recording["correct_windows"]
    )

    print("Nagrania, na których las popełnił błędy:")
    print(
        per_recording[per_recording["errors"] > 0]
        .round(4)
        .to_string()
    )

    errors = forest[~forest["correct"]]

    print("\nJakie klasy zostały pomylone:")
    print(
        errors.groupby(
            ["load_hp", "recording_id", "label", "prediction"]
        )
        .size()
        .rename("errors")
        .to_string()
    )


if __name__ == "__main__":
    main()