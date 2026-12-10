import pandas as pd

tree = pd.read_csv("reports/baseline_v3_validation.csv")
forest = pd.read_csv("reports/random_forest_v1_validation.csv")

keys = ["recording_id", "window_id"]

comparison = tree[keys + ["label", "prediction"]].merge(
    forest[keys + ["label", "prediction"]],
    on=keys,
    suffixes=("_tree", "_forest"),
    validate="one_to_one",
)

assert len(comparison) == len(tree) == len(forest)
assert comparison["label_tree"].equals(comparison["label_forest"])

same = comparison["prediction_tree"] == comparison["prediction_forest"]
tree_correct = comparison["prediction_tree"] == comparison["label_tree"]
forest_correct = comparison["prediction_forest"] == comparison["label_tree"]

print(f"Identyczne predykcje: {same.sum()}/{len(comparison)}")
print("Las naprawił błędy drzewa:", (~tree_correct & forest_correct).sum())
print("Las zepsuł poprawne odpowiedzi drzewa:", (tree_correct & ~forest_correct).sum())