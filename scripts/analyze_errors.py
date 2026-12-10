import pandas as pd

features = pd.read_csv("data/processed/features_v3.csv")
predictions = pd.read_csv("reports/baseline_v3_validation.csv")

bands = [
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]

# To samo uszkodzenie i rozmiar, różne obciążenia.
print("Mediany pasm: bieżnia wewnętrzna 0.014 cala")
print(
    features[features["recording_id"].isin([169, 170])]
    .groupby("recording_id")[bands]
    .median()
    .round(4)
)

# W którym miejscu drzewo skierowało błędne okna do klasy ball?
errors = predictions[
    (predictions["recording_id"] == 170)
    & (predictions["prediction"] != predictions["label"])
].copy()

# Progi przepisane z wydruku są zaokrąglone.
first_branch = errors["band_2000_3000"] <= 0.3448

print("\nLiczba błędnych okien:", len(errors))
print("Poszły w lewo przy pierwszym podziale:", first_branch.sum())
print("Poszły w prawo przy pierwszym podziale:", (~first_branch).sum())

print("\nMediany cech błędnych okien:")
print(errors[bands].median().round(4))

features["band_2000_4000"] = (
    features["band_2000_3000"] + features["band_3000_4000"]
)

print("\nŁączny udział mocy 2000–4000 Hz:")
print(
    features[features["recording_id"].isin([169, 170])]
    .groupby("recording_id")["band_2000_4000"]
    .agg(["min", "median", "max"])
    .round(4)
)

print("\nPorównanie z pozostałymi nagraniami treningowymi:")
print(
    features[features["load_hp"] == 0]
    .groupby(["recording_id", "label", "fault_diameter_inch"])
    ["band_2000_4000"]
    .agg(["min", "median", "max"])
    .round(4)
)