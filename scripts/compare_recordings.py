from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from scripts.explore_data import calculate_window_features


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_DIR / "reports"
WINDOW_SIZE = 2048

recordings = {
    "Bieżnia\n0 HP": ("105.mat", "X105_DE_time"),
    "Bieżnia\n1 HP": ("106.mat", "X106_DE_time"),
    "Kulka\n0 HP": ("118.mat", "X118_DE_time"),
    "Kulka\n1 HP": ("119.mat", "X119_DE_time"),
}

features = {}

for label, (filename, signal_key) in recordings.items():
    data = loadmat(PROJECT_DIR / "data/raw" / filename)
    signal = data[signal_key].ravel()

    features[label] = calculate_window_features(signal, WINDOW_SIZE)

feature_names = ["RMS", "Crest factor", "Kurtoza Pearsona"]
labels = list(features)

# Progi zaproponowane wcześniej na podstawie nagrań 0 HP.
# Nie dopasowujemy ich teraz do nowych danych.
thresholds = {
    "RMS": 0.2,
    "Kurtoza Pearsona": 4.0,
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 5),
    constrained_layout=True,
)

for index, (ax, name) in enumerate(zip(axes, feature_names)):
    values = [features[label][index] for label in labels]

    boxes = ax.boxplot(values, patch_artist=True)

    # Jeden kolor dla każdego rodzaju uszkodzenia
    colors = ["lightblue", "lightblue", "peachpuff", "peachpuff"]
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_title(name)
    ax.grid(axis="y", alpha=0.3)

    if name in thresholds:
        threshold = thresholds[name]
        ax.axhline(
            threshold,
            color="red",
            linestyle="--",
            label=f"Próg z danych 0 HP: {threshold}",
        )
        ax.legend(fontsize=8)

    for label, array in zip(labels, values):
        readable_label = label.replace("\n", " ")
        print(
            f"{name} | {readable_label}: "
            f"mediana={np.median(array):.3f}, "
            f"min={np.min(array):.3f}, "
            f"max={np.max(array):.3f}"
        )

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(REPORTS_DIR / "compare_loads.png", dpi=160)
plt.close(fig)