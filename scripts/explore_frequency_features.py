from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from bearingwatch.features import calculate_band_features


PROJECT_DIR = Path(__file__).resolve().parents[1]
FS = 12_000
WINDOW_SIZE = 2048




def main():
    data = loadmat(PROJECT_DIR / "data/raw/105.mat")
    signal = data["X105_DE_time"].ravel()

    # Na początek analizujemy pierwsze pełne okno.
    window = signal[:WINDOW_SIZE]

    edges, powers, shares = calculate_band_features(window, FS)

    labels = []

    for low, high, power, share in zip(
        edges[:-1], edges[1:], powers, shares
    ):
        label = f"{low:.0f}–{high:.0f}"
        labels.append(label)

        print(
            f"{label} Hz: "
            f"moc={power:.6f}, udział={share:.2%}"
        )

    print(f"\nSuma udziałów: {shares.sum():.6f}")

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.bar(labels, shares * 100, color="steelblue")
    ax.set(
        title="Rozkład mocy w pierwszym oknie — 105.mat",
        xlabel="Pasmo częstotliwości [Hz]",
        ylabel="Udział mocy [%]",
    )
    ax.grid(axis="y", alpha=0.3)

    output = PROJECT_DIR / "reports/frequency_bands.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()