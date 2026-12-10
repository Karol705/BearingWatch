from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert, welch


PROJECT_DIR = Path(__file__).resolve().parents[1]
FS = 12_000
WINDOW_SIZE = 2048

RECORDINGS = [
    (105, 0.007),
    (169, 0.014),
    (209, 0.021),
]


def main():
    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, 9),
        sharex=True,
        constrained_layout=True,
    )

    for ax, (recording_id, diameter) in zip(axes, RECORDINGS):
        path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"
        data = loadmat(path)
        signal = data[f"X{recording_id}_DE_time"].ravel().astype(float)

        # Ten sam fragment czasu i sposób obliczeń co wcześniej.
        start = 2 * FS
        context = WINDOW_SIZE

        extended = signal[
            start - context:start + WINDOW_SIZE + context
        ].copy()
        extended -= extended.mean()

        extended_envelope = np.abs(hilbert(extended))
        envelope = extended_envelope[
            context:context + WINDOW_SIZE
        ]

        frequency, psd = welch(
            envelope,
            fs=FS,
            window="hann",
            nperseg=1024,
            noverlap=512,
            detrend="constant",
            scaling="density",
        )

        # Zakres tylko do wizualnego porównania.
        visible = (frequency > 0) & (frequency <= 1000)
        f = frequency[visible]
        p = psd[visible]

        # Wyrównujemy wysokość największego szczytu do 1.
        # Porównujemy położenie szczytów, nie bezwzględną moc.
        if p.max() <= 0:
            raise ValueError(f"{recording_id}: brak zmiennej obwiedni.")

        normalized = p / p.max()
        peak_frequency = f[np.argmax(p)]

        ax.plot(f, normalized, color="darkorange")
        ax.set(
            title=(
                f"{recording_id}: bieżnia wewnętrzna, "
                f"{diameter:.3f} cala, 0 HP"
            ),
            ylabel="PSD / maksimum",
            ylim=(0, 1.1),
        )
        ax.grid(alpha=0.3)

        print(
            f"{recording_id} | {diameter:.3f} cala | "
            f"Największy szczyt w zakresie 0–1000 Hz: "
            f"{peak_frequency:.1f} Hz"
        )

    axes[-1].set(
        xlabel="Częstotliwość zmian obwiedni [Hz]",
        xlim=(0, 1000),
    )

    output = PROJECT_DIR / "reports/envelopes_inner_race.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print(f"\nZapisano: {output}")


if __name__ == "__main__":
    main()