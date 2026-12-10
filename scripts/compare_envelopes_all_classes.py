from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert, resample_poly, welch


PROJECT_DIR = Path(__file__).resolve().parents[1]
FS = 12_000
WINDOW_SIZE = 2048

# label, recording_id, rozmiar defektu, próbkowanie źródłowe
RECORDINGS = [
    ("normal", 97, 0.000, 48_000),
    ("ball", 118, 0.007, 12_000),
    ("ball", 185, 0.014, 12_000),
    ("ball", 222, 0.021, 12_000),
    ("inner_race", 105, 0.007, 12_000),
    ("inner_race", 169, 0.014, 12_000),
    ("inner_race", 209, 0.021, 12_000),
    ("outer_race", 130, 0.007, 12_000),
    ("outer_race", 197, 0.014, 12_000),
    ("outer_race", 234, 0.021, 12_000),
]

CLASS_NAMES = {
    "normal": "Zdrowe łożysko",
    "ball": "Uszkodzenie kulki",
    "inner_race": "Uszkodzenie bieżni wewnętrznej",
    "outer_race": "Uszkodzenie bieżni zewnętrznej",
}

COLORS = {
    0.000: "gray",
    0.007: "steelblue",
    0.014: "darkorange",
    0.021: "green",
}


def load_signal(recording_id, source_fs):
    path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"
    data = loadmat(path)

    keys = [key for key in data if key.endswith("_DE_time")]
    if len(keys) != 1:
        raise ValueError(f"{path.name}: niejednoznaczny kanał DE.")

    signal = np.asarray(data[keys[0]]).ravel().astype(float)

    if not np.isfinite(signal).all():
        raise ValueError(f"{path.name}: sygnał zawiera NaN lub inf.")

    if source_fs == 48_000:
        signal = resample_poly(signal, up=1, down=4)
    elif source_fs != FS:
        raise ValueError("Nieobsługiwane próbkowanie.")

    return signal


def mean_envelope_psd(signal):
    spectra = []

    for start in range(0, len(signal) - WINDOW_SIZE + 1, WINDOW_SIZE):
        window = signal[start:start + WINDOW_SIZE].copy()
        window -= window.mean()

        # Każde okno przetwarzamy niezależnie.
        # Odbicie na brzegach łagodzi efekty brzegowe transformacji.
        padded = np.pad(
            window,
            (WINDOW_SIZE, WINDOW_SIZE),
            mode="reflect",
        )
        envelope = np.abs(hilbert(padded))[
            WINDOW_SIZE:2 * WINDOW_SIZE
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
        spectra.append(psd)

    if not spectra:
        raise ValueError("Nagranie jest krótsze niż jedno okno.")

    return frequency, np.mean(spectra, axis=0), len(spectra)


def main():
    labels = list(CLASS_NAMES)

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 12),
        sharex=True,
        constrained_layout=True,
    )
    axes_by_label = dict(zip(labels, axes))

    for label, recording_id, diameter, source_fs in RECORDINGS:
        signal = load_signal(recording_id, source_fs)
        frequency, mean_psd, n_windows = mean_envelope_psd(signal)

        visible = (frequency > 0) & (frequency <= 1000)
        f = frequency[visible]
        p = mean_psd[visible]

        if not np.isfinite(p).all() or p.max() <= 0:
            raise ValueError(f"{recording_id}: nieprawidłowe PSD.")

        # Normalizacja dopiero po uśrednieniu PSD.
        normalized = p / p.max()
        peak_frequency = f[np.argmax(p)]

        legend = (
            f"{recording_id}: zdrowe"
            if label == "normal"
            else f"{recording_id}: {diameter:.3f} cala"
        )

        axes_by_label[label].plot(
            f,
            normalized,
            color=COLORS[diameter],
            linewidth=1.2,
            label=legend,
        )

        print(
            f"{recording_id} | {label:10s} | "
            f"{n_windows} okien | "
            f"Największy szczyt średniego PSD w zakresie "
            f"0–1000 Hz: {peak_frequency:.1f} Hz"
        )

    for label, ax in axes_by_label.items():
        ax.set(
            title=f"{CLASS_NAMES[label]} — 0 HP",
            ylabel="Średnie PSD / maksimum",
            ylim=(0, 1.08),
        )
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set(
        xlabel="Częstotliwość zmian obwiedni [Hz]",
        xlim=(0, 1000),
    )

    output = PROJECT_DIR / "reports/envelopes_all_classes_0hp.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print(f"\nZapisano: {output}")


if __name__ == "__main__":
    main()