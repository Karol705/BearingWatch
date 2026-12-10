from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert, welch


PROJECT_DIR = Path(__file__).resolve().parents[1]
FS = 12_000
WINDOW_SIZE = 2048


def main():
    data = loadmat(PROJECT_DIR / "data/raw/105.mat")
    signal = data["X105_DE_time"].ravel().astype(float)

    # Fragment ze środka nagrania: początek w 2. sekundzie.
    start = 2 * FS
    stop = start + WINDOW_SIZE

    # Kontekst po obu stronach zmniejsza wpływ brzegów transformacji
    # na oglądany fragment. To na razie wizualizacja, nie ekstraktor ML.
    context = WINDOW_SIZE
    extended = signal[start - context:stop + context].copy()
    extended -= extended.mean()

    extended_envelope = np.abs(hilbert(extended))

    window = extended[context:context + WINDOW_SIZE]
    envelope = extended_envelope[context:context + WINDOW_SIZE]
    time = np.arange(WINDOW_SIZE) / FS

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 7),
        constrained_layout=True,
    )

    axes[0].plot(
        time, window,
        linewidth=0.7,
        color="steelblue",
        label="Sygnał po odjęciu średniej",
    )
    axes[0].plot(
        time, envelope,
        linewidth=1,
        color="darkorange",
        label="Obwiednia",
    )
    axes[0].plot(
        time, -envelope,
        linewidth=1,
        color="darkorange",
        alpha=0.6,
        label="Odbicie obwiedni względem zera",
    )
    axes[0].set(
        title="Nagranie 105 — sygnał i obwiednia",
        xlabel="Czas od początku fragmentu [s]",
        ylabel="Jednostki źródłowe",
    )
    axes[0].legend()

    # Powiększenie tych samych danych: 30 ms.
    zoom = time < 0.03

    axes[1].plot(
        time[zoom], window[zoom],
        linewidth=1,
        color="steelblue",
        label="Sygnał",
    )
    axes[1].plot(
        time[zoom], envelope[zoom],
        linewidth=1.5,
        color="darkorange",
        label="Obwiednia",
    )
    axes[1].plot(
        time[zoom], -envelope[zoom],
        linewidth=1,
        color="darkorange",
        alpha=0.6,
    )
    axes[1].set(
        title="Powiększenie — pierwsze 30 ms fragmentu",
        xlabel="Czas od początku fragmentu [s]",
        ylabel="Jednostki źródłowe",
    )
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    output = PROJECT_DIR / "reports/envelope_105.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print(f"Zapisano: {output}")

        # Te same ustawienia dla sygnału i jego obwiedni.
    settings = {
        "fs": FS,
        "window": "hann",
        "nperseg": 1024,
        "noverlap": 512,
        "detrend": "constant",
        "scaling": "density",
    }

    frequency, signal_psd = welch(window, **settings)
    envelope_frequency, envelope_psd = welch(envelope, **settings)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(11, 7),
        constrained_layout=True,
    )

    axes[0].semilogy(
        frequency,
        np.maximum(signal_psd, np.finfo(float).tiny),
        color="steelblue",
    )
    axes[0].set(
        title="PSD sygnału — częstotliwości oscylacji",
        xlabel="Częstotliwość [Hz]",
        ylabel="PSD [jednostki źródłowe²/Hz]",
        xlim=(0, FS / 2),
    )

    axes[1].plot(
        envelope_frequency,
        envelope_psd,
        color="darkorange",
    )
    axes[1].set(
        title="PSD obwiedni — częstotliwości zmian amplitudy",
        xlabel="Częstotliwość [Hz]",
        ylabel="PSD [jednostki źródłowe²/Hz]",
        xlim=(0, 1000),
    )

    for ax in axes:
        ax.grid(alpha=0.3)

    output = PROJECT_DIR / "reports/envelope_psd_105.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print(f"Zapisano: {output}")


if __name__ == "__main__":
    main()