"""Eksploracja nagrania CWRU: RMS, crest factor i kurtoza w oknach."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from bearingwatch.features import calculate_rms, calculate_window_features


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data/raw/105.mat"
REPORTS_DIR = PROJECT_DIR / "reports"
SIGNAL_KEY = "X105_DE_time"
RPM_KEY = "X105RPM"
SAMPLE_RATE = 12_000
WINDOW_SIZE = 2048




def load_signal(path):
    data = loadmat(path)

    print("Zmienne w pliku:")
    for name, value in data.items():
        if not name.startswith("__"):
            print(name, value.shape, value.dtype)

    signal = data[SIGNAL_KEY].ravel()
    rpm = data[RPM_KEY].item()
    return signal, rpm




def save_figure(fig, filename):
    fig.savefig(REPORTS_DIR / filename, dpi=160)
    plt.close(fig)


def plot_rms(times, rms_values, full_rms):
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(times, rms_values, marker=".", linewidth=1)
    ax.axhline(full_rms, color="red", linestyle="--", label="RMS całego nagrania")
    ax.set(
        xlabel="Czas [s]",
        ylabel="RMS [jednostki źródłowe]",
        title="Poziom drgań w kolejnych oknach",
    )
    ax.legend()
    save_figure(fig, "rms_over_time.png")


def plot_features(times, rms_values, crest_values, kurtosis_values, full_rms):
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9), sharex=True, constrained_layout=True
    )

    axes[0].plot(times, rms_values, marker=".", linewidth=1)
    axes[0].axhline(
        full_rms, color="red", linestyle="--", label="RMS całego nagrania"
    )
    axes[0].set(
        title="Poziom drgań w kolejnych oknach",
        ylabel="RMS [jednostki źródłowe]",
    )
    axes[0].legend()

    axes[1].plot(times, crest_values, marker=".", linewidth=1, color="purple")
    axes[1].set(
        title="Wysokość największego piku względem RMS",
        ylabel="Crest factor [bez jednostki]",
    )

    axes[2].plot(times, kurtosis_values, marker=".", linewidth=1, color="green")
    axes[2].axhline(
        3, color="gray", linestyle="--", label="Kurtoza rozkładu normalnego"
    )
    axes[2].set(
        title="Kurtoza w kolejnych oknach",
        xlabel="Czas [s]",
        ylabel="Kurtoza Pearsona",
    )
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    save_figure(fig, "rms_and_crest.png")


def plot_highest_crest_window(signal, crest_values, window_size, fs):
    window_idx = np.nanargmax(crest_values)
    start = window_idx * window_size
    window = signal[start:start + window_size]
    time = (start + np.arange(len(window))) / fs

    window_rms = calculate_rms(window)
    peak_idx = np.argmax(np.abs(window))
    peak = np.abs(window[peak_idx])
    crest = peak / window_rms

    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.plot(time, window, linewidth=0.8, label="Sygnał drgań")

    ax.axhline(
        window_rms, color="orange", linestyle="--", label="Poziomy +RMS i −RMS"
    )
    ax.axhline(-window_rms, color="orange", linestyle="--")
    ax.scatter(
        time[peak_idx], window[peak_idx], color="red", s=60, zorder=3,
        label="Największa wartość bezwzględna",
    )
    ax.set(
        title=f"Okno z największym crest factor: {crest:.2f}",
        xlabel="Czas [s]",
        ylabel="Amplituda [jednostki źródłowe]",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "highest_crest_window.png")

    print(f"Numer okna (od zera): {window_idx}")
    print(f"Początek okna: {start / fs:.3f} s")
    print(f"RMS: {window_rms:.4f}")
    print(f"Największa wartość bezwzględna: {peak:.4f}")
    print(f"Crest factor: {crest:.2f}")


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    signal, rpm = load_signal(DATA_FILE)
    full_rms = calculate_rms(signal)

    print(f"Liczba próbek: {signal.size}")
    print(f"Czas nagrania: {signal.size / SAMPLE_RATE:.2f} s")
    print(f"Prędkość obrotowa: {rpm} obr./min")
    print("Średnia:", np.mean(signal))
    print("RMS:", full_rms)

    rms_values, crest_values, kurtosis_values = calculate_window_features(
        signal, WINDOW_SIZE
    )
    times = (
        np.arange(len(rms_values)) * WINDOW_SIZE + WINDOW_SIZE / 2
    ) / SAMPLE_RATE

    print("Liczba okien:", len(rms_values))
    print("Pierwsze 5 wartości RMS:", rms_values[:5])
    print("Mediana kurtozy:", np.median(kurtosis_values))
    print("Zakres kurtozy:", kurtosis_values.min(), kurtosis_values.max())

    plot_rms(times, rms_values, full_rms)
    plot_features(times, rms_values, crest_values, kurtosis_values, full_rms)
    plot_highest_crest_window(signal, crest_values, WINDOW_SIZE, SAMPLE_RATE)


if __name__ == "__main__":
    main()