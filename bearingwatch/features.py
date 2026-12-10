"""Cechy czasowe i widmowe; zachowane obliczenia."""
import numpy as np
from scipy.stats import kurtosis
from scipy.integrate import trapezoid
from scipy.signal import welch

def calculate_rms(signal):
    return np.sqrt(np.mean(signal ** 2))

def calculate_window_features(signal, window_size):
    """Oblicz trzy cechy dla pełnych, nienakładających się okien."""
    rms_values = []
    crest_values = []
    kurtosis_values = []

    for start in range(0, len(signal) - window_size + 1, window_size):
        window = signal[start:start + window_size]
        window_rms = calculate_rms(window)
        peak = np.max(np.abs(window))

        rms_values.append(window_rms)
        crest_values.append(peak / window_rms if window_rms > 0 else np.nan)
        kurtosis_values.append(kurtosis(window, fisher=False, bias=False))

    return (
        np.asarray(rms_values),
        np.asarray(crest_values),
        np.asarray(kurtosis_values),
    )

def calculate_band_features(window, fs):
    frequency, psd = welch(
        window,
        fs=fs,
        window="hann",
        nperseg=1024,
        noverlap=512,
        detrend="constant",
        scaling="density",
    )

    edges = np.linspace(0, fs / 2, 7)
    band_powers = []

    for low, high in zip(edges[:-1], edges[1:]):
        # Punkty wewnątrz pasma oraz jego dokładne granice.
        inside = (frequency > low) & (frequency < high)
        band_frequency = np.concatenate((
            [low],
            frequency[inside],
            [high],
        ))

        # Granica pasma nie zawsze pokrywa się z punktem PSD.
        band_psd = np.interp(band_frequency, frequency, psd)

        power = trapezoid(band_psd, x=band_frequency)
        band_powers.append(power)

    band_powers = np.asarray(band_powers)
    total_power = band_powers.sum()

    if not np.isfinite(total_power) or total_power <= 0:
        raise ValueError("Nie można wyznaczyć udziałów mocy tego okna.")

    relative_powers = band_powers / total_power
    return edges, band_powers, relative_powers
