"""Wczytywanie kanału DE i resampling."""
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

def load_signal(path, signal_key, source_fs, target_fs):
    data = loadmat(path)

    if signal_key not in data:
        available = [
            key for key in data if key.endswith("_DE_time")
        ]
        raise ValueError(
            f"Brak klucza {signal_key}. Dostępne kanały DE: {available}"
        )

    if not signal_key.endswith("_DE_time"):
        raise ValueError("Ten model korzysta z kanału DE.")

    raw = np.asarray(data[signal_key])

    if raw.ndim != 2 or 1 not in raw.shape:
        raise ValueError("Oczekiwano wektora sygnału.")

    signal = raw.ravel().astype(float)

    if not np.isfinite(signal).all():
        raise ValueError("Sygnał zawiera NaN lub nieskończoność.")

    if source_fs == target_fs:
        return signal

    if source_fs == 48_000 and target_fs == 12_000:
        return resample_poly(signal, up=1, down=4)

    raise ValueError("Nieobsługiwana zmiana próbkowania.")
