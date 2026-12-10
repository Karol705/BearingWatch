"""Tabela cech pełnych okien do model.predict()."""
import pandas as pd
from .config import BAND_FEATURES
from .features import calculate_window_features, calculate_band_features

def extract_features(signal, fs, window_size):
    if len(signal) < window_size:
        raise ValueError("Sygnał jest krótszy niż jedno okno.")

    rms_values, crest_values, kurtosis_values = (
        calculate_window_features(signal, window_size)
    )

    rows = []

    for window_id, (rms, crest, kurt) in enumerate(
        zip(rms_values, crest_values, kurtosis_values)
    ):
        start = window_id * window_size
        window = signal[start:start + window_size]

        _, _, shares = calculate_band_features(window, fs)

        row = {
            "window_id": window_id,
            "start_s": start / fs,
            "end_s": (start + window_size) / fs,
            "rms": rms,
            "crest_factor": crest,
            "kurtosis": kurt,
        }
        row.update(dict(zip(BAND_FEATURES, shares)))
        rows.append(row)

    return pd.DataFrame(rows)
