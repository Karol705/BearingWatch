from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.io import loadmat
from scipy.signal import hilbert, resample_poly, welch


PROJECT_DIR = Path(__file__).resolve().parents[1]
FS = 12_000
WINDOW_SIZE = 2048

BASE_FEATURES = [
    "rms",
    "crest_factor",
    "kurtosis",
    "band_0_1000",
    "band_1000_2000",
    "band_2000_3000",
    "band_3000_4000",
    "band_4000_5000",
    "band_5000_6000",
]

ENVELOPE_EDGES = [0, 50, 100, 150, 200, 250, 300, 400, 600, 1000]

ENVELOPE_FEATURES = [
    f"env_band_{low}_{high}"
    for low, high in zip(ENVELOPE_EDGES[:-1], ENVELOPE_EDGES[1:])
]


def calculate_envelope_features(window):
    centered = window - window.mean()

    padded = np.pad(
        centered,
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

    powers = []

    for low, high in zip(ENVELOPE_EDGES[:-1], ENVELOPE_EDGES[1:]):
        inside = (frequency > low) & (frequency < high)

        band_frequency = np.concatenate((
            [low],
            frequency[inside],
            [high],
        ))

        # Wartości PSD dokładnie na granicach pasma.
        band_psd = np.interp(band_frequency, frequency, psd)

        powers.append(trapezoid(band_psd, x=band_frequency))

    powers = np.asarray(powers)
    total = powers.sum()

    if not np.isfinite(powers).all() or total <= 0:
        raise ValueError("Nieprawidłowa moc obwiedni.")

    # Udziały względem mocy obwiedni w zakresie 0–1000 Hz.
    return powers / total


def load_signal(recording_id, source_fs):
    path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"
    data = loadmat(path)

    key = f"X{int(recording_id):03d}_DE_time"

    if key not in data:
        available = [
            name for name in data
            if name.endswith("_DE_time")
        ]
        raise ValueError(
            f"{path.name}: brak oczekiwanego klucza {key}. "
            f"Dostępne kanały DE: {available}"
        )

    raw = np.asarray(data[key])
    if raw.ndim != 2 or 1 not in raw.shape:
        raise ValueError(f"{path.name}: oczekiwano wektora sygnału.")

    signal = raw.ravel().astype(float)

    if not np.isfinite(signal).all():
        raise ValueError(f"{path.name}: nieprawidłowe próbki.")

    if source_fs == 48_000:
        signal = resample_poly(signal, up=1, down=4)
    elif source_fs != FS:
        raise ValueError(f"Nieobsługiwane próbkowanie: {source_fs}")

    return signal


def main():
    known = pd.read_csv(
        PROJECT_DIR / "data/processed/features_all_loads.csv"
    )
    new = pd.read_csv(
        PROJECT_DIR / "reports/new_diameter_021/predictions.csv"
    )
    catalog = pd.read_csv(PROJECT_DIR / "data/recordings.csv")

    columns = [
        "recording_id",
        "load_hp",
        "label",
        "fault_diameter_inch",
        "window_id",
        *BASE_FEATURES,
    ]

    # Bierzemy cechy i metadane. Nie używamy wcześniejszych predykcji.
    base = pd.concat(
        [known[columns], new[columns]],
        ignore_index=True,
    )

    if base.duplicated(["recording_id", "window_id"]).any():
        raise ValueError("Powtórzone okna w tabeli bazowej.")

    if base["recording_id"].nunique() != 40:
        raise ValueError("Oczekiwano 40 nagrań.")

    source_rates = dict(zip(
        catalog["recording_id"],
        catalog["source_fs"],
    ))

    # Zweryfikowane nagrania defektu 0.021 cala: DE, 12 kHz.
    new_ids = [
        209, 210, 211, 212,
        222, 223, 224, 225,
        234, 235, 236, 237,
    ]
    source_rates.update({recording_id: FS for recording_id in new_ids})

    rows = []

    for recording_id, group in base.groupby("recording_id"):
        if recording_id not in source_rates:
            raise ValueError(f"Brak próbkowania dla {recording_id}.")

        signal = load_signal(
            recording_id,
            source_rates[recording_id],
        )
        n_windows = len(signal) // WINDOW_SIZE

        expected_ids = set(range(n_windows))
        if set(group["window_id"]) != expected_ids:
            raise ValueError(
                f"{recording_id}: okna nie zgadzają się z tabelą bazową."
            )

        for window_id in range(n_windows):
            start = window_id * WINDOW_SIZE
            window = signal[start:start + WINDOW_SIZE]

            shares = calculate_envelope_features(window)

            row = {
                "recording_id": recording_id,
                "window_id": window_id,
            }
            row.update(dict(zip(ENVELOPE_FEATURES, shares)))
            rows.append(row)

        print(f"{recording_id}: {n_windows} okien")

    envelope_df = pd.DataFrame(rows)

    # Łączymy po tożsamości okna, nie po kolejności wierszy.
    result = base.merge(
        envelope_df,
        on=["recording_id", "window_id"],
        how="left",
        validate="one_to_one",
    )

    all_features = BASE_FEATURES + ENVELOPE_FEATURES

    if not np.isfinite(
        result[all_features].to_numpy(dtype=float)
    ).all():
        raise ValueError("Cechy zawierają NaN lub nieskończoność.")

    if not np.allclose(
        result[ENVELOPE_FEATURES].sum(axis=1),
        1.0,
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("Udziały mocy obwiedni nie sumują się do 1.")

    result = result.sort_values(
        ["recording_id", "window_id"]
    ).reset_index(drop=True)

    output = (
        PROJECT_DIR / "data/processed/features_with_envelope.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    print("\nLiczba okien według klasy i rozmiaru:")
    print(pd.crosstab(
        result["label"],
        result["fault_diameter_inch"],
    ))

    print(f"\nNagrania: {result['recording_id'].nunique()}")
    print(f"Okna: {len(result)}")
    print(f"Cechy: {len(all_features)}")
    print(f"Zapisano: {output}")


if __name__ == "__main__":
    main()