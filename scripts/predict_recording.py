import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd



# Zgodność z dotychczasowymi importami aplikacji i eksperymentów.
from bearingwatch.config import BAND_FEATURES, CLASS_NAMES
from bearingwatch.data import load_signal
from bearingwatch.inference import extract_features
from bearingwatch.plots import plot_predictions

PROJECT_DIR = Path(__file__).resolve().parents[1]








def main():
    parser = argparse.ArgumentParser(
        description="Predykcja stanu łożyska z nagrania kanału DE."
    )
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--signal-key",
        required=True,
        help="Dokładny klucz sygnału, np. X105_DE_time.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        required=True,
        choices=[12_000, 48_000],
        help="Źródłowe próbkowanie nagrania w Hz.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Opcjonalna ścieżka wynikowego CSV.",
    )
    args = parser.parse_args()

    artifact = joblib.load(
        PROJECT_DIR / "models/random_forest_demo_v1.joblib"
    )

    model = artifact["model"]
    features = artifact["features"]
    fs = artifact["sample_rate_hz"]
    window_size = artifact["window_size"]

    # Funkcje ekstrakcji odpowiadają obecnej konfiguracji modelu.
    if (
        fs != 12_000
        or window_size != 2048
        or artifact["window_step"] != window_size
    ):
        raise ValueError("Nieobsługiwana konfiguracja modelu.")

    signal = load_signal(
        args.file,
        args.signal_key,
        args.sample_rate,
        fs,
    )

    table = extract_features(signal, fs, window_size)
    X = table[features]

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Obliczone cechy zawierają NaN lub inf.")

    table["prediction"] = model.predict(X)

    # Rozkład klas przewidywanych dla kolejnych okien.
    counts = (
        table["prediction"]
        .value_counts()
        .reindex(model.classes_, fill_value=0)
    )

    summary = pd.DataFrame({
        "windows": counts,
        "share_percent": 100 * counts / len(table),
    })

    winners = counts[counts == counts.max()].index.tolist()

    print(f"\nPlik: {args.file.name}")
    print(f"Kanał: {args.signal_key}")
    print(f"Próbkowanie: {args.sample_rate} → {fs} Hz")
    print(f"Czas sygnału po przetworzeniu: {len(signal) / fs:.3f} s")
    print(f"Pełne okna: {len(table)}")
    print(f"Pominięte końcowe próbki: {len(signal) % window_size}")

    print("\nRozkład przewidywań:")
    print(summary.round(2).to_string())

    if len(winners) == 1:
        winner = winners[0]
        share = summary.loc[winner, "share_percent"]

        print(f"\nNajczęstsza klasa: {CLASS_NAMES[winner]}")
        print(f"Udział okien tej klasy: {share:.1f}%")
    else:
        print("\nRemis między klasami:")
        for winner in winners:
            print(f"- {CLASS_NAMES[winner]}")

    print(
        "\nUdział okien nie jest prawdopodobieństwem "
        "poprawnej diagnozy."
    )

    # Identyfikator pomaga oznaczyć znane pliki CWRU.
    # Nie służy do ustalania rzeczywistej klasy ani próbkowania.
    try:
        recording_id = int(args.file.stem)
    except ValueError:
        recording_id = None

    if recording_id in artifact["train_recording_ids"]:
        print(
            "Ten identyfikator nagrania występuje w treningu. "
            "To demonstracja predykcji, nie niezależny test."
        )

    output = args.output or (
        PROJECT_DIR / "reports/predictions"
        / f"{args.file.stem}_predictions.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    print(f"\nZapisano predykcje każdego okna: {output}")

    plot_path = output.with_suffix(".png")
    plot_predictions(signal, fs, table, plot_path)
    print(f"Zapisano wykres: {plot_path}")


if __name__ == "__main__":
    main()