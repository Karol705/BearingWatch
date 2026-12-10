from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from bearingwatch.config import CLASS_NAMES
from bearingwatch.data import load_signal
from bearingwatch.inference import extract_features
from bearingwatch.plots import plot_predictions


PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="BearingWatch",
    page_icon="⚙️",
    layout="wide",
)

st.title("BearingWatch")
st.write("Rozpoznawanie stanu łożyska na podstawie sygnału drgań.")

model_path = PROJECT_DIR / "models/random_forest_demo_v1.joblib"

if not model_path.is_file():
    st.error("Brakuje modelu random_forest_demo_v1.joblib.")
    st.stop()

artifact = joblib.load(model_path)
model = artifact["model"]

if (
    artifact["sample_rate_hz"] != 12_000
    or artifact["window_size"] != 2048
    or artifact["window_step"] != 2048
):
    st.error("Ta wersja aplikacji wymaga okien 2048 próbek i 12 kHz.")
    st.stop()

# Pokazujemy dostępne nagrania z zestawu treningowego.
recording_ids = [
    recording_id
    for recording_id in artifact["train_recording_ids"]
    if (PROJECT_DIR / "data/raw" / f"{recording_id}.mat").is_file()
]

if not recording_ids:
    st.error("Nie znaleziono nagrań demonstracyjnych w data/raw.")
    st.stop()

with st.sidebar:
    st.header("Nagranie")

    recording_id = st.selectbox(
        "Wybierz plik",
        recording_ids,
        format_func=lambda value: f"{value}.mat",
    )

    # Jawna mapa próbkowania dla znanych nagrań CWRU.
    source_fs = 48_000 if recording_id in {97, 98, 99, 100} else 12_000
    signal_key = f"X{recording_id:03d}_DE_time"

    st.write(f"Kanał: `{signal_key}`")
    st.write(f"Próbkowanie źródłowe: {source_fs:,} Hz")

    analyze = st.button("Analizuj nagranie", type="primary")

st.info(
    "Przykłady pochodzą ze zbioru treningowego. "
    "Ten widok demonstruje działanie aplikacji, "
    "a nie niezależny test skuteczności."
)

if analyze:
    # Usuwamy poprzedni wynik przed rozpoczęciem nowej analizy.
    st.session_state.pop("analysis", None)

    try:
        with st.spinner("Analizuję sygnał…"):
            path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"

            signal = load_signal(
                path,
                signal_key,
                source_fs,
                artifact["sample_rate_hz"],
            )

            table = extract_features(
                signal,
                artifact["sample_rate_hz"],
                artifact["window_size"],
            )

            X = table[artifact["features"]]

            if not np.isfinite(X.to_numpy(dtype=float)).all():
                raise ValueError("Obliczone cechy zawierają NaN lub inf.")

            table["prediction"] = model.predict(X)

            # Wykres trafia do pamięci, bez zapisywania pliku na dysku.
            image_buffer = BytesIO()
            plot_predictions(
                signal,
                artifact["sample_rate_hz"],
                table,
                image_buffer,
            )

            st.session_state["analysis"] = {
                "recording_id": recording_id,
                "table": table,
                "image": image_buffer.getvalue(),
                "duration_s": len(signal) / artifact["sample_rate_hz"],
            }

    except (ValueError, OSError, KeyError) as error:
        st.error(f"Nie udało się przeanalizować nagrania: {error}")

result = st.session_state.get("analysis")

# Nie pokazujemy starego wyniku po zmianie wybranego pliku.
if result is not None and result["recording_id"] == recording_id:
    table = result["table"]

    counts = (
        table["prediction"]
        .value_counts()
        .reindex(model.classes_, fill_value=0)
    )

    winners = counts[counts == counts.max()].index.tolist()

    if len(winners) == 1:
        st.subheader(CLASS_NAMES[winners[0]])
    else:
        st.subheader("Remis między klasami")
        st.write(", ".join(CLASS_NAMES[label] for label in winners))

    col1, col2, col3 = st.columns(3)
    col1.metric("Czas nagrania", f"{result['duration_s']:.2f} s")
    col2.metric("Pełne okna", len(table))
    col3.metric(
        "Największy udział jednej klasy",
        f"{100 * counts.max() / len(table):.1f}%",
    )

    st.caption(
        "Udział okien opisuje zgodność przewidywań. "
        "Nie jest prawdopodobieństwem poprawnej diagnozy."
    )

    st.image(result["image"], width="stretch")

    summary = pd.DataFrame({
        "Klasa": [CLASS_NAMES[label] for label in counts.index],
        "Liczba okien": counts.to_numpy(),
        "Udział [%]": (100 * counts / len(table)).to_numpy(),
    })

    st.dataframe(
        summary.round(2),
        hide_index=True,
    )

    with st.expander("Predykcje poszczególnych okien"):
        st.dataframe(
            table[["window_id", "start_s", "end_s", "prediction"]],
            hide_index=True,
        )

    st.download_button(
        "Pobierz predykcje CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"{recording_id}_predictions.csv",
        mime="text/csv",
    )
else:
    st.write("Wybierz nagranie i kliknij „Analizuj nagranie”.")

with st.expander("Jak ocenialiśmy model?"):
    st.write(
        "W czterech podziałach trenowaliśmy osobne modele na trzech "
        "obciążeniach i ocenialiśmy je na czwartym. "
        "W każdym podziale rozmiary defektów były reprezentowane "
        "zarówno w treningu, jak i walidacji."
    )
    st.write(
        "Średnie macro-F1: 0,9426. Najgorsze macro-F1: 0,8832. "
        "Są to wyniki wcześniejszej walidacji, nie bieżącej demonstracji."
    )
    st.write(
        "Eksperymenty z niewidzianymi rozmiarami defektu wykazały "
        "znacznie słabsze wyniki. Nie ocenialiśmy przenoszenia "
        "modelu na inne maszyny."
    )