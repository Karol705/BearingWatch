from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from bearingwatch.config import CLASS_NAMES
from bearingwatch.data import load_signal
from bearingwatch.plots import plot_predictions


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_DIR / "reports/all_sizes_by_load"

LABELS = ["ball", "inner_race", "normal", "outer_race"]

st.set_page_config(
    page_title="Walidacja | BearingWatch",
    page_icon="📊",
    layout="wide",
)

st.title("Wyniki walidacji")

st.write(
    "Cztery osobne modele: każdy trenowany na trzech obciążeniach "
    "i oceniany na czwartym. Wszystkie trzy rozmiary defektu "
    "były reprezentowane w treningu i walidacji."
)

st.info(
    "To zapisane wyniki wcześniejszych eksperymentów. "
    "Ta strona nie wykonuje predykcji aktualnym modelem demonstracyjnym."
)

metrics_path = REPORT_DIR / "fold_metrics.csv"
predictions_path = REPORT_DIR / "predictions.csv"

if not metrics_path.is_file() or not predictions_path.is_file():
    st.error(
        "Brakuje raportów. Uruchom: "
        "python -m scripts.evaluate_all_sizes_by_load"
    )
    st.stop()

metrics = pd.read_csv(metrics_path)
predictions = pd.read_csv(predictions_path)

# Wyliczamy poprawność z etykiety i zapisanej predykcji.
predictions["correct"] = (
    predictions["label"] == predictions["prediction"]
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Średnie macro-F1",
    f"{metrics['macro_f1'].mean():.4f}",
)
col2.metric(
    "Najgorsze macro-F1",
    f"{metrics['macro_f1'].min():.4f}",
)
col3.metric(
    "Ocenione nagrania",
    predictions["recording_id"].nunique(),
)

st.caption(
    "Średnia nadaje równą wagę każdemu obciążeniu. "
    "Okna jednego nagrania są powiązane — nie są niezależnymi pomiarami."
)

st.subheader("Wyniki według odłożonego obciążenia")

metrics_display = metrics[
    [
        "held_out_load_hp",
        "validation_accuracy",
        "macro_f1",
        "validation_windows",
    ]
].rename(columns={
    "held_out_load_hp": "Obciążenie walidacyjne [HP]",
    "validation_accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "validation_windows": "Liczba okien",
})

st.dataframe(metrics_display.round(4), hide_index=True)

st.subheader("Macierz pomyłek")

load_options = ["Wszystkie", 0, 1, 2, 3]
selected_load = st.selectbox(
    "Pokaż wyniki dla obciążenia",
    load_options,
    format_func=lambda value: (
        value if isinstance(value, str) else f"{value} HP"
    ),
)

if selected_load == "Wszystkie":
    selected = predictions.copy()
else:
    selected = predictions[
        predictions["load_hp"] == selected_load
    ].copy()

matrix = confusion_matrix(
    selected["label"],
    selected["prediction"],
    labels=LABELS,
)

matrix_df = pd.DataFrame(
    matrix,
    index=[CLASS_NAMES[label] for label in LABELS],
    columns=[CLASS_NAMES[label] for label in LABELS],
)
matrix_df.index.name = "Rzeczywista klasa"

st.caption("Wiersze: rzeczywiste klasy. Kolumny: przewidywania.")
st.dataframe(matrix_df)

st.subheader("Wyniki poszczególnych nagrań")

per_recording = (
    selected.groupby(
        ["recording_id", "load_hp", "label", "fault_diameter_inch"]
    )["correct"]
    .agg(["mean", "count"])
    .rename(columns={
        "mean": "accuracy",
        "count": "windows",
    })
    .reset_index()
    .sort_values(["accuracy", "recording_id"])
)

st.dataframe(per_recording.round(4), hide_index=True)

st.subheader("Obejrzyj zapisane predykcje")

recording_ids = per_recording["recording_id"].tolist()

recording_id = st.selectbox(
    "Nagranie walidacyjne",
    recording_ids,
    format_func=lambda value: f"{value}.mat",
)

recording_rows = (
    selected[selected["recording_id"] == recording_id]
    .sort_values("window_id")
    .copy()
)

true_label = recording_rows["label"].iloc[0]
held_out_load = int(recording_rows["load_hp"].iloc[0])
diameter = recording_rows["fault_diameter_inch"].iloc[0]

st.write(
    f"**Rzeczywista klasa:** {CLASS_NAMES[true_label]}  \n"
    f"**Obciążenie odłożone w tym eksperymencie:** {held_out_load} HP  \n"
    f"**Rozmiar defektu:** {diameter:.3f} cala"
)

correct_count = int(recording_rows["correct"].sum())
st.write(
    f"**Poprawne okna:** {correct_count}/{len(recording_rows)} "
    f"({100 * recording_rows['correct'].mean():.1f}%)"
)

if st.button("Pokaż wykres walidacyjny", type="primary"):
    path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"

    if not path.is_file():
        st.error(f"Brakuje pliku {path.name} w data/raw.")
    else:
        try:
            with st.spinner("Przygotowuję wykres…"):
                source_fs = (
                    48_000 if recording_id in {97, 98, 99, 100}
                    else 12_000
                )
                fs = 12_000
                window_size = 2048

                signal = load_signal(
                    path,
                    f"X{recording_id:03d}_DE_time",
                    source_fs,
                    fs,
                )

                expected_windows = np.arange(
                    len(signal) // window_size
                )
                actual_windows = recording_rows[
                    "window_id"
                ].to_numpy()

                if not np.array_equal(
                    actual_windows, expected_windows
                ):
                    raise ValueError(
                        "Okna w raporcie nie zgadzają się z nagraniem."
                    )

                recording_rows["start_s"] = (
                    recording_rows["window_id"] * window_size / fs
                )
                recording_rows["end_s"] = (
                    (recording_rows["window_id"] + 1)
                    * window_size / fs
                )

                image_buffer = BytesIO()

                plot_predictions(
                    signal,
                    fs,
                    recording_rows,
                    image_buffer,
                )

                st.session_state["validation_plot"] = {
                    "recording_id": recording_id,
                    "image": image_buffer.getvalue(),
                }

        except (ValueError, OSError, KeyError) as error:
            st.session_state.pop("validation_plot", None)
            st.error(f"Nie udało się przygotować wykresu: {error}")

plot = st.session_state.get("validation_plot")

if plot is not None and plot["recording_id"] == recording_id:
    st.image(plot["image"], width="stretch")
    st.caption(
        "Kolorowy pasek przedstawia zapisane odpowiedzi modelu "
        "z odpowiedniego podziału walidacyjnego."
    )

st.download_button(
    "Pobierz zapisane predykcje tego nagrania",
    data=recording_rows.to_csv(index=False).encode("utf-8"),
    file_name=f"{recording_id}_validation_predictions.csv",
    mime="text/csv",
)

with st.expander("Zakres i ograniczenia oceny"):
    st.write(
        "Wszystkie nagrania pochodzą ze zbioru CWRU. "
        "Ten eksperyment bada przenoszenie między obciążeniami "
        "przy rozmiarach defektów obecnych w treningu. "
        "Nie jest testem na innych maszynach."
    )
    st.write(
        "Ocena ma charakter rozwojowy: dane i wyniki tych obciążeń "
        "były już wykorzystywane podczas pracy nad projektem."
    )
    st.write(
        "W osobnym eksperymencie model uczony na defektach "
        "0,007 i 0,014 cala osiągnął accuracy 0,0847 na odłożonym "
        "rozmiarze 0,021 cala. Ten wynik dokumentuje ograniczenie "
        "przy zmianie rozmiaru uszkodzenia."
    )