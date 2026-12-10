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
st.write("Bearing fault classification from vibration signals.")

model_path = PROJECT_DIR / "models/random_forest_demo_v1.joblib"

if not model_path.is_file():
    st.error("Model random_forest_demo_v1.joblib is missing.")
    st.stop()

artifact = joblib.load(model_path)
model = artifact["model"]

if (
    artifact["sample_rate_hz"] != 12_000
    or artifact["window_size"] != 2048
    or artifact["window_step"] != 2048
):
    st.error("This app requires 2,048-sample windows at 12 kHz.")
    st.stop()

# Pokazujemy dostępne nagrania z zestawu treningowego.
recording_ids = [
    recording_id
    for recording_id in artifact["train_recording_ids"]
    if (PROJECT_DIR / "data/raw" / f"{recording_id}.mat").is_file()
]

if not recording_ids:
    st.error("No demo recordings found in data/raw.")
    st.stop()

with st.sidebar:
    st.header("Recording")

    recording_id = st.selectbox(
        "Select a recording",
        recording_ids,
        format_func=lambda value: f"{value}.mat",
    )

    # Jawna mapa próbkowania dla znanych nagrań CWRU.
    source_fs = 48_000 if recording_id in {97, 98, 99, 100} else 12_000
    signal_key = f"X{recording_id:03d}_DE_time"

    st.write(f"Channel: `{signal_key}`")
    st.write(f"Source sample rate: {source_fs:,} Hz")

    analyze = st.button("Analyze recording", type="primary")

st.info(
    "These recordings were used for training. This page demonstrates the application; it is not an independent performance evaluation."
)

if analyze:
    # Usuwamy poprzedni wynik przed rozpoczęciem nowej analizy.
    st.session_state.pop("analysis", None)

    try:
        with st.spinner("Analyzing signal…"):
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
                raise ValueError("Computed features contain NaN or infinity.")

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
        st.error(f"Could not analyze recording: {error}")

result = st.session_state.get("analysis")

# Nie pokazujemy starego wyniku po zmianie wybranego pliku.
if result is not None and result["recording_id"] == recording_id:
    table = result["table"]

    counts = table["prediction"].value_counts().reindex(model.classes_, fill_value=0)

    winners = counts[counts == counts.max()].index.tolist()

    if len(winners) == 1:
        st.subheader(CLASS_NAMES[winners[0]])
    else:
        st.subheader("Tie between classes")
        st.write(", ".join(CLASS_NAMES[label] for label in winners))

    col1, col2, col3 = st.columns(3)
    col1.metric("Recording duration", f"{result['duration_s']:.2f} s")
    col2.metric("Complete windows", len(table))
    col3.metric(
        "Largest class share",
        f"{100 * counts.max() / len(table):.1f}%",
    )

    st.caption(
        "Window share measures agreement between predictions. It is not a probability of a correct diagnosis."
    )

    st.image(result["image"], width=1500)

    summary = pd.DataFrame(
        {
            "Class": [CLASS_NAMES[label] for label in counts.index],
            "Windows": counts.to_numpy(),
            "Share [%]": (100 * counts / len(table)).to_numpy(),
        }
    )

    st.dataframe(
        summary.round(2),
        hide_index=True,
    )

    with st.expander("Window-level predictions"):
        st.dataframe(
            table[["window_id", "start_s", "end_s", "prediction"]],
            hide_index=True,
        )

    st.download_button(
        "Download predictions as CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"{recording_id}_predictions.csv",
        mime="text/csv",
    )
else:
    st.write("Select a recording and click “Analyze recording”.")

with st.expander("How was the model evaluated?"):
    st.write(
        "In four folds, separate models were trained on three motor loads and evaluated on the remaining load. Fault sizes were represented in both training and validation in every fold."
    )
    st.write(
        "Mean macro-F1: 0.9426. Worst macro-F1: 0.8832. These are previous validation results, not scores from this demonstration."
    )
    st.write(
        "Experiments on unseen fault sizes showed substantially weaker performance. Generalization to other machines has not been evaluated."
    )
