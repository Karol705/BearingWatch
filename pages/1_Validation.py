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
    page_title="Validation | BearingWatch",
    page_icon="📊",
    layout="wide",
)

st.title("Validation results")

st.write(
    "Four separate models, each trained on three motor loads and evaluated on the remaining load. All three fault sizes were represented in training and validation."
)

st.info(
    "These are saved results from previous experiments. This page does not run predictions with the current demo model."
)

metrics_path = REPORT_DIR / "fold_metrics.csv"
predictions_path = REPORT_DIR / "predictions.csv"

if not metrics_path.is_file() or not predictions_path.is_file():
    st.error("Reports are missing. Run: python -m scripts.evaluate_all_sizes_by_load")
    st.stop()

metrics = pd.read_csv(metrics_path)
predictions = pd.read_csv(predictions_path)

# Wyliczamy poprawność z etykiety i zapisanej predykcji.
predictions["correct"] = predictions["label"] == predictions["prediction"]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Mean macro-F1",
    f"{metrics['macro_f1'].mean():.4f}",
)
col2.metric(
    "Worst macro-F1",
    f"{metrics['macro_f1'].min():.4f}",
)
col3.metric(
    "Evaluated recordings",
    predictions["recording_id"].nunique(),
)

st.caption(
    "The mean gives each motor load equal weight. Windows from one recording are correlated, not independent measurements."
)

st.subheader("Results by held-out load")

metrics_display = metrics[
    [
        "held_out_load_hp",
        "validation_accuracy",
        "macro_f1",
        "validation_windows",
    ]
].rename(
    columns={
        "held_out_load_hp": "Held-out load [HP]",
        "validation_accuracy": "Accuracy",
        "macro_f1": "Macro-F1",
        "validation_windows": "Windows",
    }
)

st.dataframe(metrics_display.round(4), hide_index=True)

st.subheader("Confusion matrix")

load_options = ["All", 0, 1, 2, 3]
selected_load = st.selectbox(
    "Select motor load",
    load_options,
    format_func=lambda value: (value if isinstance(value, str) else f"{value} HP"),
)

if selected_load == "All":
    selected = predictions.copy()
else:
    selected = predictions[predictions["load_hp"] == selected_load].copy()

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
matrix_df.index.name = "Actual class"

st.caption("Rows: actual classes. Columns: predicted classes.")
st.dataframe(matrix_df)

st.subheader("Results by recording")

per_recording = (
    selected.groupby(["recording_id", "load_hp", "label", "fault_diameter_inch"])[
        "correct"
    ]
    .agg(["mean", "count"])
    .rename(
        columns={
            "mean": "accuracy",
            "count": "windows",
        }
    )
    .reset_index()
    .sort_values(["accuracy", "recording_id"])
)

st.dataframe(per_recording.round(4), hide_index=True)

st.subheader("Explore saved predictions")

recording_ids = per_recording["recording_id"].tolist()

recording_id = st.selectbox(
    "Validation recording",
    recording_ids,
    format_func=lambda value: f"{value}.mat",
)

recording_rows = (
    selected[selected["recording_id"] == recording_id].sort_values("window_id").copy()
)

true_label = recording_rows["label"].iloc[0]
held_out_load = int(recording_rows["load_hp"].iloc[0])
diameter = recording_rows["fault_diameter_inch"].iloc[0]

st.write(
    f"**Actual class:** {CLASS_NAMES[true_label]}  \n**Held-out motor load:** {held_out_load} HP  \n**Fault diameter:** {diameter:.3f} inches"
)

correct_count = int(recording_rows["correct"].sum())
st.write(
    f"**Correct windows:** {correct_count}/{len(recording_rows)} ({100 * recording_rows['correct'].mean():.1f}%)"
)

if st.button("Show validation plot", type="primary"):
    path = PROJECT_DIR / "data/raw" / f"{recording_id}.mat"

    if not path.is_file():
        st.error(f"Missing file {path.name} in data/raw.")
    else:
        try:
            with st.spinner("Preparing plot…"):
                source_fs = 48_000 if recording_id in {97, 98, 99, 100} else 12_000
                fs = 12_000
                window_size = 2048

                signal = load_signal(
                    path,
                    f"X{recording_id:03d}_DE_time",
                    source_fs,
                    fs,
                )

                expected_windows = np.arange(len(signal) // window_size)
                actual_windows = recording_rows["window_id"].to_numpy()

                if not np.array_equal(actual_windows, expected_windows):
                    raise ValueError("Report windows do not match the recording.")

                recording_rows["start_s"] = (
                    recording_rows["window_id"] * window_size / fs
                )
                recording_rows["end_s"] = (
                    (recording_rows["window_id"] + 1) * window_size / fs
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
            st.error(f"Could not prepare plot: {error}")

plot = st.session_state.get("validation_plot")

if plot is not None and plot["recording_id"] == recording_id:
    st.image(plot["image"], width="stretch")
    st.caption(
        "The colored strip shows saved predictions from the corresponding validation fold."
    )

st.download_button(
    "Download saved predictions for this recording",
    data=recording_rows.to_csv(index=False).encode("utf-8"),
    file_name=f"{recording_id}_validation_predictions.csv",
    mime="text/csv",
)

with st.expander("Evaluation scope and limitations"):
    st.write(
        "All recordings come from CWRU. This experiment evaluates generalization across motor loads for fault sizes represented in training. It is not a test on other machines."
    )
    st.write(
        "This is a development evaluation: these data and load results were inspected during the project."
    )
    st.write(
        "In a separate experiment, a model trained on 0.007- and 0.014-inch faults achieved accuracy 0.0847 on the held-out 0.021-inch size. This documents a limitation in generalizing to a new fault size."
    )
