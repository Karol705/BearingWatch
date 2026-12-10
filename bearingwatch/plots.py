"""Wizualizacja sygnału i predykcji okien."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from .config import CLASS_NAMES

def plot_predictions(signal, fs, table, output):
    colors = {
        "normal": "seagreen",
        "ball": "darkorange",
        "inner_race": "steelblue",
        "outer_race": "crimson",
    }

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    time = np.arange(len(signal)) / fs

    axes[0].plot(
        time,
        signal,
        linewidth=0.4,
        color="slategray",
    )
    axes[0].set(
        title="Sygnał drgań i przewidywania modelu",
        ylabel="Amplituda [jednostki źródłowe]",
    )
    axes[0].grid(alpha=0.2)

    for row in table.itertuples(index=False):
        axes[1].axvspan(
            row.start_s,
            row.end_s,
            color=colors[row.prediction],
            linewidth=0,
        )

    # Końcowy fragment krótszy niż pełne okno nie ma predykcji.
    analyzed_end = table["end_s"].iloc[-1]
    duration = len(signal) / fs

    if analyzed_end < duration:
        axes[1].axvspan(
            analyzed_end,
            duration,
            facecolor="lightgray",
            hatch="//",
            edgecolor="gray",
        )

    axes[1].set(
        xlabel="Czas [s]",
        ylabel="Predykcja",
        yticks=[],
        xlim=(0, duration),
    )

    legend = [
        Patch(facecolor=color, label=CLASS_NAMES[label])
        for label, color in colors.items()
    ]

    if analyzed_end < duration:
        legend.append(
            Patch(
                facecolor="lightgray",
                hatch="//",
                edgecolor="gray",
                label="Niepełne okno — bez predykcji",
            )
        )

    fig.legend(
        handles=legend,
        loc="outside lower center",
        ncol=2,
    )

    fig.savefig(output, dpi=160)
    plt.close(fig)
