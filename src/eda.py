import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PROCESSED_DIR, RAW_DIR, RAW_FILES
from src.split import split_cells


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=150)
    plt.close()
    print("Saved", name)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    train_ids, test_ids = split_cells()
    cycles = pd.read_csv(PROCESSED_DIR / "cycles.csv")
    cells = pd.read_csv(PROCESSED_DIR / "cells.csv")
    cycles = cycles[cycles["cell_id"].isin(train_ids)]
    cells = cells[cells["cell_id"].isin(train_ids)]
    print("Train cells:", len(train_ids), "Test cells:", len(test_ids))
    print("Training rows at or past end of life:", (cycles["rul"] == 0).sum())

    # 1. Capacity fade: one line per cell
    for _, cell in cycles.groupby("cell_id"):
        plt.plot(cell["cycle"], cell["soh"], linewidth=0.6, alpha=0.6)
    plt.axhline(80, color="black", linestyle="--")
    plt.ylim(75, 105)
    plt.xlabel("Cycle")
    plt.ylabel("SOH (%)")
    plt.title("Capacity fade (training cells)")
    save("capacity_fade.png")

    # 2. Cycle life spread
    sns.histplot(data=cells, x="cycle_life", hue="batch",
                 multiple="stack", palette="viridis")
    plt.title("Cycle life by batch")
    save("cycle_life.png")

    # 3. Resistance, temperature and charge time for five cells
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for cell_id in sorted(train_ids)[:5]:
        cell = cycles[(cycles["cell_id"] == cell_id) & (cycles["ir"] > 0)]
        for ax, column in zip(axes, ["ir", "t_max", "charge_time"]):
            ax.plot(cell["cycle"], cell[column], linewidth=0.8, label=cell_id)
            ax.set_ylabel(column)
    axes[0].legend()
    axes[-1].set_xlabel("Cycle")
    save("trends.png")

    # 4. Correlations
    columns = ["cycle", "soh", "rul", "ir", "t_max", "t_avg", "charge_time"]
    sns.heatmap(cycles[columns].corr(method="spearman"),
                annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    save("correlation.png")

    plot_one_cell(sorted(i for i in train_ids if i.startswith("b1"))[-1])


def plot_one_cell(cell_id):
    """Voltage, current, temperature and capacity early and late in life."""
    number = int(cell_id.split("c")[1])
    fig, axes = plt.subplots(4, 1, figsize=(8, 12))
    with h5py.File(RAW_DIR / RAW_FILES[0], "r") as f:
        cycles = f[f["batch"]["cycles"][number, 0]]
        for index, label in [(10, "early"), (cycles["V"].shape[0] - 2, "late")]:
            v, i, t, temp, qd = (
                f[cycles[key][index, 0]][()].ravel()
                for key in ["V", "I", "t", "T", "Qd"]
            )
            axes[0].plot(t, v, label=label)
            axes[1].plot(t, i, label=label)
            axes[2].plot(t, temp, label=label)
            discharge = i < -0.1
            axes[3].plot(qd[discharge], v[discharge], label=label)
    for ax, name in zip(axes[:3], ["Voltage (V)", "Current (C-rate)", "Temperature (°C)"]):
        ax.set_xlabel("Time (min)")
        ax.set_ylabel(name)
        ax.legend()
    axes[3].set_xlabel("Discharge capacity (Ah)")
    axes[3].set_ylabel("Voltage (V)")
    axes[3].legend()
    axes[0].set_title(f"Cell {cell_id}")
    save("one_cell.png")


if __name__ == "__main__":
    main()