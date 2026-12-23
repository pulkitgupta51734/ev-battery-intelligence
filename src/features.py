"""Build model inputs using only current and past cycles."""
import h5py
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, RAW_FILES
from src.data_preprocessing import CONTINUATIONS

BASE_CYCLE = 10
SOH_FEATURES = [
    "cycle", "ir", "t_max", "t_avg", "t_min", "charge_time",
    "ir_change", "t_max_change", "t_avg_change", "charge_time_change",
]
RUL_FEATURES = SOH_FEATURES + [
    "soh_smooth", "soh_change", "soh_slope", "dq_log_var", "dq_min",
]


def curve_features(keep_ids):
    """Measure how each discharge curve differs from the cell's cycle 10."""
    rows, lengths, baselines = [], {}, {}
    for number, filename in enumerate(RAW_FILES, start=1):
        print("Reading curves from", filename)
        with h5py.File(RAW_DIR / filename, "r") as f:
            batch = f["batch"]
            for i in range(batch["summary"].shape[0]):
                raw_id = f"b{number}c{i}"
                cell_id = CONTINUATIONS.get(raw_id, (raw_id, 0))[0]
                if cell_id not in keep_ids:
                    continue
                numbers = f[batch["summary"][i, 0]]["cycle"][0, :]
                refs = f[batch["cycles"][i, 0]]["Qdlin"][:, 0]
                offset = lengths.get(cell_id, 0)
                lengths[cell_id] = offset + len(numbers)
                for cycle, ref in zip(numbers + offset, refs):
                    if cycle < BASE_CYCLE:
                        continue
                    curve = f[ref][()].ravel()
                    if curve.size < 2:
                        continue
                    diff = curve - baselines.setdefault(cell_id, curve)
                    rows.append((cell_id, cycle,
                                 np.log10(np.var(diff) + 1e-12), diff.min()))
    table = pd.DataFrame(rows, columns=["cell_id", "cycle", "dq_log_var", "dq_min"])
    return table.drop_duplicates(["cell_id", "cycle"])


def add_history(cell):
    """Smooth with past values and compare with the starting cycle."""
    cell = cell[cell["cycle"] >= BASE_CYCLE].sort_values("cycle").copy()
    cell["ir"] = cell["ir"].replace(0, np.nan)  # zero means not recorded
    noisy = ["ir", "t_max", "t_avg", "t_min", "charge_time", "dq_log_var", "dq_min"]
    cell[noisy] = cell[noisy].rolling(5, min_periods=1).median()
    for column in ["ir", "t_max", "t_avg", "charge_time"]:
        cell[f"{column}_change"] = cell[column] - cell[column].iloc[0]
    cell["soh_smooth"] = cell["soh"].rolling(5, min_periods=1).median()
    cell["soh_change"] = cell["soh_smooth"] - cell["soh_smooth"].iloc[0]
    cell["soh_slope"] = (cell["soh_smooth"].diff(50) / cell["cycle"].diff(50))
    return cell


def main():
    cycles = pd.read_csv(PROCESSED_DIR / "cycles.csv")
    curves = curve_features(set(cycles["cell_id"]))
    data = cycles.merge(curves, on=["cell_id", "cycle"], how="left")
    data = pd.concat(
        [add_history(cell) for _, cell in data.groupby("cell_id", sort=False)],
        ignore_index=True,
    )
    columns = ["cell_id", "soh", "rul"] + RUL_FEATURES
    data[columns].to_csv(PROCESSED_DIR / "features.csv", index=False)

    print("\nRows:", len(data), "Cells:", data["cell_id"].nunique())
    print("Share of missing values:")
    print(data[RUL_FEATURES].isna().mean().round(3))


if __name__ == "__main__":
    main()