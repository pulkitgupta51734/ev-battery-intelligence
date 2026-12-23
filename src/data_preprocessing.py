"""Turn the raw MATLAB files into two small CSV tables."""
import h5py
import numpy as np
import pandas as pd

from src.config import NOMINAL_CAPACITY_AH, PROCESSED_DIR, RAW_DIR, RAW_FILES

COLUMNS = {
    "cycle": "cycle",
    "QDischarge": "q_discharge",
    "QCharge": "q_charge",
    "IR": "ir",
    "Tmax": "t_max",
    "Tavg": "t_avg",
    "Tmin": "t_min",
    "chargetime": "charge_time",
}

# Cell exclusions and merges follow the dataset authors' loading code
EXCLUDE = {
    "b1c8", "b1c10", "b1c12", "b1c13", "b1c22",            # never reached end of life
    "b3c2", "b3c23", "b3c32", "b3c37", "b3c42", "b3c43",   # noisy measurements
}
# These batch 2 runs continue cells started in batch 1: {later run: (original, extra life)}
CONTINUATIONS = {
    "b2c7": ("b1c0", 662), "b2c8": ("b1c1", 981), "b2c9": ("b1c2", 1060),
    "b2c15": ("b1c3", 208), "b2c16": ("b1c4", 482),
}


def read_batch(path, batch_number):
    """Read every cell's per-cycle summary from one file."""
    cells = {}
    with h5py.File(path, "r") as f:
        batch = f["batch"]
        for i in range(batch["summary"].shape[0]):
            summary = f[batch["summary"][i, 0]]
            data = pd.DataFrame(
                {new: summary[old][0, :] for old, new in COLUMNS.items()}
            )
            life = float(f[batch["cycle_life"][i, 0]][()].squeeze())
            policy = f[batch["policy_readable"][i, 0]][()].tobytes()[::2].decode()
            cells[f"b{batch_number}c{i}"] = {
                "data": data, "cycle_life": life,
                "policy": policy, "batch": batch_number,
            }
    return cells


def merge_continuations(cells):
    for later_id, (first_id, extra_life) in CONTINUATIONS.items():
        first, later = cells[first_id], cells.pop(later_id)
        later_data = later["data"].copy()
        later_data["cycle"] += len(first["data"])
        first["data"] = pd.concat([first["data"], later_data], ignore_index=True)
        first["cycle_life"] += extra_life


def build_tables(cells):
    cycle_tables, cell_rows = [], []
    for cell_id, cell in cells.items():
        data = cell["data"]
        # Drop empty first records and impossible sensor readings
        data = data[data["q_discharge"].between(0.5, 1.3)].copy()
        data.insert(0, "cell_id", cell_id)
        data["soh"] = data["q_discharge"] / NOMINAL_CAPACITY_AH * 100
        data["rul"] = (cell["cycle_life"] - data["cycle"]).clip(lower=0)
        cycle_tables.append(data)
        cell_rows.append({
            "cell_id": cell_id, "batch": cell["batch"],
            "policy": cell["policy"], "cycle_life": cell["cycle_life"],
            "rows": len(data),
        })
    return pd.concat(cycle_tables, ignore_index=True), pd.DataFrame(cell_rows)


def main():
    cells = {}
    for number, filename in enumerate(RAW_FILES, start=1):
        print("Reading", filename)
        cells.update(read_batch(RAW_DIR / filename, number))

    merge_continuations(cells)
    for cell_id in EXCLUDE:
        cells.pop(cell_id)

    cycles, summary = build_tables(cells)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cycles.to_csv(PROCESSED_DIR / "cycles.csv", index=False)
    summary.to_csv(PROCESSED_DIR / "cells.csv", index=False)

    print("\nCells:", len(summary), "(expected 124)")
    print("Rows:", len(cycles))
    print("Cells missing cycle life:", summary["cycle_life"].isna().sum())
    print(summary["cycle_life"].describe().round(0))


if __name__ == "__main__":
    main()