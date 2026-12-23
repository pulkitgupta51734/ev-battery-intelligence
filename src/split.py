import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DIR, RANDOM_SEED


def split_cells():
    """Return (train_ids, test_ids). Each cell belongs to only one set."""
    cells = pd.read_csv(PROCESSED_DIR / "cells.csv")
    train, test = train_test_split(
        cells["cell_id"], test_size=0.2,
        stratify=cells["batch"], random_state=RANDOM_SEED,
    )
    return set(train), set(test)