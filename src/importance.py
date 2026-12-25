
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RANDOM_SEED
from src.split import split_cells


def main():
    data = pd.read_csv(PROCESSED_DIR / "features.csv")
    _, test_ids = split_cells()
    test = data[data["cell_id"].isin(test_ids) & (data["cycle"] % 5 == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    for ax, target, unit in zip(axes, ["soh", "rul"], ["points", "cycles"]):
        rows = test if target == "soh" else test[test["rul"] > 0]
        bundle = joblib.load(MODELS_DIR / f"{target}_model.joblib")
        result = permutation_importance(
            bundle["model"], rows[bundle["features"]], rows[target],
            scoring="neg_mean_absolute_error",
            n_repeats=5, random_state=RANDOM_SEED,
        )
        scores = pd.Series(result.importances_mean,
                           index=bundle["features"]).sort_values()
        scores.plot.barh(ax=ax)
        ax.set_title(f"{target.upper()}: {bundle['name']}")
        ax.set_xlabel(f"Increase in error when shuffled ({unit})")
        print(f"\nTop inputs for {target.upper()}:")
        print(scores.tail(5).iloc[::-1].round(2).to_string())

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    print("\nSaved feature_importance.png")


if __name__ == "__main__":
    main()