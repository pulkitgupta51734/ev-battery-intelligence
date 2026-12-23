"""Train and compare models for SOH and RUL."""
import joblib
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_SEED, ROOT
from src.features import RUL_FEATURES, SOH_FEATURES
from src.split import split_cells

MODELS = {
    "Baseline": (DummyRegressor(), {}),
    "Linear Regression": (LinearRegression(), {}),
    "Random Forest": (
        RandomForestRegressor(n_estimators=200, max_features=0.5,
                              n_jobs=-1, random_state=RANDOM_SEED),
        {"model__min_samples_leaf": [5, 25]},
    ),
    "XGBoost": (
        XGBRegressor(n_estimators=300, learning_rate=0.05, subsample=0.8,
                     n_jobs=-1, random_state=RANDOM_SEED),
        {"model__max_depth": [3, 5]},
    ),
}


def main():
    data = pd.read_csv(PROCESSED_DIR / "features.csv")
    train_ids, test_ids = split_cells()
    MODELS_DIR.mkdir(exist_ok=True)
    reports = ROOT / "reports"
    metrics, predictions = [], []

    for target, features in [("soh", SOH_FEATURES), ("rul", RUL_FEATURES)]:
        rows = data if target == "soh" else data[data["rul"] > 0]
        # Neighbouring cycles are nearly identical, so train on every 5th
        train = rows[rows["cell_id"].isin(train_ids) & (rows["cycle"] % 5 == 0)]
        test = rows[rows["cell_id"].isin(test_ids)]
        output = test[["cell_id", "cycle"]].copy()
        output["task"], output["actual"] = target, test[target]
        best_score, best_model, best_name = float("inf"), None, None

        for name, (model, grid) in MODELS.items():
            print(f"Training {name} for {target.upper()}...")
            pipeline = Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", model),
            ])
            search = GridSearchCV(pipeline, grid, cv=GroupKFold(5),
                                  scoring="neg_root_mean_squared_error")
            search.fit(train[features], train[target], groups=train["cell_id"])
            predicted = search.predict(test[features])
            cv_rmse = -search.best_score_
            output[name] = predicted
            metrics.append({
                "task": target.upper(), "model": name, "cv_rmse": cv_rmse,
                "test_mae": mean_absolute_error(test[target], predicted),
                "test_rmse": root_mean_squared_error(test[target], predicted),
                "test_r2": r2_score(test[target], predicted),
            })
            # Choose the winner by cross-validation, never by test score
            if cv_rmse < best_score:
                best_score, best_name = cv_rmse, name
                best_model = search.best_estimator_

        joblib.dump({"model": best_model, "name": best_name, "features": features},
                    MODELS_DIR / f"{target}_model.joblib")
        predictions.append(output)

    table = pd.DataFrame(metrics)
    table.to_csv(reports / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(reports / "predictions.csv", index=False)
    print("\n" + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()