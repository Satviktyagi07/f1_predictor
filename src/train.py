from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_models(X, y):
    """
    Train SVR and XGBoost using the same train/test split.

    Returns:
        best_model
        best_model_name
        comparison DataFrame
    """

    if len(X) < 5:
        raise ValueError(
            "Not enough samples to train and evaluate the models."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=38,
    )

    # =====================================================
    # SVR
    # =====================================================

    print("\nTraining SVR...")

    svr_model = SVR(
        C=1,
        epsilon=0.1,
        gamma="scale",
    )

    svr_model.fit(
        X_train,
        y_train,
    )

    svr_predictions = svr_model.predict(X_test)

    svr_mae = mean_absolute_error(
        y_test,
        svr_predictions,
    )

    print(f"SVR MAE: {svr_mae:.3f} seconds")

    # =====================================================
    # XGBOOST
    # =====================================================

    print("\nTraining XGBoost...")

    xgb_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.01,
        max_depth=5,
        subsample=0.8,
        random_state=38,
        objective="reg:squarederror",
    )

    xgb_model.fit(
        X_train,
        y_train,
    )

    xgb_predictions = xgb_model.predict(X_test)

    xgb_mae = mean_absolute_error(
        y_test,
        xgb_predictions,
    )

    print(
        f"XGBoost MAE: {xgb_mae:.3f} seconds"
    )

    # =====================================================
    # MODEL COMPARISON
    # =====================================================

    model_comparison = pd.DataFrame(
        {
            "Model": [
                "SVR",
                "XGBoost",
            ],
            "MAE": [
                svr_mae,
                xgb_mae,
            ],
        }
    )

    model_comparison["Rank"] = (
        model_comparison["MAE"]
        .rank(method="dense")
        .astype(int)
    )

    # =====================================================
    # SELECT BEST MODEL
    # =====================================================

    if svr_mae <= xgb_mae:
        best_model = svr_model
        best_model_name = "SVR"
    else:
        best_model = xgb_model
        best_model_name = "XGBoost"

    print(
        f"\nBest model: {best_model_name}"
    )

    # =====================================================
    # SAVE MODELS
    # =====================================================

    save_model(
        svr_model,
        MODEL_DIR / "svr_model.pkl",
    )

    save_model(
        xgb_model,
        MODEL_DIR / "xgboost_model.pkl",
    )

    save_model(
        best_model,
        MODEL_DIR / "best_model.pkl",
    )

    return (
        best_model,
        best_model_name,
        model_comparison,
    )


def save_model(model, path):
    """
    Save a trained ML model.
    """

    with open(path, "wb") as file:
        pickle.dump(model, file)

    print(f"Saved: {path}")