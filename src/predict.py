from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = (
    BASE_DIR / "data" / "processed"
)

PROCESSED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def generate_predictions(
    model,
    merged_data,
    X_prediction,
    model_name,
):
    """
    Predict driver lap times and create predicted rankings.
    """

    results = merged_data.copy()

    results["PredictedLapTime (s)"] = (
        model.predict(X_prediction)
    )

    results = results.sort_values(
        by="PredictedLapTime (s)",
        ascending=True,
    ).reset_index(drop=True)

    results["PredictedPosition"] = np.arange(
        1,
        len(results) + 1,
    )

    results["ModelUsed"] = model_name

    results["Season"] = 2025

    results["GrandPrix"] = (
        "Chinese Grand Prix"
    )

    return results


def save_powerbi_data(
    predictions,
    model_comparison,
):
    """
    Export datasets used by Power BI.
    """

    prediction_columns = [
        "Season",
        "GrandPrix",
        "Driver",
        "DriverCode",
        "QualifyingTime (s)",
        "Sector1Time (s)",
        "Sector2Time (s)",
        "Sector3Time (s)",
        "ActualLapTime (s)",
        "PredictedLapTime (s)",
        "PredictedPosition",
        "ModelUsed",
    ]

    prediction_output = predictions[
        prediction_columns
    ].copy()

    prediction_path = (
        PROCESSED_DATA_DIR
        / "f1_predictions.csv"
    )

    comparison_path = (
        PROCESSED_DATA_DIR
        / "model_comparison.csv"
    )

    prediction_output.to_csv(
        prediction_path,
        index=False,
    )

    model_comparison.to_csv(
        comparison_path,
        index=False,
    )

    print(
        f"\nPrediction dataset saved:\n{prediction_path}"
    )

    print(
        f"\nModel comparison saved:\n{comparison_path}"
    )