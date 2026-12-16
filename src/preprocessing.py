import pandas as pd


FEATURE_COLUMNS = [
    "QualifyingTime (s)",
    "Sector1Time (s)",
    "Sector2Time (s)",
    "Sector3Time (s)",
]


def calculate_driver_statistics(laps):
    """
    Calculate average sector and lap times for every driver.
    """

    driver_stats = (
        laps.groupby("Driver")
        .agg(
            {
                "Sector1Time (s)": "mean",
                "Sector2Time (s)": "mean",
                "Sector3Time (s)": "mean",
                "LapTime (s)": "mean",
            }
        )
        .reset_index()
    )

    driver_stats.rename(
        columns={
            "Driver": "DriverCode",
            "LapTime (s)": "ActualLapTime (s)",
        },
        inplace=True,
    )

    return driver_stats


def merge_data(qualifying, driver_stats):
    """
    Merge qualifying data with FastF1 driver statistics.
    """

    merged_data = qualifying.merge(
        driver_stats,
        on="DriverCode",
        how="left",
    )

    return merged_data


def prepare_training_data(merged_data):
    """
    Prepare X and y while ensuring that features and targets
    belong to the same driver.
    """

    training_data = merged_data.dropna(
        subset=FEATURE_COLUMNS + ["ActualLapTime (s)"]
    ).copy()

    X = training_data[FEATURE_COLUMNS].copy()

    y = training_data["ActualLapTime (s)"].copy()

    if X.empty:
        raise ValueError(
            "No valid training rows were found after preprocessing."
        )

    return X, y, training_data


def prepare_prediction_data(merged_data, X_train):
    """
    Prepare feature data for predicting all available drivers.

    Missing values are filled using training-data medians rather
    than zero-second sector times.
    """

    X_prediction = merged_data[
        FEATURE_COLUMNS
    ].copy()

    medians = X_train.median(numeric_only=True)

    X_prediction = X_prediction.fillna(medians)

    # Guard against any column whose median was also unavailable.
    if X_prediction.isna().any().any():
        missing = X_prediction.columns[
            X_prediction.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing prediction features remain: {missing}"
        )

    return X_prediction