from src.data_loader import (
    get_qualifying_data,
    load_race_data,
)

from src.preprocessing import (
    calculate_driver_statistics,
    merge_data,
    prepare_prediction_data,
    prepare_training_data,
)

from src.train import train_models

from src.predict import (
    generate_predictions,
    save_powerbi_data,
)


def main():

    print("=" * 60)
    print("F1 RACE WIN PREDICTOR")
    print("=" * 60)

    # =====================================================
    # 1. LOAD DATA
    # =====================================================

    laps = load_race_data(
        year=2025,
        grand_prix="China",
    )

    qualifying = get_qualifying_data()

    # =====================================================
    # 2. PREPROCESS DATA
    # =====================================================

    driver_stats = calculate_driver_statistics(
        laps
    )

    merged_data = merge_data(
        qualifying,
        driver_stats,
    )

    X, y, training_data = (
        prepare_training_data(
            merged_data
        )
    )

    print(
        f"\nTraining samples: {len(training_data)}"
    )

    # =====================================================
    # 3. TRAIN MODELS
    # =====================================================

    (
        best_model,
        best_model_name,
        model_comparison,
    ) = train_models(
        X,
        y,
    )

    print("\nMODEL COMPARISON")
    print("-" * 40)

    print(
        model_comparison.to_string(
            index=False
        )
    )

    # =====================================================
    # 4. PREPARE PREDICTION DATA
    # =====================================================

    X_prediction = prepare_prediction_data(
        merged_data,
        X,
    )

    # =====================================================
    # 5. GENERATE PREDICTIONS
    # =====================================================

    predictions = generate_predictions(
        best_model,
        merged_data,
        X_prediction,
        best_model_name,
    )

    # =====================================================
    # 6. DISPLAY RESULTS
    # =====================================================

    print("\n")
    print("=" * 60)
    print("PREDICTED 2025 CHINESE GP RESULTS")
    print("=" * 60)

    print(
        predictions[
            [
                "PredictedPosition",
                "Driver",
                "PredictedLapTime (s)",
            ]
        ].to_string(index=False)
    )

    winner = predictions.iloc[0]

    print("\n🏆 PREDICTED WINNER")

    print(
        f"{winner['Driver']} "
        f"({winner['PredictedLapTime (s)']:.3f}s)"
    )

    # =====================================================
    # 7. EXPORT POWER BI DATA
    # =====================================================

    save_powerbi_data(
        predictions,
        model_comparison,
    )

    print("\n")
    print("=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()