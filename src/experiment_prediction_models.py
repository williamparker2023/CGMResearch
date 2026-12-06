from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "iobp2_segments.parquet"
OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "prediction_model_results.csv"
)

# Last 30 minutes of history:
# 6 readings, spaced 5 minutes apart
HISTORY_POINTS = 6
HISTORY_TIMES = np.array(
    [-25, -20, -15, -10, -5, 0],
    dtype=float
)

# Predict 5, 10, and 15 minutes into the future
PREDICTION_HORIZONS = [5, 10, 15]


def predict(values, degree, future_minutes):
    """
    Fit a polynomial of the requested degree to the previous
    30 minutes and predict future glucose.
    """
    coefficients = np.polyfit(
        HISTORY_TIMES,
        values,
        deg=degree
    )

    return np.polyval(
        coefficients,
        future_minutes
    )


def main():
    df = pd.read_parquet(DATA_PATH)

    print("Loaded dataset")
    print("Rows:", len(df))
    print("Segments:", df["segment_id"].nunique())

    results = []

    grouped = df.groupby("segment_id")
    total_segments = df["segment_id"].nunique()

    for count, (segment_id, segment_df) in enumerate(grouped, start=1):

        if count % 100 == 0:
            print(
                f"Processing segment "
                f"{count}/{total_segments}"
            )

        segment_df = (
            segment_df
            .sort_values("date")
            .reset_index(drop=True)
        )

        subject_id = segment_df["id"].iloc[0]
        glucose = segment_df["CGM"].to_numpy()

        # i is the index of the most recent known reading
        for i in range(HISTORY_POINTS - 1, len(glucose)):

            history = glucose[
                i - HISTORY_POINTS + 1 : i + 1
            ]

            for horizon in PREDICTION_HORIZONS:

                # 5 min = 1 index forward
                # 10 min = 2
                # 15 min = 3
                steps_ahead = horizon // 5
                target_index = i + steps_ahead

                # Skip if the future ground truth does not exist
                if target_index >= len(glucose):
                    continue

                actual = glucose[target_index]

                linear_prediction = predict(
                    history,
                    degree=1,
                    future_minutes=horizon
                )

                quadratic_prediction = predict(
                    history,
                    degree=2,
                    future_minutes=horizon
                )

                linear_error = abs(
                    actual - linear_prediction
                )

                quadratic_error = abs(
                    actual - quadratic_prediction
                )

                results.append({
                    "subject_id": subject_id,
                    "segment_id": segment_id,
                    "prediction_horizon_minutes": horizon,
                    "prediction_time": segment_df["date"].iloc[target_index],

                    "actual": actual,

                    "linear_prediction": linear_prediction,
                    "linear_error": linear_error,

                    "quadratic_prediction": quadratic_prediction,
                    "quadratic_error": quadratic_error,
                })

    results_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n--- PREDICTION RESULTS ---")

    for horizon in PREDICTION_HORIZONS:

        print(
            f"\n===== {horizon}-MINUTE PREDICTION ====="
        )

        horizon_df = results_df[
            results_df["prediction_horizon_minutes"] == horizon
        ]

        for model in ["linear", "quadratic"]:

            errors = horizon_df[f"{model}_error"]

            print(f"\n{model.upper()}")

            print(f"Predictions: {len(errors)}")
            print(f"Mean error: {errors.mean():.4f}")
            print(f"Median error: {errors.median():.4f}")
            print(f"Q1: {errors.quantile(0.25):.4f}")
            print(f"Q3: {errors.quantile(0.75):.4f}")
            print(f"95th percentile: {errors.quantile(0.95):.4f}")
            print(f"99th percentile: {errors.quantile(0.99):.4f}")
            print(f"Worst error: {errors.max():.4f}")

        linear_wins = (
            horizon_df["linear_error"]
            < horizon_df["quadratic_error"]
        ).mean()

        quadratic_wins = (
            horizon_df["quadratic_error"]
            < horizon_df["linear_error"]
        ).mean()

        ties = (
            horizon_df["linear_error"]
            == horizon_df["quadratic_error"]
        ).mean()

        print("\nHEAD TO HEAD")

        print(
            f"Linear lower error: "
            f"{linear_wins * 100:.2f}%"
        )

        print(
            f"Quadratic lower error: "
            f"{quadratic_wins * 100:.2f}%"
        )

        print(
            f"Ties: "
            f"{ties * 100:.2f}%"
        )

    print("\nSaved detailed results to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()