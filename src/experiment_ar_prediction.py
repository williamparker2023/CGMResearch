from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "iobp2_segments.parquet"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ar_prediction_results.csv"
)


# AR(p) models to test
AR_ORDERS = [3, 6, 12]

# Predict these distances into the future
PREDICTION_HORIZONS = [5, 10, 15]

# Use 30% of subjects to fit the AR coefficients.
# Remaining 70% are completely unseen test subjects.
TRAIN_FRACTION = 0.30

RANDOM_SEED = 42


def build_examples(df, subject_ids, p, horizon_minutes):
    """
    Build AR prediction examples.

    Example for p = 3:

        Inputs:
            G(t-10), G(t-5), G(t)

        Target for 15-minute model:
            G(t+15)

    Returns:
        X: lagged glucose values
        y: future glucose values
        metadata: subject/segment/time information
    """

    horizon_steps = horizon_minutes // 5

    X = []
    y = []
    metadata = []

    subset = df[df["id"].isin(subject_ids)]

    for segment_id, segment_df in subset.groupby("segment_id"):

        segment_df = (
            segment_df
            .sort_values("date")
            .reset_index(drop=True)
        )

        glucose = segment_df["CGM"].to_numpy()

        subject_id = segment_df["id"].iloc[0]

        # i is the current reading.
        #
        # We need:
        #   p readings ending at i
        #   plus the future target
        #
        for i in range(p - 1, len(glucose) - horizon_steps):

            history = glucose[
                i - p + 1:
                i + 1
            ]

            target_index = i + horizon_steps
            target = glucose[target_index]

            X.append(history)
            y.append(target)

            metadata.append({
                "subject_id": subject_id,
                "segment_id": segment_id,
                "prediction_time":
                    segment_df["date"].iloc[target_index],
            })

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=float),
        metadata,
    )


def fit_ar_model(X, y):
    """
    Fit:

        y = c
            + a1*x1
            + a2*x2
            + ...
            + ap*xp

    using ordinary least squares.
    """

    # Add intercept column
    X_design = np.column_stack([
        np.ones(len(X)),
        X,
    ])

    coefficients, _, _, _ = np.linalg.lstsq(
        X_design,
        y,
        rcond=None,
    )

    return coefficients


def predict_ar(X, coefficients):
    """
    Predict using previously fitted AR coefficients.
    """

    X_design = np.column_stack([
        np.ones(len(X)),
        X,
    ])

    return X_design @ coefficients


def print_error_summary(errors):
    print(f"Predictions: {len(errors):,}")
    print(f"Mean error: {np.mean(errors):.4f}")
    print(f"Median error: {np.median(errors):.4f}")
    print(f"Q1: {np.quantile(errors, 0.25):.4f}")
    print(f"Q3: {np.quantile(errors, 0.75):.4f}")
    print(f"P95: {np.quantile(errors, 0.95):.4f}")
    print(f"P99: {np.quantile(errors, 0.99):.4f}")
    print(f"Worst: {np.max(errors):.4f}")


def main():
    df = pd.read_parquet(DATA_PATH)

    print("Loaded dataset")
    print("Rows:", len(df))
    print("Subjects:", df["id"].nunique())
    print("Segments:", df["segment_id"].nunique())

    # ---------------------------------------
    # Split by SUBJECT, not individual rows.
    # ---------------------------------------

    subjects = np.array(
        sorted(df["id"].unique())
    )

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(subjects)

    train_count = int(
        len(subjects) * TRAIN_FRACTION
    )

    train_subjects = set(
        subjects[:train_count]
    )

    test_subjects = set(
        subjects[train_count:]
    )

    print("\n--- SUBJECT SPLIT ---")
    print("Train subjects:", len(train_subjects))
    print("Test subjects:", len(test_subjects))

    all_results = []

    # ---------------------------------------
    # Test every AR order and horizon
    # ---------------------------------------

    for p in AR_ORDERS:

        for horizon in PREDICTION_HORIZONS:

            print(
                f"\n===== AR({p}) "
                f"{horizon}-MINUTE PREDICTION ====="
            )

            print("Building training examples...")

            X_train, y_train, _ = build_examples(
                df,
                train_subjects,
                p,
                horizon,
            )

            print(
                f"Training examples: "
                f"{len(X_train):,}"
            )

            coefficients = fit_ar_model(
                X_train,
                y_train,
            )

            print("Coefficients:")
            print(coefficients)

            print("Building test examples...")

            X_test, y_test, metadata = build_examples(
                df,
                test_subjects,
                p,
                horizon,
            )

            predictions = predict_ar(
                X_test,
                coefficients,
            )

            errors = np.abs(
                y_test - predictions
            )

            print_error_summary(errors)

            # Save every prediction
            for meta, actual, predicted, error in zip(
                metadata,
                y_test,
                predictions,
                errors,
            ):

                all_results.append({
                    **meta,
                    "ar_order": p,
                    "prediction_horizon_minutes":
                        horizon,
                    "actual": actual,
                    "prediction": predicted,
                    "error": error,
                })

    # ---------------------------------------
    # Save detailed output
    # ---------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ---------------------------------------
    # Comparison table
    # ---------------------------------------

    print("\n\n===== AR MODEL COMPARISON =====")

    summary = (
        results_df
        .groupby([
            "ar_order",
            "prediction_horizon_minutes",
        ])
        .agg(
            mean_error=("error", "mean"),
            median_error=("error", "median"),

            q1_error=(
                "error",
                lambda x: x.quantile(0.25)
            ),

            q3_error=(
                "error",
                lambda x: x.quantile(0.75)
            ),

            p95_error=(
                "error",
                lambda x: x.quantile(0.95)
            ),

            p99_error=(
                "error",
                lambda x: x.quantile(0.99)
            ),

            worst_error=("error", "max"),
        )
        .reset_index()
    )

    print(
        summary.to_string(index=False)
    )

    print("\nSaved detailed results to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()