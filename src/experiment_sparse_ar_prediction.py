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
    / "sparse_ar_prediction_results.csv"
)


AR_ORDER = 6

PREDICTION_HORIZONS = [5, 10, 15]

# Simulated real measurement schedules
SAMPLING_INTERVALS = [5, 10, 15]

TRAIN_FRACTION = 0.30
RANDOM_SEED = 42


def split_subjects(df):
    """
    Use the exact same deterministic subject split
    as experiment_ar_prediction.py.
    """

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

    return train_subjects, test_subjects


def build_training_examples(
    df,
    subject_ids,
    horizon_minutes,
):
    """
    Train AR(6) using complete 5-minute CGM histories.

    Input:
        previous six 5-minute values

    Target:
        glucose at +5, +10, or +15 minutes
    """

    horizon_steps = horizon_minutes // 5

    X = []
    y = []

    subset = df[
        df["id"].isin(subject_ids)
    ]

    for _, segment_df in subset.groupby(
        "segment_id"
    ):

        segment_df = (
            segment_df
            .sort_values("date")
            .reset_index(drop=True)
        )

        glucose = segment_df["CGM"].to_numpy()

        for i in range(
            AR_ORDER - 1,
            len(glucose) - horizon_steps,
        ):

            history = glucose[
                i - AR_ORDER + 1:
                i + 1
            ]

            target = glucose[
                i + horizon_steps
            ]

            X.append(history)
            y.append(target)

    return (
        np.asarray(X, dtype=float),
        np.asarray(y, dtype=float),
    )


def fit_ar_model(X, y):
    """
    Ordinary least-squares AR model.
    """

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


def predict_ar(history, coefficients):
    """
    Predict one future glucose value from
    six equally spaced historical values.
    """

    x = np.concatenate([
        [1.0],
        history,
    ])

    return x @ coefficients


def reconstruct_history(
    glucose,
    current_idx,
    interval_steps,
):
    """
    Reconstruct the entire past 5-minute grid up
    through current_idx using ONLY actual measurements
    that would already have occurred.

    Example for a 15-minute schedule:

        actual:
            0, 15, 30, ...

        reconstructed:
            0, 5, 10, 15, 20, 25, 30, ...

    Missing historical points are filled by linear
    interpolation between actual measurements.

    current_idx itself is always an actual measurement.
    """

    actual_indices = list(
        range(
            0,
            current_idx + 1,
            interval_steps,
        )
    )

    # current_idx should already be actual for the
    # schedules we're evaluating, but keep this safe.
    if actual_indices[-1] != current_idx:
        actual_indices.append(current_idx)

    actual_indices = np.asarray(
        actual_indices,
        dtype=int,
    )

    actual_values = glucose[
        actual_indices
    ]

    full_indices = np.arange(
        current_idx + 1
    )

    # np.interp linearly fills values BETWEEN known
    # measurements. Since current_idx is known, this
    # does not use any future information.
    reconstructed = np.interp(
        full_indices,
        actual_indices,
        actual_values,
    )

    return reconstructed


def evaluate_sparse_schedule(
    df,
    test_subjects,
    sampling_interval,
    coefficients_by_horizon,
):
    """
    Simulate one fixed sparse measurement schedule.

    At each REAL sample:
      1. reconstruct missing past 5-minute readings
      2. take last six reconstructed values
      3. run AR(6)
      4. compare future prediction to real ground truth
    """

    interval_steps = (
        sampling_interval // 5
    )

    subset = df[
        df["id"].isin(test_subjects)
    ]

    rows = []

    for segment_id, segment_df in subset.groupby(
        "segment_id"
    ):

        segment_df = (
            segment_df
            .sort_values("date")
            .reset_index(drop=True)
        )

        glucose = (
            segment_df["CGM"]
            .to_numpy(dtype=float)
        )

        subject_id = (
            segment_df["id"].iloc[0]
        )

        # Only evaluate at REAL measurement times
        current_indices = range(
            0,
            len(glucose),
            interval_steps,
        )

        for current_idx in current_indices:

            # Need six 5-minute history points
            if current_idx < AR_ORDER - 1:
                continue

            reconstructed = reconstruct_history(
                glucose,
                current_idx,
                interval_steps,
            )

            history = reconstructed[
                current_idx - AR_ORDER + 1:
                current_idx + 1
            ]

            if len(history) != AR_ORDER:
                continue

            for horizon in PREDICTION_HORIZONS:

                horizon_steps = horizon // 5
                target_idx = (
                    current_idx
                    + horizon_steps
                )

                # Future ground truth must exist
                if target_idx >= len(glucose):
                    continue

                coefficients = (
                    coefficients_by_horizon[
                        horizon
                    ]
                )

                prediction = predict_ar(
                    history,
                    coefficients,
                )

                actual = glucose[target_idx]

                error = abs(
                    actual - prediction
                )

                # Count how many AR inputs correspond
                # to actual vs reconstructed points.
                history_indices = np.arange(
                    current_idx - AR_ORDER + 1,
                    current_idx + 1,
                )

                actual_mask = (
                    history_indices
                    % interval_steps
                    == 0
                )

                real_history_points = int(
                    actual_mask.sum()
                )

                reconstructed_history_points = (
                    AR_ORDER
                    - real_history_points
                )

                rows.append({
                    "subject_id":
                        subject_id,

                    "segment_id":
                        segment_id,

                    "sampling_interval_minutes":
                        sampling_interval,

                    "prediction_horizon_minutes":
                        horizon,

                    "current_index":
                        current_idx,

                    "actual":
                        actual,

                    "prediction":
                        prediction,

                    "error":
                        error,

                    "real_history_points":
                        real_history_points,

                    "reconstructed_history_points":
                        reconstructed_history_points,
                })

    return rows


def print_summary(results_df):
    """
    Print comparison by sampling interval and
    prediction horizon.
    """

    summary = (
        results_df
        .groupby([
            "sampling_interval_minutes",
            "prediction_horizon_minutes",
        ])
        .agg(
            predictions=("error", "count"),

            mean_error=(
                "error",
                "mean",
            ),

            median_error=(
                "error",
                "median",
            ),

            q1_error=(
                "error",
                lambda x:
                    x.quantile(0.25),
            ),

            q3_error=(
                "error",
                lambda x:
                    x.quantile(0.75),
            ),

            p95_error=(
                "error",
                lambda x:
                    x.quantile(0.95),
            ),

            p99_error=(
                "error",
                lambda x:
                    x.quantile(0.99),
            ),

            worst_error=(
                "error",
                "max",
            ),

            mean_real_history_points=(
                "real_history_points",
                "mean",
            ),
        )
        .reset_index()
    )

    print(
        "\n===== SPARSE AR(6) "
        "PREDICTION COMPARISON =====\n"
    )

    print(
        summary.to_string(
            index=False
        )
    )


def main():
    df = pd.read_parquet(
        DATA_PATH
    )

    print("Loaded dataset")
    print("Rows:", len(df))
    print(
        "Subjects:",
        df["id"].nunique(),
    )
    print(
        "Segments:",
        df["segment_id"].nunique(),
    )

    train_subjects, test_subjects = (
        split_subjects(df)
    )

    print("\n--- SUBJECT SPLIT ---")
    print(
        "Train subjects:",
        len(train_subjects),
    )
    print(
        "Test subjects:",
        len(test_subjects),
    )

    # -----------------------------------
    # Train one direct AR(6) model for
    # each prediction horizon.
    # -----------------------------------

    coefficients_by_horizon = {}

    for horizon in PREDICTION_HORIZONS:

        print(
            f"\nTraining AR(6) "
            f"{horizon}-minute model..."
        )

        X_train, y_train = (
            build_training_examples(
                df,
                train_subjects,
                horizon,
            )
        )

        print(
            "Training examples:",
            f"{len(X_train):,}",
        )

        coefficients = fit_ar_model(
            X_train,
            y_train,
        )

        coefficients_by_horizon[
            horizon
        ] = coefficients

        print(
            "Coefficients:",
            coefficients,
        )

    # -----------------------------------
    # Evaluate sparse schedules
    # -----------------------------------

    all_rows = []

    for interval in SAMPLING_INTERVALS:

        print(
            f"\nEvaluating "
            f"{interval}-minute "
            f"sampling..."
        )

        rows = evaluate_sparse_schedule(
            df,
            test_subjects,
            interval,
            coefficients_by_horizon,
        )

        print(
            "Predictions:",
            f"{len(rows):,}",
        )

        all_rows.extend(rows)

    results_df = pd.DataFrame(
        all_rows
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print_summary(
        results_df
    )

    print(
        "\nSaved detailed results to:"
    )
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()