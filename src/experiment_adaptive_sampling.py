from pathlib import Path
from itertools import product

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
    / "adaptive_ar6_results.csv"
)

TUNING_OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "adaptive_ar6_tuning_results.csv"
)


# ============================================================
# AR CONFIGURATION
# ============================================================

AR_ORDER = 6

PREDICTION_HORIZONS = [5, 10, 15]

TRAIN_FRACTION = 0.30
RANDOM_SEED = 42


# ============================================================
# SAFETY / POLICY CONSTANTS
# ============================================================

# Project-defined conservative threshold.
# Below this, always sample again in 5 minutes.
LOW_GLUCOSE_THRESHOLD = 100.0

# 10-minute mode requires predicted glucose to stay
# above this level.
SHORT_PREDICTION_FLOOR = 110.0

# 15-minute mode is more conservative.
LONG_PREDICTION_FLOOR = 115.0


# ============================================================
# POLICY TUNING
# ============================================================

# Fixed 10-minute sampling retains about 50.2% of readings.
# We want adaptive sampling to operate at roughly the same budget.
TARGET_SAMPLE_FRACTION = 0.5020

# Prefer policies within 0.5 percentage points of that budget.
BUDGET_TOLERANCE = 0.005


# Predicted curvature thresholds to try.
#
# Larger threshold:
#     easier to enter sparse mode
#
# Smaller threshold:
#     requires a straighter predicted trajectory
CURVATURE_10_OPTIONS = [
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
]

CURVATURE_15_OPTIONS = [
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
]


# If the previous AR endpoint prediction missed
# by more than this amount, force the next interval
# back to 5 minutes.
FORECAST_ERROR_OPTIONS = [
    5.0,
    10.0,
    15.0,
]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def split_subjects(df):
    """
    Same deterministic split as the previous experiments.
    """

    subjects = np.array(
        sorted(df["id"].unique())
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    rng.shuffle(subjects)

    train_count = int(
        len(subjects)
        * TRAIN_FRACTION
    )

    train_subjects = set(
        subjects[:train_count]
    )

    test_subjects = set(
        subjects[train_count:]
    )

    return (
        train_subjects,
        test_subjects,
    )


# ============================================================
# AR TRAINING
# ============================================================

def build_training_examples(
    df,
    subject_ids,
    horizon_minutes,
):
    """
    Build complete 5-minute AR(6) training examples.

    Input:
        last six 5-minute glucose readings

    Target:
        glucose at +5, +10, or +15 minutes
    """

    horizon_steps = (
        horizon_minutes // 5
    )

    X = []
    y = []

    subset = df[
        df["id"].isin(
            subject_ids
        )
    ]

    for _, segment_df in subset.groupby(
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

            X.append(
                history
            )

            y.append(
                target
            )

    return (
        np.asarray(
            X,
            dtype=float,
        ),
        np.asarray(
            y,
            dtype=float,
        ),
    )


def fit_ar_model(
    X,
    y,
):
    """
    Ordinary least-squares AR model.
    """

    X_design = np.column_stack([
        np.ones(len(X)),
        X,
    ])

    coefficients, _, _, _ = (
        np.linalg.lstsq(
            X_design,
            y,
            rcond=None,
        )
    )

    return coefficients


def predict_ar(
    history,
    coefficients,
):
    """
    Make one AR(6) prediction.
    """

    x = np.concatenate([
        [1.0],
        history,
    ])

    return float(
        x @ coefficients
    )


# ============================================================
# RECONSTRUCT PAST HISTORY
# ============================================================

def get_recent_reconstructed_history(
    glucose,
    sampled_indices,
    current_idx,
):
    """
    Produce the six equally spaced 5-minute values
    required by AR(6).

    Real sampled values are used where available.

    Missing PAST values are linearly interpolated
    between real measurements that have already occurred.

    No future data is used.
    """

    if current_idx < AR_ORDER - 1:
        return None

    history_indices = np.arange(
        current_idx - AR_ORDER + 1,
        current_idx + 1,
    )

    sampled_indices_array = np.asarray(
        sampled_indices,
        dtype=int,
    )

    sampled_values = glucose[
        sampled_indices_array
    ]

    history = np.interp(
        history_indices,
        sampled_indices_array,
        sampled_values,
    )

    return history


# ============================================================
# AR PREDICTIONS + CURVATURE
# ============================================================

def make_predictions(
    glucose,
    sampled_indices,
    current_idx,
    coefficients_by_horizon,
):
    """
    Reconstruct AR history and predict glucose
    at +5, +10, and +15 minutes.
    """

    history = (
        get_recent_reconstructed_history(
            glucose,
            sampled_indices,
            current_idx,
        )
    )

    if history is None:
        return None

    pred_5 = predict_ar(
        history,
        coefficients_by_horizon[5],
    )

    pred_10 = predict_ar(
        history,
        coefficients_by_horizon[10],
    )

    pred_15 = predict_ar(
        history,
        coefficients_by_horizon[15],
    )

    current = glucose[
        current_idx
    ]

    # ------------------------------------------------
    # 10-minute curvature
    #
    # If we waited 10 minutes, linear interpolation
    # would estimate the 5-minute point as the midpoint
    # between current glucose and the +10 prediction.
    # ------------------------------------------------

    linear_5_for_10 = (
        current
        + pred_10
    ) / 2.0

    curvature_10 = abs(
        pred_5
        - linear_5_for_10
    )

    # ------------------------------------------------
    # 15-minute curvature
    #
    # A straight line from current -> predicted +15
    # implies values at 1/3 and 2/3 of the interval.
    # ------------------------------------------------

    linear_5_for_15 = (
        current
        + (pred_15 - current)
        / 3.0
    )

    linear_10_for_15 = (
        current
        + 2.0
        * (pred_15 - current)
        / 3.0
    )

    curvature_15_5 = abs(
        pred_5
        - linear_5_for_15
    )

    curvature_15_10 = abs(
        pred_10
        - linear_10_for_15
    )

    curvature_15 = max(
        curvature_15_5,
        curvature_15_10,
    )

    return {
        "pred_5":
            pred_5,

        "pred_10":
            pred_10,

        "pred_15":
            pred_15,

        "curvature_10":
            curvature_10,

        "curvature_15":
            curvature_15,
    }


# ============================================================
# ADAPTIVE POLICY
# ============================================================

def choose_interval(
    glucose,
    sampled_indices,
    current_idx,
    coefficients_by_horizon,
    previous_forecast_error,
    parameters,
):
    """
    Decide whether the next real sample should occur
    in 5, 10, or 15 minutes.

    Main ideas:

    1. Lower glucose -> 5 minutes.
    2. If AR was badly wrong last time -> 5 minutes.
    3. Very straight predicted trajectory -> 15 minutes.
    4. Moderately straight trajectory -> 10 minutes.
    5. Otherwise -> 5 minutes.
    """

    current_glucose = glucose[
        current_idx
    ]

    predictions = make_predictions(
        glucose,
        sampled_indices,
        current_idx,
        coefficients_by_horizon,
    )

    if predictions is None:
        return 5, None

    # ------------------------------------------------
    # Safety rule
    # ------------------------------------------------

    if (
        current_glucose
        < LOW_GLUCOSE_THRESHOLD
    ):
        return 5, predictions

    # ------------------------------------------------
    # Prediction-feedback rule
    #
    # If AR was badly surprised by the previous
    # measurement, temporarily return to full-rate
    # sampling.
    # ------------------------------------------------

    if (
        previous_forecast_error
        is not None
        and previous_forecast_error
        > parameters[
            "forecast_error_threshold"
        ]
    ):
        return 5, predictions

    pred_5 = predictions[
        "pred_5"
    ]

    pred_10 = predictions[
        "pred_10"
    ]

    pred_15 = predictions[
        "pred_15"
    ]

    curvature_10 = predictions[
        "curvature_10"
    ]

    curvature_15 = predictions[
        "curvature_15"
    ]

    # ------------------------------------------------
    # 15-minute mode
    #
    # Allow longest gap only if:
    #
    # - all predicted values remain comfortably
    #   above our lower region
    # - predicted 15-minute path is approximately
    #   linear
    # ------------------------------------------------

    if (
        pred_5 >= LONG_PREDICTION_FLOOR
        and pred_10 >= LONG_PREDICTION_FLOOR
        and pred_15 >= LONG_PREDICTION_FLOOR
        and curvature_15
        <= parameters[
            "curvature_15_threshold"
        ]
    ):
        return 15, predictions

    # ------------------------------------------------
    # 10-minute mode
    # ------------------------------------------------

    if (
        pred_5 >= SHORT_PREDICTION_FLOOR
        and pred_10 >= SHORT_PREDICTION_FLOOR
        and curvature_10
        <= parameters[
            "curvature_10_threshold"
        ]
    ):
        return 10, predictions

    # ------------------------------------------------
    # Otherwise stay at full rate
    # ------------------------------------------------

    return 5, predictions


# ============================================================
# SIMULATE ONE SEGMENT
# ============================================================

def simulate_segment(
    glucose,
    coefficients_by_horizon,
    parameters,
    collect_online_errors=True,
):
    """
    Run the adaptive algorithm causally through
    one continuous CGM segment.
    """

    n = len(glucose)

    # Begin with six real 5-minute readings
    # so AR(6) has actual history.
    sampled_indices = list(
        range(
            min(
                AR_ORDER,
                n,
            )
        )
    )

    interval_counts = {
        5: 0,
        10: 0,
        15: 0,
    }

    online_errors_5 = []
    online_errors_10 = []
    online_errors_15 = []

    # Expected glucose at the NEXT real measurement,
    # according to the previous AR forecast.
    expected_next_value = None

    while (
        sampled_indices[-1]
        < n - 1
    ):

        current_idx = (
            sampled_indices[-1]
        )

        # -----------------------------------------
        # How wrong was the previous endpoint
        # prediction?
        # -----------------------------------------

        if expected_next_value is None:

            previous_forecast_error = None

        else:

            previous_forecast_error = abs(
                glucose[current_idx]
                - expected_next_value
            )

        # -----------------------------------------
        # Choose new interval
        # -----------------------------------------

        interval, predictions = (
            choose_interval(
                glucose,
                sampled_indices,
                current_idx,
                coefficients_by_horizon,
                previous_forecast_error,
                parameters,
            )
        )

        interval_counts[
            interval
        ] += 1

        interval_steps = (
            interval // 5
        )

        next_idx = (
            current_idx
            + interval_steps
        )

        # Segment may end before the chosen interval.
        if next_idx >= n:
            next_idx = n - 1

        # -----------------------------------------
        # Online prediction-error measurement
        # -----------------------------------------

        if (
            collect_online_errors
            and predictions is not None
        ):

            idx_5 = (
                current_idx + 1
            )

            if (
                idx_5 < n
                and idx_5 <= next_idx
            ):

                online_errors_5.append(
                    abs(
                        glucose[idx_5]
                        - predictions[
                            "pred_5"
                        ]
                    )
                )

            idx_10 = (
                current_idx + 2
            )

            if (
                interval >= 10
                and idx_10 < n
                and idx_10 <= next_idx
            ):

                online_errors_10.append(
                    abs(
                        glucose[idx_10]
                        - predictions[
                            "pred_10"
                        ]
                    )
                )

            idx_15 = (
                current_idx + 3
            )

            if (
                interval >= 15
                and idx_15 < n
                and idx_15 <= next_idx
            ):

                online_errors_15.append(
                    abs(
                        glucose[idx_15]
                        - predictions[
                            "pred_15"
                        ]
                    )
                )

        # -----------------------------------------
        # Save predicted value for next real sample
        #
        # Only do this if the segment did not end
        # early and we actually waited the complete
        # selected interval.
        # -----------------------------------------

        actual_steps = (
            next_idx
            - current_idx
        )

        if (
            predictions is not None
            and actual_steps
            == interval_steps
        ):

            expected_next_value = (
                predictions[
                    f"pred_{interval}"
                ]
            )

        else:

            expected_next_value = None

        sampled_indices.append(
            next_idx
        )

    sampled_indices = np.asarray(
        sorted(
            set(
                sampled_indices
            )
        ),
        dtype=int,
    )

    # ========================================================
    # OFFLINE RECONSTRUCTION
    # ========================================================

    reconstructed = np.interp(
        np.arange(n),
        sampled_indices,
        glucose[
            sampled_indices
        ],
    )

    errors = np.abs(
        glucose
        - reconstructed
    )

    mae = np.mean(
        errors
    )

    rmse = np.sqrt(
        np.mean(
            (
                glucose
                - reconstructed
            ) ** 2
        )
    )

    max_error = np.max(
        errors
    )

    result = {
        "mae":
            mae,

        "rmse":
            rmse,

        "max_error":
            max_error,

        "samples_retained":
            len(
                sampled_indices
            ),

        "sample_fraction":
            len(
                sampled_indices
            ) / n,

        "interval_5_count":
            interval_counts[5],

        "interval_10_count":
            interval_counts[10],

        "interval_15_count":
            interval_counts[15],
    }

    # ========================================================
    # ONLINE ERROR METRICS
    # ========================================================

    if collect_online_errors:

        def summarize(
            values,
        ):

            if not values:

                return (
                    np.nan,
                    np.nan,
                    np.nan,
                    0,
                )

            values = np.asarray(
                values,
                dtype=float,
            )

            return (
                np.mean(
                    values
                ),
                np.quantile(
                    values,
                    0.95,
                ),
                np.max(
                    values
                ),
                len(
                    values
                ),
            )

        (
            online_5_mae,
            online_5_p95,
            online_5_max,
            online_5_count,
        ) = summarize(
            online_errors_5
        )

        (
            online_10_mae,
            online_10_p95,
            online_10_max,
            online_10_count,
        ) = summarize(
            online_errors_10
        )

        (
            online_15_mae,
            online_15_p95,
            online_15_max,
            online_15_count,
        ) = summarize(
            online_errors_15
        )

        all_online = (
            online_errors_5
            + online_errors_10
            + online_errors_15
        )

        (
            online_mae,
            online_p95,
            online_max,
            online_count,
        ) = summarize(
            all_online
        )

        result.update({
            "online_mae":
                online_mae,

            "online_p95":
                online_p95,

            "online_max_error":
                online_max,

            "online_count":
                online_count,

            "online_5_mae":
                online_5_mae,

            "online_5_p95":
                online_5_p95,

            "online_5_max":
                online_5_max,

            "online_5_count":
                online_5_count,

            "online_10_mae":
                online_10_mae,

            "online_10_p95":
                online_10_p95,

            "online_10_max":
                online_10_max,

            "online_10_count":
                online_10_count,

            "online_15_mae":
                online_15_mae,

            "online_15_p95":
                online_15_p95,

            "online_15_max":
                online_15_max,

            "online_15_count":
                online_15_count,
        })

    return result


# ============================================================
# PREPARE SEGMENTS
# ============================================================

def prepare_segments(
    df,
    subject_ids,
):
    """
    Convert dataframe into reusable per-segment objects.

    This avoids repeatedly regrouping the dataframe
    during policy tuning.
    """

    subset = df[
        df["id"].isin(
            subject_ids
        )
    ]

    segments = []

    for (
        segment_id,
        segment_df,
    ) in subset.groupby(
        "segment_id"
    ):

        segment_df = (
            segment_df
            .sort_values("date")
            .reset_index(drop=True)
        )

        segments.append({
            "subject_id":
                segment_df[
                    "id"
                ].iloc[0],

            "segment_id":
                segment_id,

            "glucose":
                segment_df[
                    "CGM"
                ].to_numpy(
                    dtype=float
                ),
        })

    return segments


# ============================================================
# EVALUATE ONE POLICY
# ============================================================

def evaluate_policy(
    segments,
    coefficients_by_horizon,
    parameters,
):
    """
    Fast policy evaluation used during training-set tuning.
    """

    maes = []
    sample_fractions = []

    total_5 = 0
    total_10 = 0
    total_15 = 0

    for segment in segments:

        metrics = simulate_segment(
            segment["glucose"],
            coefficients_by_horizon,
            parameters,
            collect_online_errors=False,
        )

        maes.append(
            metrics[
                "mae"
            ]
        )

        sample_fractions.append(
            metrics[
                "sample_fraction"
            ]
        )

        total_5 += (
            metrics[
                "interval_5_count"
            ]
        )

        total_10 += (
            metrics[
                "interval_10_count"
            ]
        )

        total_15 += (
            metrics[
                "interval_15_count"
            ]
        )

    return {
        "mean_mae":
            np.mean(
                maes
            ),

        "mean_sample_fraction":
            np.mean(
                sample_fractions
            ),

        "interval_5_count":
            total_5,

        "interval_10_count":
            total_10,

        "interval_15_count":
            total_15,
    }


# ============================================================
# POLICY TUNING
# ============================================================

def tune_policy(
    train_segments,
    coefficients_by_horizon,
):
    """
    Search policy thresholds ONLY on training subjects.

    Goal:
        minimize reconstruction MAE while operating
        at roughly the fixed-10 sampling budget.
    """

    combinations = list(
        product(
            CURVATURE_10_OPTIONS,
            CURVATURE_15_OPTIONS,
            FORECAST_ERROR_OPTIONS,
        )
    )

    print(
        "\n===== POLICY TUNING ====="
    )

    print(
        "Parameter combinations:",
        len(
            combinations
        ),
    )

    rows = []

    for index, (
        curvature_10,
        curvature_15,
        forecast_error,
    ) in enumerate(
        combinations,
        start=1,
    ):

        parameters = {
            "curvature_10_threshold":
                curvature_10,

            "curvature_15_threshold":
                curvature_15,

            "forecast_error_threshold":
                forecast_error,
        }

        metrics = evaluate_policy(
            train_segments,
            coefficients_by_horizon,
            parameters,
        )

        sample_fraction = (
            metrics[
                "mean_sample_fraction"
            ]
        )

        sample_reduction = (
            1.0
            - sample_fraction
        )

        budget_distance = abs(
            sample_fraction
            - TARGET_SAMPLE_FRACTION
        )

        total_intervals = (
            metrics[
                "interval_5_count"
            ]
            + metrics[
                "interval_10_count"
            ]
            + metrics[
                "interval_15_count"
            ]
        )

        rows.append({
            "curvature_10_threshold":
                curvature_10,

            "curvature_15_threshold":
                curvature_15,

            "forecast_error_threshold":
                forecast_error,

            "mean_mae":
                metrics[
                    "mean_mae"
                ],

            "mean_sample_fraction":
                sample_fraction,

            "sample_reduction":
                sample_reduction,

            "budget_distance":
                budget_distance,

            "interval_5_pct":
                (
                    100
                    * metrics[
                        "interval_5_count"
                    ]
                    / total_intervals
                ),

            "interval_10_pct":
                (
                    100
                    * metrics[
                        "interval_10_count"
                    ]
                    / total_intervals
                ),

            "interval_15_pct":
                (
                    100
                    * metrics[
                        "interval_15_count"
                    ]
                    / total_intervals
                ),
        })

        if (
            index % 10 == 0
            or index
            == len(
                combinations
            )
        ):

            print(
                f"Tuned "
                f"{index}/"
                f"{len(combinations)}"
            )

    tuning_df = pd.DataFrame(
        rows
    )

    TUNING_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tuning_df.to_csv(
        TUNING_OUTPUT_PATH,
        index=False,
    )

    # ------------------------------------------------
    # Prefer configurations near the fixed-10 budget.
    # Among those, choose the lowest MAE.
    # ------------------------------------------------

    near_budget = tuning_df[
        tuning_df[
            "budget_distance"
        ]
        <= BUDGET_TOLERANCE
    ]

    if len(
        near_budget
    ) > 0:

        best_row = (
            near_budget
            .sort_values(
                [
                    "mean_mae",
                    "budget_distance",
                ]
            )
            .iloc[0]
        )

        print(
            "\nFound policies within "
            "budget tolerance."
        )

    else:

        # If none are sufficiently close,
        # choose the closest sampling budget,
        # breaking ties with MAE.
        best_row = (
            tuning_df
            .sort_values(
                [
                    "budget_distance",
                    "mean_mae",
                ]
            )
            .iloc[0]
        )

        print(
            "\nNo policy landed inside "
            "budget tolerance."
        )

        print(
            "Using closest available "
            "sample budget."
        )

    best_parameters = {
        "curvature_10_threshold":
            float(
                best_row[
                    "curvature_10_threshold"
                ]
            ),

        "curvature_15_threshold":
            float(
                best_row[
                    "curvature_15_threshold"
                ]
            ),

        "forecast_error_threshold":
            float(
                best_row[
                    "forecast_error_threshold"
                ]
            ),
    }

    print(
        "\n===== BEST TRAINING POLICY ====="
    )

    print(
        "Curvature 10 threshold:",
        best_parameters[
            "curvature_10_threshold"
        ],
    )

    print(
        "Curvature 15 threshold:",
        best_parameters[
            "curvature_15_threshold"
        ],
    )

    print(
        "Forecast error threshold:",
        best_parameters[
            "forecast_error_threshold"
        ],
    )

    print(
        f"Training sample reduction: "
        f"{best_row['sample_reduction'] * 100:.2f}%"
    )

    print(
        f"Training MAE: "
        f"{best_row['mean_mae']:.4f}"
    )

    print(
        "Training interval distribution:"
    )

    print(
        f"  5 min:  "
        f"{best_row['interval_5_pct']:.2f}%"
    )

    print(
        f"  10 min: "
        f"{best_row['interval_10_pct']:.2f}%"
    )

    print(
        f"  15 min: "
        f"{best_row['interval_15_pct']:.2f}%"
    )

    print(
        "\nSaved tuning results to:"
    )

    print(
        TUNING_OUTPUT_PATH
    )

    return best_parameters


# ============================================================
# FINAL TEST-SET EVALUATION
# ============================================================

def evaluate_test_set(
    test_segments,
    coefficients_by_horizon,
    parameters,
):
    """
    Evaluate the frozen policy on held-out subjects.
    """

    results = []

    total_segments = len(
        test_segments
    )

    print(
        "\n===== TESTING FROZEN POLICY ====="
    )

    for index, segment in enumerate(
        test_segments,
        start=1,
    ):

        if index % 100 == 0:

            print(
                f"Processing segment "
                f"{index}/{total_segments}"
            )

        metrics = simulate_segment(
            segment["glucose"],
            coefficients_by_horizon,
            parameters,
            collect_online_errors=True,
        )

        results.append({
            "subject_id":
                segment[
                    "subject_id"
                ],

            "segment_id":
                segment[
                    "segment_id"
                ],

            "segment_length":
                len(
                    segment[
                        "glucose"
                    ]
                ),

            **metrics,
        })

    return pd.DataFrame(
        results
    )


# ============================================================
# MAIN
# ============================================================

def main():

    df = pd.read_parquet(
        DATA_PATH
    )

    print(
        "Loaded dataset"
    )

    print(
        "Rows:",
        len(df),
    )

    print(
        "Subjects:",
        df[
            "id"
        ].nunique(),
    )

    print(
        "Segments:",
        df[
            "segment_id"
        ].nunique(),
    )

    # ========================================================
    # SUBJECT SPLIT
    # ========================================================

    (
        train_subjects,
        test_subjects,
    ) = split_subjects(
        df
    )

    print(
        "\n--- SUBJECT SPLIT ---"
    )

    print(
        "Train subjects:",
        len(
            train_subjects
        ),
    )

    print(
        "Test subjects:",
        len(
            test_subjects
        ),
    )

    # ========================================================
    # TRAIN AR(6)
    # ========================================================

    coefficients_by_horizon = {}

    for horizon in PREDICTION_HORIZONS:

        print(
            f"\nTraining AR(6) "
            f"{horizon}-minute model..."
        )

        (
            X_train,
            y_train,
        ) = build_training_examples(
            df,
            train_subjects,
            horizon,
        )

        coefficients = fit_ar_model(
            X_train,
            y_train,
        )

        coefficients_by_horizon[
            horizon
        ] = coefficients

        print(
            "Examples:",
            f"{len(X_train):,}",
        )

        print(
            "Coefficients:",
            coefficients,
        )

    # ========================================================
    # PREPARE SEGMENTS
    # ========================================================

    print(
        "\nPreparing training segments..."
    )

    train_segments = prepare_segments(
        df,
        train_subjects,
    )

    print(
        "Training segments:",
        len(
            train_segments
        ),
    )

    print(
        "Preparing test segments..."
    )

    test_segments = prepare_segments(
        df,
        test_subjects,
    )

    print(
        "Test segments:",
        len(
            test_segments
        ),
    )

    # ========================================================
    # TUNE POLICY ON TRAINING SUBJECTS
    # ========================================================

    best_parameters = tune_policy(
        train_segments,
        coefficients_by_horizon,
    )

    # ========================================================
    # FREEZE POLICY AND TEST
    # ========================================================

    results_df = evaluate_test_set(
        test_segments,
        coefficients_by_horizon,
        best_parameters,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n===== ADAPTIVE AR(6) TEST RESULTS ====="
    )

    mean_fraction = (
        results_df[
            "sample_fraction"
        ].mean()
    )

    print(
        f"\nMean sample fraction: "
        f"{mean_fraction:.4f}"
    )

    print(
        f"Mean sample reduction: "
        f"{(1 - mean_fraction) * 100:.2f}%"
    )

    # --------------------------------------------------------
    # Offline reconstruction
    # --------------------------------------------------------

    print(
        "\nOFFLINE RECONSTRUCTION MAE"
    )

    print(
        f"Mean: "
        f"{results_df['mae'].mean():.4f}"
    )

    print(
        f"Median: "
        f"{results_df['mae'].median():.4f}"
    )

    print(
        f"Q1: "
        f"{results_df['mae'].quantile(0.25):.4f}"
    )

    print(
        f"Q3: "
        f"{results_df['mae'].quantile(0.75):.4f}"
    )

    print(
        f"P95: "
        f"{results_df['mae'].quantile(0.95):.4f}"
    )

    print(
        "\nOFFLINE MAX ERROR"
    )

    print(
        f"Mean: "
        f"{results_df['max_error'].mean():.4f}"
    )

    print(
        f"Median: "
        f"{results_df['max_error'].median():.4f}"
    )

    print(
        f"P95: "
        f"{results_df['max_error'].quantile(0.95):.4f}"
    )

    print(
        f"Worst: "
        f"{results_df['max_error'].max():.4f}"
    )

    # --------------------------------------------------------
    # Online prediction
    # --------------------------------------------------------

    print(
        "\nONLINE PREDICTION ERROR"
    )

    print(
        f"Overall mean MAE: "
        f"{results_df['online_mae'].mean():.4f}"
    )

    print(
        f"Overall mean segment P95: "
        f"{results_df['online_p95'].mean():.4f}"
    )

    print(
        f"Worst online error: "
        f"{results_df['online_max_error'].max():.4f}"
    )

    print(
        "\nONLINE ERROR BY HORIZON"
    )

    print(
        f"+5 min mean MAE: "
        f"{results_df['online_5_mae'].mean():.4f}"
    )

    print(
        f"+5 min mean P95: "
        f"{results_df['online_5_p95'].mean():.4f}"
    )

    print(
        f"+10 min mean MAE: "
        f"{results_df['online_10_mae'].mean():.4f}"
    )

    print(
        f"+10 min mean P95: "
        f"{results_df['online_10_p95'].mean():.4f}"
    )

    print(
        f"+15 min mean MAE: "
        f"{results_df['online_15_mae'].mean():.4f}"
    )

    print(
        f"+15 min mean P95: "
        f"{results_df['online_15_p95'].mean():.4f}"
    )

    # --------------------------------------------------------
    # Interval distribution
    # --------------------------------------------------------

    total_5 = (
        results_df[
            "interval_5_count"
        ].sum()
    )

    total_10 = (
        results_df[
            "interval_10_count"
        ].sum()
    )

    total_15 = (
        results_df[
            "interval_15_count"
        ].sum()
    )

    total_intervals = (
        total_5
        + total_10
        + total_15
    )

    print(
        "\nINTERVAL DECISIONS"
    )

    print(
        f"5 min:  "
        f"{total_5:,} "
        f"({100 * total_5 / total_intervals:.2f}%)"
    )

    print(
        f"10 min: "
        f"{total_10:,} "
        f"({100 * total_10 / total_intervals:.2f}%)"
    )

    print(
        f"15 min: "
        f"{total_15:,} "
        f"({100 * total_15 / total_intervals:.2f}%)"
    )

    print(
        "\nFrozen policy:"
    )

    print(
        best_parameters
    )

    print(
        "\nSaved detailed test results to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()