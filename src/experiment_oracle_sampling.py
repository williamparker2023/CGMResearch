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
    / "oracle_sampling_results.csv"
)


TRAIN_FRACTION = 0.30
RANDOM_SEED = 42


def split_subjects(df):
    """
    Same train/test split as all AR experiments.

    The oracle itself does not need training, but we
    only evaluate it on the same 164 held-out subjects.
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


def fixed_10_sample_count(n):
    """
    Return exactly how many samples the fixed
    10-minute baseline would retain for a segment
    of length n.

    This includes the final endpoint, matching our
    fixed-sampling experiment.
    """

    sampled_indices = list(
        range(0, n, 2)
    )

    if sampled_indices[-1] != n - 1:
        sampled_indices.append(
            n - 1
        )

    return len(sampled_indices)


def transition_error(
    glucose,
    start_idx,
    end_idx,
):
    """
    Offline linear interpolation error produced by
    jumping directly from start_idx to end_idx.

    Allowed gaps:
        1 step = 5 minutes
        2 steps = 10 minutes
        3 steps = 15 minutes

    The endpoints themselves have zero error.
    """

    gap = end_idx - start_idx

    start_value = glucose[start_idx]
    end_value = glucose[end_idx]

    if gap == 1:
        # No skipped measurements
        return 0.0

    if gap == 2:
        # One missing point halfway between endpoints
        predicted = (
            start_value
            + end_value
        ) / 2.0

        actual = glucose[
            start_idx + 1
        ]

        return abs(
            actual - predicted
        )

    if gap == 3:
        # Two missing points:
        # 1/3 and 2/3 of the way between endpoints

        predicted_1 = (
            start_value
            + (end_value - start_value)
            / 3.0
        )

        predicted_2 = (
            start_value
            + 2.0
            * (end_value - start_value)
            / 3.0
        )

        actual_1 = glucose[
            start_idx + 1
        ]

        actual_2 = glucose[
            start_idx + 2
        ]

        return (
            abs(actual_1 - predicted_1)
            + abs(actual_2 - predicted_2)
        )

    raise ValueError(
        f"Unsupported gap: {gap}"
    )


def find_oracle_schedule(glucose):
    """
    Find the globally optimal 5/10/15-minute sampling
    schedule using EXACTLY the same number of samples
    as fixed 10-minute sampling.

    The oracle is allowed to see the entire future
    glucose trace.

    Objective:
        minimize total absolute reconstruction error.

    Dynamic-programming state:

        dp[s][i]

    = minimum reconstruction error required to reach
      index i using exactly s retained samples.

    Each transition may move forward 1, 2, or 3
    original CGM points:
        5, 10, or 15 minutes.
    """

    n = len(glucose)

    target_samples = fixed_10_sample_count(
        n
    )

    # ---------------------------------
    # Precompute interpolation error for
    # every possible 5/10/15-minute jump.
    # ---------------------------------

    edge_cost = np.full(
        (4, n),
        np.inf,
        dtype=float,
    )

    for gap in (1, 2, 3):

        for end_idx in range(
            gap,
            n,
        ):

            start_idx = (
                end_idx - gap
            )

            edge_cost[
                gap,
                end_idx
            ] = transition_error(
                glucose,
                start_idx,
                end_idx,
            )

    # ---------------------------------
    # Dynamic programming
    # ---------------------------------

    dp = np.full(
        (
            target_samples + 1,
            n,
        ),
        np.inf,
        dtype=float,
    )

    # Stores which gap was used to reach
    # each state.
    backpointer = np.zeros(
        (
            target_samples + 1,
            n,
        ),
        dtype=np.int8,
    )

    # First sample is always index 0.
    dp[1, 0] = 0.0

    for sample_count in range(
        2,
        target_samples + 1,
    ):

        best_cost = np.full(
            n,
            np.inf,
            dtype=float,
        )

        best_gap = np.zeros(
            n,
            dtype=np.int8,
        )

        for gap in (1, 2, 3):

            candidate = np.full(
                n,
                np.inf,
                dtype=float,
            )

            candidate[gap:] = (
                dp[
                    sample_count - 1,
                    :-gap
                ]
                + edge_cost[
                    gap,
                    gap:
                ]
            )

            improved = (
                candidate
                < best_cost
            )

            best_cost[
                improved
            ] = candidate[
                improved
            ]

            best_gap[
                improved
            ] = gap

        dp[
            sample_count
        ] = best_cost

        backpointer[
            sample_count
        ] = best_gap

    # ---------------------------------
    # Recover globally optimal path
    # ---------------------------------

    if not np.isfinite(
        dp[
            target_samples,
            n - 1
        ]
    ):
        raise RuntimeError(
            "No feasible oracle schedule found."
        )

    sampled_indices = []

    current_idx = n - 1
    sample_count = target_samples

    while sample_count > 1:

        sampled_indices.append(
            current_idx
        )

        gap = int(
            backpointer[
                sample_count,
                current_idx
            ]
        )

        if gap == 0:
            raise RuntimeError(
                "Broken oracle backpointer."
            )

        current_idx -= gap
        sample_count -= 1

    sampled_indices.append(0)

    sampled_indices.reverse()

    return np.asarray(
        sampled_indices,
        dtype=int,
    )


def evaluate_schedule(
    glucose,
    sampled_indices,
):
    """
    Evaluate the oracle schedule using the same
    offline reconstruction metrics as fixed sampling.
    """

    n = len(glucose)

    reconstructed = np.interp(
        np.arange(n),
        sampled_indices,
        glucose[sampled_indices],
    )

    errors = np.abs(
        glucose - reconstructed
    )

    differences = (
        np.diff(
            sampled_indices
        )
    )

    interval_5_count = int(
        np.sum(
            differences == 1
        )
    )

    interval_10_count = int(
        np.sum(
            differences == 2
        )
    )

    interval_15_count = int(
        np.sum(
            differences == 3
        )
    )

    return {
        "mae":
            np.mean(errors),

        "rmse":
            np.sqrt(
                np.mean(
                    (
                        glucose
                        - reconstructed
                    ) ** 2
                )
            ),

        "max_error":
            np.max(errors),

        "samples_retained":
            len(sampled_indices),

        "sample_fraction":
            len(sampled_indices) / n,

        "interval_5_count":
            interval_5_count,

        "interval_10_count":
            interval_10_count,

        "interval_15_count":
            interval_15_count,
    }


def main():

    df = pd.read_parquet(
        DATA_PATH
    )

    print("Loaded dataset")
    print(
        "Rows:",
        len(df),
    )
    print(
        "Subjects:",
        df["id"].nunique(),
    )
    print(
        "Segments:",
        df["segment_id"].nunique(),
    )

    _, test_subjects = split_subjects(
        df
    )

    test_df = df[
        df["id"].isin(
            test_subjects
        )
    ]

    total_segments = (
        test_df[
            "segment_id"
        ].nunique()
    )

    print(
        "\n--- ORACLE TEST SET ---"
    )

    print(
        "Subjects:",
        test_df["id"].nunique(),
    )

    print(
        "Segments:",
        total_segments,
    )

    results = []

    for count, (
        segment_id,
        segment_df,
    ) in enumerate(
        test_df.groupby(
            "segment_id"
        ),
        start=1,
    ):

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

        glucose = (
            segment_df["CGM"]
            .to_numpy(dtype=float)
        )

        sampled_indices = (
            find_oracle_schedule(
                glucose
            )
        )

        metrics = evaluate_schedule(
            glucose,
            sampled_indices,
        )

        results.append({
            "subject_id":
                segment_df["id"].iloc[0],

            "segment_id":
                segment_id,

            "segment_length":
                len(segment_df),

            **metrics,
        })

    results_df = pd.DataFrame(
        results
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # ---------------------------------
    # Summary
    # ---------------------------------

    mean_fraction = (
        results_df[
            "sample_fraction"
        ].mean()
    )

    print(
        "\n===== ORACLE RESULTS ====="
    )

    print(
        f"\nMean sample fraction: "
        f"{mean_fraction:.4f}"
    )

    print(
        f"Mean sample reduction: "
        f"{(1 - mean_fraction) * 100:.2f}%"
    )

    print(
        "\nMAE"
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
        "\nRMSE"
    )

    print(
        f"Mean: "
        f"{results_df['rmse'].mean():.4f}"
    )

    print(
        f"Median: "
        f"{results_df['rmse'].median():.4f}"
    )

    print(
        "\nMAX ERROR"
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

    # ---------------------------------
    # Interval distribution
    # ---------------------------------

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
        "\nORACLE INTERVAL DECISIONS"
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
        "\nSaved detailed results to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()