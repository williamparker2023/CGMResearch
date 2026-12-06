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
    / "fixed_sampling_testset_results.csv"
)


# Match the exact split used by the AR experiments
TRAIN_FRACTION = 0.30
RANDOM_SEED = 42

# Fixed sampling schedules to compare
INTERVALS = [5, 10, 15, 20]


def split_subjects(df):
    """
    Use the exact same deterministic subject split
    as the AR(6) experiments.
    """

    subjects = np.array(
        sorted(df["id"].unique())
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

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


def simulate_fixed_sampling(
    segment_df,
    interval_minutes,
):
    """
    Simulate fixed-rate sampling on one continuous segment.

    Example:
        10-minute sampling keeps every second
        point from the original 5-minute trace.

    Missing points are reconstructed using linear
    interpolation between retained real samples.
    """

    segment_df = (
        segment_df
        .sort_values("date")
        .reset_index(drop=True)
    )

    glucose = (
        segment_df["CGM"]
        .to_numpy(dtype=float)
    )

    n = len(glucose)

    step = interval_minutes // 5

    # Real samples that would be retained
    sampled_indices = list(
        range(0, n, step)
    )

    # Include the final point so we never
    # extrapolate beyond the final real sample.
    if sampled_indices[-1] != n - 1:
        sampled_indices.append(
            n - 1
        )

    sampled_indices = np.asarray(
        sampled_indices,
        dtype=int,
    )

    # Offline reconstruction
    reconstructed = np.interp(
        np.arange(n),
        sampled_indices,
        glucose[sampled_indices],
    )

    errors = np.abs(
        glucose - reconstructed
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

    # ---------------------------------
    # Same train/test split as AR(6)
    # ---------------------------------

    train_subjects, test_subjects = (
        split_subjects(df)
    )

    test_df = df[
        df["id"].isin(
            test_subjects
        )
    ]

    print(
        "\n--- SUBJECT SPLIT ---"
    )

    print(
        "Train subjects:",
        len(train_subjects),
    )

    print(
        "Test subjects:",
        len(test_subjects),
    )

    print(
        "Test segments:",
        test_df["segment_id"].nunique(),
    )

    print(
        "Test rows:",
        len(test_df),
    )

    # ---------------------------------
    # Run fixed sampling experiments
    # ---------------------------------

    results = []

    total_segments = (
        test_df["segment_id"]
        .nunique()
    )

    for interval in INTERVALS:

        print(
            f"\nTesting fixed "
            f"{interval}-minute sampling..."
        )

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

            metrics = (
                simulate_fixed_sampling(
                    segment_df,
                    interval,
                )
            )

            results.append({
                "subject_id":
                    segment_df["id"].iloc[0],

                "segment_id":
                    segment_id,

                "segment_length":
                    len(segment_df),

                "interval_minutes":
                    interval,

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
    # Print summary
    # ---------------------------------

    print(
        "\n===== FIXED SAMPLING TEST-SET RESULTS ====="
    )

    for interval in INTERVALS:

        cur = results_df[
            results_df[
                "interval_minutes"
            ] == interval
        ]

        mean_fraction = (
            cur[
                "sample_fraction"
            ].mean()
        )

        print(
            f"\n--- FIXED {interval} MIN ---"
        )

        print(
            f"Mean sample fraction: "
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
            f"{cur['mae'].mean():.4f}"
        )

        print(
            f"Median: "
            f"{cur['mae'].median():.4f}"
        )

        print(
            f"Q1: "
            f"{cur['mae'].quantile(0.25):.4f}"
        )

        print(
            f"Q3: "
            f"{cur['mae'].quantile(0.75):.4f}"
        )

        print(
            f"P95: "
            f"{cur['mae'].quantile(0.95):.4f}"
        )

        print(
            "\nRMSE"
        )

        print(
            f"Mean: "
            f"{cur['rmse'].mean():.4f}"
        )

        print(
            f"Median: "
            f"{cur['rmse'].median():.4f}"
        )

        print(
            "\nMAX ERROR"
        )

        print(
            f"Mean: "
            f"{cur['max_error'].mean():.4f}"
        )

        print(
            f"Median: "
            f"{cur['max_error'].median():.4f}"
        )

        print(
            f"Q1: "
            f"{cur['max_error'].quantile(0.25):.4f}"
        )

        print(
            f"Q3: "
            f"{cur['max_error'].quantile(0.75):.4f}"
        )

        print(
            f"P95: "
            f"{cur['max_error'].quantile(0.95):.4f}"
        )

        print(
            f"Worst: "
            f"{cur['max_error'].max():.4f}"
        )

    print(
        "\nSaved detailed results to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()