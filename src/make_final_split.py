import pandas as pd
from pathlib import Path


# ============================================================
# FineX - Final Train / Validation / Test Split
# ============================================================

DATA_PATH = Path("data/processed/features_base.csv")

TRAIN_IDS_PATH = Path("data/processed/train_ids_final.csv")
VAL_IDS_PATH = Path("data/processed/validation_ids_final.csv")
TEST_IDS_PATH = Path("data/processed/test_ids.csv")

ID_COLUMN = "TransactionID"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def main():

    print("=" * 70)
    print("FineX - FINAL DATASET SPLIT")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------------

    print("\n[1/5] Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        usecols=[ID_COLUMN]
    )

    print(f"Total rows: {len(df):,}")

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in dataset."
        )

    # Remove accidental duplicates
    df = df.drop_duplicates(
        subset=[ID_COLUMN]
    ).reset_index(drop=True)

    print(
        f"Unique TransactionIDs: {len(df):,}"
    )

    # --------------------------------------------------------
    # 2. Sort by TransactionID
    # --------------------------------------------------------

    print("\n[2/5] Sorting transactions...")

    df = df.sort_values(
        ID_COLUMN
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 3. Calculate split boundaries
    # --------------------------------------------------------

    total = len(df)

    train_end = int(
        total * TRAIN_RATIO
    )

    val_end = train_end + int(
        total * VAL_RATIO
    )

    train_df = df.iloc[
        :train_end
    ].copy()

    val_df = df.iloc[
        train_end:val_end
    ].copy()

    test_df = df.iloc[
        val_end:
    ].copy()

    # --------------------------------------------------------
    # 4. Save ID files
    # --------------------------------------------------------

    print("\n[3/5] Saving final split files...")

    TRAIN_IDS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df.to_csv(
        TRAIN_IDS_PATH,
        index=False
    )

    val_df.to_csv(
        VAL_IDS_PATH,
        index=False
    )

    test_df.to_csv(
        TEST_IDS_PATH,
        index=False
    )

    # --------------------------------------------------------
    # 5. Verify split
    # --------------------------------------------------------

    print("\n[4/5] Verifying split...")

    train_ids = set(
        train_df[ID_COLUMN]
    )

    val_ids = set(
        val_df[ID_COLUMN]
    )

    test_ids = set(
        test_df[ID_COLUMN]
    )

    train_val_overlap = (
        train_ids & val_ids
    )

    train_test_overlap = (
        train_ids & test_ids
    )

    val_test_overlap = (
        val_ids & test_ids
    )

    print(
        f"Train rows:      {len(train_ids):,}"
    )

    print(
        f"Validation rows: {len(val_ids):,}"
    )

    print(
        f"Test rows:       {len(test_ids):,}"
    )

    print(
        f"\nTrain/Validation overlap: "
        f"{len(train_val_overlap)}"
    )

    print(
        f"Train/Test overlap: "
        f"{len(train_test_overlap)}"
    )

    print(
        f"Validation/Test overlap: "
        f"{len(val_test_overlap)}"
    )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):
        raise ValueError(
            "ERROR: Dataset split contains overlapping IDs."
        )

    if (
        len(train_ids)
        + len(val_ids)
        + len(test_ids)
        != total
    ):
        raise ValueError(
            "ERROR: Split sizes do not add up to total dataset."
        )

    print("\n[5/5] FINAL SPLIT VERIFIED")

    print("\n" + "=" * 70)
    print("FINAL DATASET SPLIT COMPLETE")
    print("=" * 70)

    print(
        f"\nTrain:      {len(train_ids):,} "
        f"({len(train_ids) / total:.1%})"
    )

    print(
        f"Validation: {len(val_ids):,} "
        f"({len(val_ids) / total:.1%})"
    )

    print(
        f"Test:       {len(test_ids):,} "
        f"({len(test_ids) / total:.1%})"
    )

    print("\nFiles created:")

    print(
        f" - {TRAIN_IDS_PATH}"
    )

    print(
        f" - {VAL_IDS_PATH}"
    )

    print(
        f" - {TEST_IDS_PATH}"
    )

    print("\nIMPORTANT:")
    print(
        "The test set must remain untouched until final evaluation."
    )


if __name__ == "__main__":
    main()