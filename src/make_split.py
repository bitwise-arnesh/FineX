from pathlib import Path
import pandas as pd


# =========================================================
# FineX — Time-Aware Train / Validation Split
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features_base.csv"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)


def main():

    print("=" * 70)
    print("FineX — TIME-AWARE DATA SPLIT")
    print("=" * 70)

    # -----------------------------------------------------
    # Load only columns required for splitting
    # -----------------------------------------------------
    print("\n[1/4] Reading split information...")

    df = pd.read_csv(
        FEATURE_FILE,
        usecols=[
            "TransactionID",
            "TransactionDT",
            "isFraud"
        ]
    )

    print(f"Rows available: {len(df):,}")

    # -----------------------------------------------------
    # Sort chronologically
    # -----------------------------------------------------
    print("\n[2/4] Sorting transactions by time...")

    df = df.sort_values(
        "TransactionDT"
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # 80% earliest → train
    # 20% latest   → validation
    # -----------------------------------------------------
    split_index = int(len(df) * 0.80)

    train = df.iloc[:split_index].copy()
    validation = df.iloc[split_index:].copy()

    split_time = df.iloc[split_index]["TransactionDT"]

    print("\n[3/4] Split created")

    print(
        f"Training rows   : {len(train):,}"
    )

    print(
        f"Validation rows : {len(validation):,}"
    )

    print(
        f"Split TransactionDT : {split_time}"
    )

    # -----------------------------------------------------
    # Fraud distribution
    # -----------------------------------------------------
    print("\nTraining fraud rate:")
    print(
        f"{train['isFraud'].mean() * 100:.3f}%"
    )

    print("\nValidation fraud rate:")
    print(
        f"{validation['isFraud'].mean() * 100:.3f}%"
    )

    # -----------------------------------------------------
    # Save IDs
    # -----------------------------------------------------
    print("\n[4/4] Saving split files...")

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_ids = train[
        ["TransactionID"]
    ]

    validation_ids = validation[
        ["TransactionID"]
    ]

    train_ids.to_csv(
        PROCESSED_DIR / "train_ids.csv",
        index=False
    )

    validation_ids.to_csv(
        PROCESSED_DIR / "validation_ids.csv",
        index=False
    )

    print(
        "\nCreated:"
    )

    print(
        "  ✓ data/processed/train_ids.csv"
    )

    print(
        "  ✓ data/processed/validation_ids.csv"
    )

    print("\n" + "=" * 70)
    print("TIME-AWARE SPLIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()