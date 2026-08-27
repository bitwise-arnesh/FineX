from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# FineX — IEEE-CIS Dataset Profile
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRANSACTION_FILE = DATA_DIR / "train_transaction.csv"
IDENTITY_FILE = DATA_DIR / "train_identity.csv"


def main():
    print("=" * 70)
    print("FineX — IEEE-CIS FRAUD DATASET PROFILE")
    print("=" * 70)

    # -----------------------------------------------------
    # Load only what we need for the first audit
    # -----------------------------------------------------
    print("\n[1/5] Loading dataset...")

    transaction = pd.read_csv(TRANSACTION_FILE)
    identity = pd.read_csv(IDENTITY_FILE)

    print(f"Transaction shape : {transaction.shape}")
    print(f"Identity shape    : {identity.shape}")

    # -----------------------------------------------------
    # Basic fraud statistics
    # -----------------------------------------------------
    print("\n[2/5] Fraud distribution")

    fraud_counts = transaction["isFraud"].value_counts()
    fraud_rate = transaction["isFraud"].mean() * 100

    print(f"Legitimate transactions : {fraud_counts.get(0, 0):,}")
    print(f"Fraudulent transactions : {fraud_counts.get(1, 0):,}")
    print(f"Fraud rate              : {fraud_rate:.3f}%")

    # -----------------------------------------------------
    # Transaction / identity relationship
    # -----------------------------------------------------
    print("\n[3/5] Transaction ↔ Identity relationship")

    transaction_ids = set(transaction["TransactionID"])
    identity_ids = set(identity["TransactionID"])

    matched = len(transaction_ids & identity_ids)
    coverage = matched / len(transaction_ids) * 100

    print(f"Transactions with identity data : {matched:,}")
    print(f"Identity coverage               : {coverage:.2f}%")

    # -----------------------------------------------------
    # Missing-value analysis
    # -----------------------------------------------------
    print("\n[4/5] Missing-value analysis")

    missing_transaction = (
        transaction.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    missing_identity = (
        identity.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    print("\nTop 20 transaction features by missingness:")
    print(missing_transaction.head(20).round(1).to_string())

    print("\nTop 20 identity features by missingness:")
    print(missing_identity.head(20).round(1).to_string())

    # -----------------------------------------------------
    # Feature types
    # -----------------------------------------------------
    print("\n[5/5] Feature overview")

    transaction_numeric = transaction.select_dtypes(
        include="number"
    ).shape[1]

    transaction_categorical = transaction.select_dtypes(
        exclude="number"
    ).shape[1]

    identity_numeric = identity.select_dtypes(
        include="number"
    ).shape[1]

    identity_categorical = identity.select_dtypes(
        exclude="number"
    ).shape[1]

    print("\nTransaction:")
    print(f"  Numeric     : {transaction_numeric}")
    print(f"  Categorical : {transaction_categorical}")

    print("\nIdentity:")
    print(f"  Numeric     : {identity_numeric}")
    print(f"  Categorical : {identity_categorical}")

    print("\n" + "=" * 70)
    print("DATA PROFILE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()