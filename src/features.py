from pathlib import Path
import numpy as np
import pandas as pd


# =========================================================
# FineX — Feature Engineering Pipeline
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRANSACTION_FILE = RAW_DIR / "train_transaction.csv"
IDENTITY_FILE = RAW_DIR / "train_identity.csv"

OUTPUT_FILE = PROCESSED_DIR / "features_base.csv"


def add_transaction_features(df):
    """Create leakage-safe row-level transaction features."""

    df = df.copy()

    # -----------------------------------------------------
    # Transaction amount
    # -----------------------------------------------------
    if "TransactionAmt" in df.columns:
        df["Amount_log"] = np.log1p(df["TransactionAmt"])
        df["Amount_is_round"] = (
            (df["TransactionAmt"] % 1) == 0
        ).astype("int8")

    # -----------------------------------------------------
    # Transaction time
    #
    # TransactionDT is an elapsed-time value in the
    # original IEEE-CIS dataset.
    # -----------------------------------------------------
    if "TransactionDT" in df.columns:
        seconds = df["TransactionDT"]

        df["Transaction_hour"] = (
            (seconds // 3600) % 24
        ).astype("int8")

        df["Transaction_day"] = (
            seconds // (24 * 3600)
        ).astype("int32")

        df["Transaction_week"] = (
            seconds // (7 * 24 * 3600)
        ).astype("int32")

        df["Is_night"] = (
            (df["Transaction_hour"] < 6)
            | (df["Transaction_hour"] >= 23)
        ).astype("int8")

        df["Is_weekend_like"] = (
            (df["Transaction_day"] % 7) >= 5
        ).astype("int8")

    # -----------------------------------------------------
    # Card structure
    # -----------------------------------------------------
    card_columns = [
        c for c in
        ["card1", "card2", "card3", "card4",
         "card5", "card6"]
        if c in df.columns
    ]

    if card_columns:
        df["Card_fields_available"] = (
            df[card_columns].notna().sum(axis=1)
        ).astype("int8")

    # -----------------------------------------------------
    # Address consistency
    # -----------------------------------------------------
    address_columns = [
        c for c in
        ["addr1", "addr2"]
        if c in df.columns
    ]

    if address_columns:
        df["Address_fields_available"] = (
            df[address_columns].notna().sum(axis=1)
        ).astype("int8")

    # -----------------------------------------------------
    # Email information
    # -----------------------------------------------------
    email_columns = [
        c for c in
        ["P_emaildomain", "R_emaildomain"]
        if c in df.columns
    ]

    if email_columns:
        df["Email_fields_available"] = (
            df[email_columns].notna().sum(axis=1)
        ).astype("int8")

    if (
        "P_emaildomain" in df.columns
        and "R_emaildomain" in df.columns
    ):
        df["Email_match"] = (
            df["P_emaildomain"].fillna("__MISSING__")
            ==
            df["R_emaildomain"].fillna("__MISSING__")
        ).astype("int8")

    # -----------------------------------------------------
    # Device / browser information
    # -----------------------------------------------------
    device_columns = [
        c for c in
        ["DeviceType", "DeviceInfo", "id_30", "id_31"]
        if c in df.columns
    ]

    if device_columns:
        df["Device_fields_available"] = (
            df[device_columns].notna().sum(axis=1)
        ).astype("int8")

    # -----------------------------------------------------
    # Identity availability
    #
    # This becomes an important FineX signal because
    # identity information exists only for a subset of
    # transactions.
    # -----------------------------------------------------
    identity_columns = [
        c for c in df.columns
        if c.startswith("id_")
    ]

    if identity_columns:
        df["Identity_fields_available"] = (
            df[identity_columns].notna().sum(axis=1)
        ).astype("int16")

        df["Has_identity_signal"] = (
            df["Identity_fields_available"] > 0
        ).astype("int8")

    # -----------------------------------------------------
    # Overall missingness signal
    #
    # Missingness itself can contain behavioral information
    # in fraud datasets.
    # -----------------------------------------------------
    df["Missing_fields_count"] = (
        df.isna().sum(axis=1)
    ).astype("int16")

    df["Missing_fields_ratio"] = (
        df.isna().mean(axis=1)
    ).astype("float32")

    return df


def add_identity_features(transaction_df, identity_df):
    """Merge identity information into transactions."""

    identity_df = identity_df.copy()

    # Avoid duplicate TransactionID if necessary.
    identity_features = [
        c for c in identity_df.columns
        if c != "TransactionID"
    ]

    merged = transaction_df.merge(
        identity_df[
            ["TransactionID"] + identity_features
        ],
        on="TransactionID",
        how="left",
        suffixes=("", "_identity")
    )

    return merged


def main():

    print("=" * 70)
    print("FineX — FEATURE ENGINEERING")
    print("=" * 70)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # Load transaction data
    # -----------------------------------------------------
    print("\n[1/4] Loading transaction dataset...")

    transaction = pd.read_csv(
        TRANSACTION_FILE
    )

    print(
        f"Transactions loaded: "
        f"{len(transaction):,}"
    )

    # -----------------------------------------------------
    # Load identity data
    # -----------------------------------------------------
    print("\n[2/4] Loading identity dataset...")

    identity = pd.read_csv(
        IDENTITY_FILE
    )

    print(
        f"Identity rows loaded: "
        f"{len(identity):,}"
    )

    # -----------------------------------------------------
    # Merge
    # -----------------------------------------------------
    print("\n[3/4] Joining transaction + identity data...")

    data = add_identity_features(
        transaction,
        identity
    )

    print(
        f"Merged dataset shape: "
        f"{data.shape}"
    )

    # -----------------------------------------------------
    # Engineer features
    # -----------------------------------------------------
    print("\n[4/4] Creating engineered features...")

    data = add_transaction_features(data)

    print(
        f"Final feature dataset shape: "
        f"{data.shape}"
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------
    print(
        f"\nSaving processed dataset to:\n"
        f"{OUTPUT_FILE}"
    )

    data.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 70)

    print("\nCreated features:")

    feature_names = [
        "Amount_log",
        "Amount_is_round",
        "Transaction_hour",
        "Transaction_day",
        "Transaction_week",
        "Is_night",
        "Is_weekend_like",
        "Card_fields_available",
        "Address_fields_available",
        "Email_fields_available",
        "Email_match",
        "Device_fields_available",
        "Identity_fields_available",
        "Has_identity_signal",
        "Missing_fields_count",
        "Missing_fields_ratio",
    ]

    for feature in feature_names:
        if feature in data.columns:
            print(f"  ✓ {feature}")

    print("\nOutput:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()