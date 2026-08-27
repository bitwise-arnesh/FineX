import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score


# ============================================================
# FineX - LightGBM Baseline Training
# ============================================================

DATA_PATH = Path("data/processed/features_base.csv")
TRAIN_IDS_PATH = Path("data/processed/train_ids.csv")
VAL_IDS_PATH = Path("data/processed/validation_ids.csv")
MODEL_PATH = Path("models/lightgbm_baseline.txt")


def main():
    print("=" * 70)
    print("FineX - LIGHTGBM BASELINE TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load processed feature dataset
    # --------------------------------------------------------
    print("\n[1/5] Loading feature dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    # --------------------------------------------------------
    # 2. Load time-aware train/validation split
    # --------------------------------------------------------
    print("\n[2/5] Loading train/validation split...")

    train_ids = pd.read_csv(TRAIN_IDS_PATH)
    val_ids = pd.read_csv(VAL_IDS_PATH)

    print(f"Training IDs:   {len(train_ids):,}")
    print(f"Validation IDs: {len(val_ids):,}")

    # --------------------------------------------------------
    # 3. Create train/validation datasets
    # --------------------------------------------------------
    print("\n[3/5] Creating train/validation datasets...")

    train_id_set = set(train_ids["TransactionID"])
    val_id_set = set(val_ids["TransactionID"])

    train_df = df[df["TransactionID"].isin(train_id_set)].copy()
    val_df = df[df["TransactionID"].isin(val_id_set)].copy()

    print(f"Training rows:   {len(train_df):,}")
    print(f"Validation rows: {len(val_df):,}")

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------
    if len(train_df) == 0:
        raise ValueError("Training dataset is empty.")

    if len(val_df) == 0:
        raise ValueError("Validation dataset is empty.")

    train_overlap = set(train_df["TransactionID"]) & set(val_df["TransactionID"])

    if train_overlap:
        raise ValueError(
            f"Data leakage detected: {len(train_overlap):,} "
            "TransactionIDs appear in both train and validation."
        )

    # --------------------------------------------------------
    # 4. Separate target and features
    # --------------------------------------------------------
    print("\n[4/5] Preparing features...")

    target = "isFraud"

    drop_columns = ["TransactionID", target]

    X_train = train_df.drop(columns=drop_columns)
    y_train = train_df[target]

    X_val = val_df.drop(columns=drop_columns)
    y_val = val_df[target]

    # --------------------------------------------------------
    # Convert categorical columns to pandas category dtype
    # --------------------------------------------------------
    categorical_columns = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    for col in categorical_columns:
        X_train[col] = X_train[col].astype("category")

        # Ensure validation uses the same category mapping
        X_val[col] = X_val[col].astype(
            pd.CategoricalDtype(
                categories=X_train[col].cat.categories
            )
        )

    print(f"Training features:    {X_train.shape[1]:,}")
    print(f"Categorical features:  {len(categorical_columns):,}")
    print(f"Numeric features:      {X_train.shape[1] - len(categorical_columns):,}")

    print(f"Training fraud rate:   {y_train.mean() * 100:.3f}%")
    print(f"Validation fraud rate: {y_val.mean() * 100:.3f}%")

    # --------------------------------------------------------
    # 5. Train LightGBM baseline
    # --------------------------------------------------------
    print("\n[5/5] Training LightGBM baseline...")
    print("This may take some time on the full dataset.\n")

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        categorical_feature=categorical_columns,
        eval_set=[(X_val, y_val)],
        eval_names=["validation"],
        callbacks=[
            lgb.early_stopping(50),
            lgb.log_evaluation(50),
        ],
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)

    val_predictions = model.predict_proba(X_val)[:, 1]

    auc = roc_auc_score(y_val, val_predictions)

    print(f"\nValidation ROC-AUC: {auc:.6f}")

    # --------------------------------------------------------
    # Save trained model
    # --------------------------------------------------------
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model.booster_.save_model(str(MODEL_PATH))

    print(f"\nModel saved to: {MODEL_PATH}")

    print("\n" + "=" * 70)
    print("BASELINE TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()