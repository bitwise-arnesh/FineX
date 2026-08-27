import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score


# ============================================================
# FineX - LightGBM Improved Model (V2)
# ============================================================

DATA_PATH = Path("data/processed/features_base.csv")
TRAIN_IDS_PATH = Path("data/processed/train_ids.csv")
VAL_IDS_PATH = Path("data/processed/validation_ids.csv")

MODEL_PATH = Path("models/lightgbm_v2.txt")


def main():
    print("=" * 70)
    print("FineX - LIGHTGBM IMPROVED MODEL V2")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load feature dataset
    # --------------------------------------------------------
    print("\n[1/6] Loading feature dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Rows loaded:    {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    # --------------------------------------------------------
    # 2. Load time-aware split
    # --------------------------------------------------------
    print("\n[2/6] Loading time-aware train/validation split...")

    train_ids = pd.read_csv(TRAIN_IDS_PATH)
    val_ids = pd.read_csv(VAL_IDS_PATH)

    print(f"Training IDs:   {len(train_ids):,}")
    print(f"Validation IDs: {len(val_ids):,}")

    # --------------------------------------------------------
    # 3. Create train/validation datasets
    # --------------------------------------------------------
    print("\n[3/6] Creating train/validation datasets...")

    train_id_set = set(train_ids["TransactionID"])
    val_id_set = set(val_ids["TransactionID"])

    train_df = df[df["TransactionID"].isin(train_id_set)].copy()
    val_df = df[df["TransactionID"].isin(val_id_set)].copy()

    print(f"Training rows:   {len(train_df):,}")
    print(f"Validation rows: {len(val_df):,}")

    # Safety check: no transaction leakage
    overlap = train_id_set.intersection(val_id_set)

    print(f"Train/Validation ID overlap: {len(overlap)}")

    if overlap:
        raise ValueError("Data leakage detected: train/validation IDs overlap.")

    # --------------------------------------------------------
    # 4. Prepare features
    # --------------------------------------------------------
    print("\n[4/6] Preparing features...")

    target = "isFraud"

    drop_columns = ["TransactionID", target]

    X_train = train_df.drop(columns=drop_columns)
    y_train = train_df[target]

    X_val = val_df.drop(columns=drop_columns)
    y_val = val_df[target]

    # Detect categorical columns
    categorical_columns = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Make sure train/validation use identical category mappings
    for col in categorical_columns:
        X_train[col] = X_train[col].astype("category")

        X_val[col] = X_val[col].astype(
            pd.CategoricalDtype(
                categories=X_train[col].cat.categories
            )
        )

    print(f"Training features:   {X_train.shape[1]:,}")
    print(f"Categorical features: {len(categorical_columns):,}")

    print(
        f"Training fraud rate:   {y_train.mean() * 100:.3f}%"
    )

    print(
        f"Validation fraud rate: {y_val.mean() * 100:.3f}%"
    )

    # --------------------------------------------------------
    # 5. Train improved LightGBM
    # --------------------------------------------------------
    print("\n[5/6] Training improved LightGBM model...")

    model = lgb.LGBMClassifier(
        objective="binary",

        # More expressive than baseline
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=-1,

        # Reduce overfitting
        min_child_samples=100,
        min_split_gain=0.0,

        # Row and feature subsampling
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,

        # Regularization
        reg_alpha=0.1,
        reg_lambda=0.5,

        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,

        categorical_feature=categorical_columns,

        eval_set=[(X_val, y_val)],

        callbacks=[
            lgb.early_stopping(75),
            lgb.log_evaluation(50),
        ],
    )

    # --------------------------------------------------------
    # 6. Evaluation
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("V2 EVALUATION")
    print("=" * 70)

    val_predictions = model.predict_proba(X_val)[:, 1]

    auc = roc_auc_score(
        y_val,
        val_predictions
    )

    print(f"\nValidation ROC-AUC: {auc:.6f}")

    print(f"Best iteration:      {model.best_iteration_}")

    # --------------------------------------------------------
    # Compare against baseline
    # --------------------------------------------------------
    baseline_auc = 0.911235

    improvement = auc - baseline_auc

    print(f"\nBaseline ROC-AUC:    {baseline_auc:.6f}")
    print(f"V2 ROC-AUC:          {auc:.6f}")
    print(f"Improvement:         {improvement:+.6f}")

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.booster_.save_model(
        str(MODEL_PATH)
    )

    print(f"\nModel saved to: {MODEL_PATH}")

    print("\n" + "=" * 70)
    print("LIGHTGBM V2 TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()