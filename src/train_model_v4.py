import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score


# ============================================================
# FineX - LightGBM V4
# Class-Imbalance Experiment
# ============================================================

DATA_PATH = Path("data/processed/features_base.csv")
TRAIN_IDS_PATH = Path("data/processed/train_ids.csv")
VAL_IDS_PATH = Path("data/processed/validation_ids.csv")

MODEL_PATH = Path("models/lightgbm_v4.txt")

# Best previous result
BASELINE_AUC = 0.911235
V2_AUC = 0.922048


def main():
    print("=" * 70)
    print("FineX - LIGHTGBM V4 TRAINING")
    print("Class-Imbalance Experiment")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Load processed feature dataset
    # --------------------------------------------------------
    print("\n[1/6] Loading feature dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Rows loaded:    {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    # --------------------------------------------------------
    # 2. Load time-aware train/validation split
    # --------------------------------------------------------
    print("\n[2/6] Loading train/validation split...")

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

    # Safety check: no ID overlap
    overlap = train_id_set.intersection(val_id_set)

    if overlap:
        raise ValueError(
            f"Train/validation leakage detected: {len(overlap):,} overlapping IDs."
        )

    print("Train/validation overlap: 0")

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

    # --------------------------------------------------------
    # Convert categorical features
    # --------------------------------------------------------
    categorical_columns = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    for col in categorical_columns:
        X_train[col] = X_train[col].astype("category")

        X_val[col] = X_val[col].astype(
            pd.CategoricalDtype(
                categories=X_train[col].cat.categories
            )
        )

    print(f"Training features:   {X_train.shape[1]:,}")
    print(f"Categorical features: {len(categorical_columns):,}")

    # --------------------------------------------------------
    # Fraud statistics
    # --------------------------------------------------------
    positive_count = int(y_train.sum())
    negative_count = int(len(y_train) - positive_count)

    fraud_rate = y_train.mean()

    scale_pos_weight = negative_count / positive_count

    print(f"\nTraining fraud cases:     {positive_count:,}")
    print(f"Training non-fraud cases: {negative_count:,}")
    print(f"Training fraud rate:      {fraud_rate * 100:.3f}%")
    print(f"scale_pos_weight:         {scale_pos_weight:.4f}")

    print(f"\nValidation fraud rate:    {y_val.mean() * 100:.3f}%")

    # --------------------------------------------------------
    # 5. Train V4
    # --------------------------------------------------------
    print("\n[5/6] Training LightGBM V4...")
    print("Class imbalance weighting: ENABLED")

    model = lgb.LGBMClassifier(
        objective="binary",

        # Keep the strong V2-style configuration
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,

        subsample=0.8,
        colsample_bytree=0.8,

        # V4 experiment
        scale_pos_weight=scale_pos_weight,

        random_state=42,
        n_jobs=-1,

        verbosity=-1,
    )

    model.fit(
        X_train,
        y_train,

        categorical_feature=categorical_columns,

        eval_set=[(X_val, y_val)],

        eval_names=["valid_0"],

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=100,
                verbose=True
            ),
            lgb.log_evaluation(
                period=50
            ),
        ],
    )

    # --------------------------------------------------------
    # 6. Evaluation
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("V4 EVALUATION")
    print("=" * 70)

    val_predictions = model.predict_proba(X_val)[:, 1]

    v4_auc = roc_auc_score(
        y_val,
        val_predictions
    )

    best_iteration = model.best_iteration_

    print(f"\nValidation ROC-AUC: {v4_auc:.6f}")
    print(f"Best iteration:     {best_iteration}")

    print("\nPrevious results:")
    print(f"Baseline ROC-AUC:   {BASELINE_AUC:.6f}")
    print(f"V2 ROC-AUC:         {V2_AUC:.6f}")
    print(f"V4 ROC-AUC:         {v4_auc:.6f}")

    # --------------------------------------------------------
    # Improvements
    # --------------------------------------------------------
    v4_vs_baseline = v4_auc - BASELINE_AUC
    v4_vs_v2 = v4_auc - V2_AUC

    print("\nImprovements:")
    print(f"V4 vs Baseline:     {v4_vs_baseline:+.6f}")
    print(f"V4 vs V2:           {v4_vs_v2:+.6f}")

    # --------------------------------------------------------
    # Determine result
    # --------------------------------------------------------
    print("\n" + "-" * 70)

    if v4_auc > V2_AUC:
        print("RESULT: V4 IMPROVED OVER V2")
        print(f"New best ROC-AUC: {v4_auc:.6f}")

    elif v4_auc == V2_AUC:
        print("RESULT: V4 MATCHED V2")

    else:
        print("RESULT: V4 DID NOT IMPROVE OVER V2")
        print(f"V2 remains best at {V2_AUC:.6f}")

    print("-" * 70)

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
    print("LIGHTGBM V4 TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()