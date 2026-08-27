import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import roc_auc_score


# ============================================================
# FineX - LightGBM V3 Training
# Stronger model configuration
# ============================================================

DATA_PATH = Path("data/processed/features_base.csv")
TRAIN_IDS_PATH = Path("data/processed/train_ids.csv")
VAL_IDS_PATH = Path("data/processed/validation_ids.csv")

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "lightgbm_v3.txt"


def main():
    print("=" * 75)
    print("FineX - LIGHTGBM V3 TRAINING")
    print("=" * 75)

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

    print(f"Training IDs:    {len(train_ids):,}")
    print(f"Validation IDs:  {len(val_ids):,}")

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

    # Safety check: no overlap
    overlap = train_id_set.intersection(val_id_set)

    print(f"Train/validation ID overlap: {len(overlap):,}")

    if len(overlap) != 0:
        raise ValueError("ERROR: Train and validation IDs overlap!")

    # --------------------------------------------------------
    # 4. Prepare features
    # --------------------------------------------------------
    print("\n[4/6] Preparing features...")

    target = "isFraud"

    drop_columns = [
        "TransactionID",
        target,
    ]

    X_train = train_df.drop(columns=drop_columns)
    y_train = train_df[target]

    X_val = val_df.drop(columns=drop_columns)
    y_val = val_df[target]

    # --------------------------------------------------------
    # Convert categorical columns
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

    print(f"Training features:    {X_train.shape[1]:,}")
    print(f"Categorical features: {len(categorical_columns):,}")

    print(
        f"Training fraud rate:   "
        f"{y_train.mean() * 100:.3f}%"
    )

    print(
        f"Validation fraud rate: "
        f"{y_val.mean() * 100:.3f}%"
    )

    # --------------------------------------------------------
    # 5. Calculate class imbalance
    # --------------------------------------------------------
    print("\n[5/6] Configuring stronger LightGBM model...")

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    print(f"Non-fraud samples: {negative_count:,}")
    print(f"Fraud samples:     {positive_count:,}")
    print(f"Scale pos weight:  {scale_pos_weight:.4f}")

    # --------------------------------------------------------
    # V3 model
    # --------------------------------------------------------
    model = lgb.LGBMClassifier(
        objective="binary",

        # More boosting rounds + smaller learning rate
        n_estimators=2000,
        learning_rate=0.03,

        # More expressive trees
        num_leaves=63,
        max_depth=-1,

        # Regularization
        min_child_samples=50,
        min_split_gain=0.0,

        # Row / feature sampling
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,

        # L1/L2 regularization
        reg_alpha=0.1,
        reg_lambda=0.2,

        # Fraud class balancing
        scale_pos_weight=scale_pos_weight,

        random_state=42,
        n_jobs=-1,

        verbosity=-1,
    )

    print("\nStarting V3 training...")
    print("Parameters:")
    print("  n_estimators     =", 2000)
    print("  learning_rate    =", 0.03)
    print("  num_leaves       =", 63)
    print("  min_child_samples=", 50)
    print("  subsample        =", 0.85)
    print("  colsample_bytree =", 0.85)
    print("  reg_alpha        =", 0.1)
    print("  reg_lambda       =", 0.2)

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------
    model.fit(
        X_train,
        y_train,

        categorical_feature=categorical_columns,

        eval_set=[
            (X_val, y_val)
        ],

        eval_names=[
            "valid"
        ],

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=100,
                verbose=True
            ),
            lgb.log_evaluation(
                period=100
            ),
        ],
    )

    # --------------------------------------------------------
    # 6. Evaluation
    # --------------------------------------------------------
    print("\n" + "=" * 75)
    print("V3 EVALUATION")
    print("=" * 75)

    val_predictions = model.predict_proba(
        X_val
    )[:, 1]

    auc = roc_auc_score(
        y_val,
        val_predictions
    )

    baseline_auc = 0.911235
    v2_auc = 0.922048

    print(f"\nValidation ROC-AUC: {auc:.6f}")

    print(
        f"Best iteration:     "
        f"{model.best_iteration_}"
    )

    print("\nPrevious results:")
    print(f"Baseline ROC-AUC:   {baseline_auc:.6f}")
    print(f"V2 ROC-AUC:         {v2_auc:.6f}")
    print(f"V3 ROC-AUC:         {auc:.6f}")

    print("\nImprovements:")

    print(
        f"V3 vs Baseline:    "
        f"{auc - baseline_auc:+.6f}"
    )

    print(
        f"V3 vs V2:          "
        f"{auc - v2_auc:+.6f}"
    )

    if auc > v2_auc:
        print("\nRESULT: V3 IMPROVED over V2")
    elif auc < v2_auc:
        print("\nRESULT: V3 did not improve over V2")
    else:
        print("\nRESULT: V3 matched V2")

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model.booster_.save_model(
        str(MODEL_PATH)
    )

    print(f"\nModel saved to: {MODEL_PATH}")

    print("\n" + "=" * 75)
    print("LIGHTGBM V3 TRAINING COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()