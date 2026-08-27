import pandas as pd
import lightgbm as lgb

from pathlib import Path
from sklearn.metrics import roc_auc_score


# ============================================================
# FineX - Final LightGBM Model
#
# Uses:
#   70% Final Training Set
#   15% Validation Set
#
# IMPORTANT:
#   test_ids.csv is NEVER loaded here.
#
# Based on the best previous model:
#   LightGBM V2
#   Previous ROC-AUC: 0.922048
# ============================================================


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

DATA_PATH = Path(
    "data/processed/features_base.csv"
)

TRAIN_IDS_PATH = Path(
    "data/processed/train_ids_final.csv"
)

VAL_IDS_PATH = Path(
    "data/processed/validation_ids_final.csv"
)

MODEL_PATH = Path(
    "models/lightgbm_final.txt"
)


# ------------------------------------------------------------
# Constants
# ------------------------------------------------------------

ID_COLUMN = "TransactionID"
TARGET = "isFraud"

PREVIOUS_V2_AUC = 0.922048
BASELINE_AUC = 0.911235


def main():

    print("=" * 75)
    print("FineX - FINAL LIGHTGBM DEVELOPMENT TRAINING")
    print("=" * 75)

    print("\nIMPORTANT:")
    print("The final test set will NOT be loaded during this stage.")
    print("Test data remains completely untouched.")

    # ========================================================
    # 1. Load feature dataset
    # ========================================================

    print("\n[1/7] Loading feature dataset...")

    df = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Rows loaded:    {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns):,}"
    )

    # --------------------------------------------------------
    # Verify required columns
    # --------------------------------------------------------

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in features dataset."
        )

    if TARGET not in df.columns:
        raise ValueError(
            f"{TARGET} not found in features dataset."
        )

    # ========================================================
    # 2. Load FINAL train / validation IDs
    # ========================================================

    print(
        "\n[2/7] Loading final train/validation split..."
    )

    train_ids = pd.read_csv(
        TRAIN_IDS_PATH
    )

    val_ids = pd.read_csv(
        VAL_IDS_PATH
    )

    print(
        f"Training IDs:   {len(train_ids):,}"
    )

    print(
        f"Validation IDs: {len(val_ids):,}"
    )

    # --------------------------------------------------------
    # Verify ID columns
    # --------------------------------------------------------

    if ID_COLUMN not in train_ids.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in train_ids_final.csv"
        )

    if ID_COLUMN not in val_ids.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in validation_ids_final.csv"
        )

    # ========================================================
    # 3. Create train / validation datasets
    # ========================================================

    print(
        "\n[3/7] Creating final development datasets..."
    )

    train_id_set = set(
        train_ids[ID_COLUMN]
    )

    val_id_set = set(
        val_ids[ID_COLUMN]
    )

    # --------------------------------------------------------
    # Leakage check
    # --------------------------------------------------------

    overlap = (
        train_id_set.intersection(
            val_id_set
        )
    )

    print(
        f"Train/Validation ID overlap: {len(overlap)}"
    )

    if overlap:
        raise ValueError(
            "DATA LEAKAGE DETECTED: "
            "Train and validation IDs overlap."
        )

    # --------------------------------------------------------
    # Build dataframes
    # --------------------------------------------------------

    train_df = df[
        df[ID_COLUMN].isin(train_id_set)
    ].copy()

    val_df = df[
        df[ID_COLUMN].isin(val_id_set)
    ].copy()

    print(
        f"Training rows:   {len(train_df):,}"
    )

    print(
        f"Validation rows: {len(val_df):,}"
    )

    # --------------------------------------------------------
    # Verify expected sizes
    # --------------------------------------------------------

    if len(train_df) != len(train_ids):
        raise ValueError(
            "Training ID count does not match "
            "feature dataset rows."
        )

    if len(val_df) != len(val_ids):
        raise ValueError(
            "Validation ID count does not match "
            "feature dataset rows."
        )

    # ========================================================
    # 4. Prepare features
    # ========================================================

    print(
        "\n[4/7] Preparing features..."
    )

    drop_columns = [
        ID_COLUMN,
        TARGET
    ]

    X_train = train_df.drop(
        columns=drop_columns
    )

    y_train = train_df[TARGET].copy()

    X_val = val_df.drop(
        columns=drop_columns
    )

    y_val = val_df[TARGET].copy()

    # --------------------------------------------------------
    # Detect categorical features
    # --------------------------------------------------------

    categorical_columns = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    print(
        f"Training features:    {X_train.shape[1]:,}"
    )

    print(
        f"Categorical features:  {len(categorical_columns):,}"
    )

    # --------------------------------------------------------
    # Apply identical category mappings
    # --------------------------------------------------------

    for col in categorical_columns:

        X_train[col] = X_train[
            col
        ].astype("category")

        category_dtype = pd.CategoricalDtype(
            categories=X_train[
                col
            ].cat.categories
        )

        X_val[col] = X_val[
            col
        ].astype(category_dtype)

    # --------------------------------------------------------
    # Fraud statistics
    # --------------------------------------------------------

    fraud_rate_train = y_train.mean()

    fraud_rate_val = y_val.mean()

    print(
        f"\nTraining fraud rate:   "
        f"{fraud_rate_train * 100:.3f}%"
    )

    print(
        f"Validation fraud rate: "
        f"{fraud_rate_val * 100:.3f}%"
    )

    print(
        f"Training fraud cases:  "
        f"{int(y_train.sum()):,}"
    )

    print(
        f"Validation fraud cases: "
        f"{int(y_val.sum()):,}"
    )

    # ========================================================
    # 5. Train final development model
    # ========================================================

    print(
        "\n[5/7] Training final LightGBM model..."
    )

    print(
        "Using the proven V2 configuration."
    )

    model = lgb.LGBMClassifier(

        objective="binary",

        # ----------------------------------------------------
        # Model capacity
        # ----------------------------------------------------

        n_estimators=1000,

        learning_rate=0.03,

        num_leaves=63,

        max_depth=-1,

        # ----------------------------------------------------
        # Overfitting control
        # ----------------------------------------------------

        min_child_samples=100,

        min_split_gain=0.0,

        # ----------------------------------------------------
        # Subsampling
        # ----------------------------------------------------

        subsample=0.8,

        subsample_freq=1,

        colsample_bytree=0.8,

        # ----------------------------------------------------
        # Regularization
        # ----------------------------------------------------

        reg_alpha=0.1,

        reg_lambda=0.5,

        # ----------------------------------------------------
        # Reproducibility
        # ----------------------------------------------------

        random_state=42,

        n_jobs=-1,
    )

    model.fit(

        X_train,

        y_train,

        categorical_feature=categorical_columns,

        eval_set=[
            (
                X_val,
                y_val
            )
        ],

        callbacks=[

            lgb.early_stopping(
                stopping_rounds=75
            ),

            lgb.log_evaluation(
                period=50
            ),
        ]
    )

    # ========================================================
    # 6. Validation evaluation
    # ========================================================

    print(
        "\n[6/7] Evaluating on validation set..."
    )

    val_predictions = model.predict_proba(
        X_val
    )[:, 1]

    validation_auc = roc_auc_score(
        y_val,
        val_predictions
    )

    print("\n" + "=" * 75)
    print("FINAL DEVELOPMENT MODEL - VALIDATION RESULTS")
    print("=" * 75)

    print(
        f"\nValidation ROC-AUC: "
        f"{validation_auc:.6f}"
    )

    print(
        f"Best iteration:      "
        f"{model.best_iteration_}"
    )

    print(
        f"\nPrevious V2 ROC-AUC:  "
        f"{PREVIOUS_V2_AUC:.6f}"
    )

    print(
        f"New validation AUC:   "
        f"{validation_auc:.6f}"
    )

    print(
        f"\nChange vs previous V2: "
        f"{validation_auc - PREVIOUS_V2_AUC:+.6f}"
    )

    print(
        f"Change vs baseline:    "
        f"{validation_auc - BASELINE_AUC:+.6f}"
    )

    # ========================================================
    # 7. Save model
    # ========================================================

    print(
        "\n[7/7] Saving final development model..."
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.booster_.save_model(
        str(MODEL_PATH)
    )

    print(
        f"\nModel saved to:"
        f"\n{MODEL_PATH}"
    )

    print("\n" + "=" * 75)
    print(
        "FINAL DEVELOPMENT TRAINING COMPLETE"
    )
    print("=" * 75)

    print(
        "\nTEST SET STATUS:"
    )

    print(
        "UNCHANGED / NOT LOADED / NOT USED"
    )

    print(
        "\nNext stage:"
    )

    print(
        "Final held-out test evaluation + "
        "AI Risk Manager decision layer."
    )


if __name__ == "__main__":
    main()