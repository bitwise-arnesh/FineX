import pandas as pd
import lightgbm as lgb

from pathlib import Path
from sklearn.metrics import roc_auc_score


# ============================================================
# FineX - LightGBM V5
# Class-Imbalance + Categorical Feature Handling Experiment
# ============================================================

DATA_PATH = Path("data/processed/features_base.csv")
TRAIN_IDS_PATH = Path("data/processed/train_ids.csv")
VAL_IDS_PATH = Path("data/processed/validation_ids.csv")

V2_MODEL_PATH = Path("models/lightgbm_v2.txt")
MODEL_PATH = Path("models/lightgbm_v5.txt")

# IMPORTANT:
# The raw IEEE-CIS dataset uses "isFraud" with lowercase "is".
TARGET = "isFraud"

ID_COLUMN = "TransactionID"

BASELINE_AUC = 0.911235
V2_AUC = 0.922048

TOP_N = 25


def main():

    print("=" * 70)
    print("FineX - LIGHTGBM V5 TRAINING")
    print("Class-Imbalance + Categorical Feature Handling Experiment")
    print("=" * 70)

    # ========================================================
    # 1. Load processed feature dataset
    # ========================================================

    print("\n[1/7] Loading processed feature dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_PATH}"
        )

    if not TRAIN_IDS_PATH.exists():
        raise FileNotFoundError(
            f"Training IDs file not found: {TRAIN_IDS_PATH}"
        )

    if not VAL_IDS_PATH.exists():
        raise FileNotFoundError(
            f"Validation IDs file not found: {VAL_IDS_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    train_ids = pd.read_csv(TRAIN_IDS_PATH)
    val_ids = pd.read_csv(VAL_IDS_PATH)

    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {df.shape[1]:,}")

    # ========================================================
    # 2. Check target and prepare split
    # ========================================================

    print("\n[2/7] Checking target and preparing train/validation split...")

    # --------------------------------------------------------
    # Target check
    # --------------------------------------------------------

    if TARGET not in df.columns:

        print(
            f"{TARGET} not found in features_base.csv."
        )

        print(
            "Loading target from raw train_transaction.csv..."
        )

        RAW_TRANSACTION_PATH = Path(
            "data/raw/train_transaction.csv"
        )

        if not RAW_TRANSACTION_PATH.exists():
            raise FileNotFoundError(
                "Neither target column nor raw transaction file was found."
            )

        raw_target = pd.read_csv(
            RAW_TRANSACTION_PATH,
            usecols=[ID_COLUMN, TARGET]
        )

        # Merge target into processed feature dataset
        df = df.merge(
            raw_target,
            on=ID_COLUMN,
            how="left",
            validate="one_to_one"
        )

        print(
            f"Target '{TARGET}' successfully merged from raw dataset."
        )

    else:

        print(
            f"Target '{TARGET}' found in features_base.csv."
        )

    # --------------------------------------------------------
    # ID checks
    # --------------------------------------------------------

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in features dataset."
        )

    if ID_COLUMN not in train_ids.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in train_ids.csv."
        )

    if ID_COLUMN not in val_ids.columns:
        raise ValueError(
            f"{ID_COLUMN} not found in validation_ids.csv."
        )

    # --------------------------------------------------------
    # Target validation
    # --------------------------------------------------------

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' could not be created."
        )

    missing_target = df[TARGET].isna().sum()

    if missing_target > 0:

        raise ValueError(
            f"Target column contains {missing_target:,} missing values."
        )

    # --------------------------------------------------------
    # Create train/validation split
    # --------------------------------------------------------

    train_id_set = set(
        train_ids[ID_COLUMN]
    )

    val_id_set = set(
        val_ids[ID_COLUMN]
    )

    train_df = df[
        df[ID_COLUMN].isin(train_id_set)
    ].copy()

    val_df = df[
        df[ID_COLUMN].isin(val_id_set)
    ].copy()

    print(
        f"Training rows: {len(train_df):,}"
    )

    print(
        f"Validation rows: {len(val_df):,}"
    )

    if len(train_df) == 0:
        raise ValueError(
            "Training dataframe is empty."
        )

    if len(val_df) == 0:
        raise ValueError(
            "Validation dataframe is empty."
        )

    # ========================================================
    # 3. Load V2 model and select important features
    # ========================================================

    print(
        "\n[3/7] Loading V2 model and selecting important features..."
    )

    if not V2_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"V2 model not found: {V2_MODEL_PATH}"
        )

    v2_model = lgb.Booster(
        model_file=str(V2_MODEL_PATH)
    )

    feature_names = v2_model.feature_name()

    importances = v2_model.feature_importance(
        importance_type="gain"
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances
        }
    )

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    selected_features = (
        importance_df
        .head(TOP_N)["feature"]
        .tolist()
    )

    # --------------------------------------------------------
    # Keep only features existing in current dataset
    # --------------------------------------------------------

    selected_features = [
        feature
        for feature in selected_features
        if feature in train_df.columns
        and feature != TARGET
        and feature != ID_COLUMN
    ]

    print(
        f"V2 important features available: "
        f"{len(selected_features)}"
    )

    print("\nSelected features:")

    for i, feature in enumerate(
        selected_features,
        start=1
    ):
        print(
            f"{i:2}. {feature}"
        )

    if len(selected_features) == 0:

        raise ValueError(
            "No V2 selected features were found "
            "in features_base.csv."
        )

    # ========================================================
    # 4. Build X/y
    # ========================================================

    print(
        "\n[4/7] Preparing V5 feature matrices..."
    )

    X_train = train_df[
        selected_features
    ].copy()

    X_val = val_df[
        selected_features
    ].copy()

    y_train = train_df[
        TARGET
    ].copy()

    y_val = val_df[
        TARGET
    ].copy()

    # --------------------------------------------------------
    # Ensure target is numeric
    # --------------------------------------------------------

    y_train = pd.to_numeric(
        y_train,
        errors="raise"
    ).astype("int8")

    y_val = pd.to_numeric(
        y_val,
        errors="raise"
    ).astype("int8")

    print(
        f"Training rows: {len(X_train):,}"
    )

    print(
        f"Validation rows: {len(X_val):,}"
    )

    print(
        f"V5 features: {len(selected_features)}"
    )

    # ========================================================
    # 5. Handle categorical and problematic dtypes
    # ========================================================

    print(
        "\n[5/7] Checking and converting feature data types..."
    )

    categorical_features = []

    # --------------------------------------------------------
    # Process every selected feature
    # --------------------------------------------------------

    for column in selected_features:

        train_dtype = X_train[column].dtype

        # ----------------------------------------------------
        # String / object columns
        # ----------------------------------------------------

        if (
            pd.api.types.is_object_dtype(train_dtype)
            or pd.api.types.is_string_dtype(train_dtype)
        ):

            categorical_features.append(
                column
            )

            # ------------------------------------------------
            # Create ONE shared category vocabulary.
            # This guarantees train and validation use
            # exactly the same category definitions.
            # ------------------------------------------------

            combined = pd.concat(
                [
                    X_train[column],
                    X_val[column]
                ],
                ignore_index=True
            )

            combined = combined.astype(
                "string"
            )

            categories = (
                combined
                .dropna()
                .unique()
                .tolist()
            )

            X_train[column] = pd.Categorical(
                X_train[column].astype("string"),
                categories=categories
            )

            X_val[column] = pd.Categorical(
                X_val[column].astype("string"),
                categories=categories
            )

        # ----------------------------------------------------
        # Boolean columns
        # ----------------------------------------------------

        elif pd.api.types.is_bool_dtype(
            train_dtype
        ):

            X_train[column] = (
                X_train[column]
                .astype("int8")
            )

            X_val[column] = (
                X_val[column]
                .astype("int8")
            )

        # ----------------------------------------------------
        # Nullable integer columns
        # ----------------------------------------------------

        elif str(train_dtype).startswith(
            "Int"
        ):

            X_train[column] = (
                X_train[column]
                .astype("float32")
            )

            X_val[column] = (
                X_val[column]
                .astype("float32")
            )

    # --------------------------------------------------------
    # Print categorical features
    # --------------------------------------------------------

    print(
        f"Categorical features detected: "
        f"{len(categorical_features)}"
    )

    if categorical_features:

        print("\nCategorical features:")

        for feature in categorical_features:

            print(
                f" - {feature}"
            )

    # ========================================================
    # Final dtype verification
    # ========================================================

    print(
        "\nFinal feature dtype check..."
    )

    bad_columns = []

    for column in selected_features:

        dtype = X_train[column].dtype

        is_numeric = (
            pd.api.types.is_numeric_dtype(
                dtype
            )
        )

        is_bool = (
            pd.api.types.is_bool_dtype(
                dtype
            )
        )

        is_categorical = (
            isinstance(
                dtype,
                pd.CategoricalDtype
            )
        )

        if not (
            is_numeric
            or is_bool
            or is_categorical
        ):

            bad_columns.append(
                f"{column}: {dtype}"
            )

    if bad_columns:

        print(
            "\nERROR: Unsupported pandas dtypes found:"
        )

        for item in bad_columns:

            print(
                f" - {item}"
            )

        raise ValueError(
            "Some features still have unsupported "
            "pandas dtypes."
        )

    print(
        "All feature dtypes are LightGBM compatible."
    )

    # ========================================================
    # Class imbalance calculation
    # ========================================================

    fraud_rate_train = y_train.mean()
    fraud_rate_val = y_val.mean()

    negative_count = (
        y_train == 0
    ).sum()

    positive_count = (
        y_train == 1
    ).sum()

    if positive_count == 0:

        raise ValueError(
            "No positive fraud samples found."
        )

    scale_pos_weight = (
        negative_count /
        positive_count
    )

    print(
        f"\nTraining fraud rate: "
        f"{fraud_rate_train:.6f}"
    )

    print(
        f"Validation fraud rate: "
        f"{fraud_rate_val:.6f}"
    )

    print(
        f"Non-fraud samples: "
        f"{negative_count:,}"
    )

    print(
        f"Fraud samples: "
        f"{positive_count:,}"
    )

    print(
        f"Scale positive weight: "
        f"{scale_pos_weight:.4f}"
    )

    # ========================================================
    # 6. Train V5
    # ========================================================

    print(
        "\n[6/7] Training V5..."
    )

    params = {

        "objective": "binary",

        "metric": "binary_logloss",

        "boosting_type": "gbdt",

        "learning_rate": 0.03,

        "num_leaves": 31,

        "max_depth": -1,

        "min_child_samples": 100,

        "subsample": 0.8,

        "subsample_freq": 1,

        "colsample_bytree": 0.8,

        "reg_alpha": 0.1,

        "reg_lambda": 0.2,

        "scale_pos_weight": scale_pos_weight,

        "verbosity": -1,

        "seed": 42,

        "feature_fraction_seed": 42,

        "bagging_seed": 42,

        "data_random_seed": 42,
    }

    print(
        "\nTraining parameters:"
    )

    for key, value in params.items():

        print(
            f"{key}: {value}"
        )

    # --------------------------------------------------------
    # Create LightGBM datasets
    # --------------------------------------------------------

    train_dataset = lgb.Dataset(
        X_train,
        label=y_train,
        categorical_feature=categorical_features,
        free_raw_data=False
    )

    validation_dataset = lgb.Dataset(
        X_val,
        label=y_val,
        categorical_feature=categorical_features,
        reference=train_dataset,
        free_raw_data=False
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model = lgb.train(

        params,

        train_dataset,

        num_boost_round=1000,

        valid_sets=[
            train_dataset,
            validation_dataset
        ],

        valid_names=[
            "train",
            "valid"
        ],

        callbacks=[

            lgb.early_stopping(
                stopping_rounds=100
            ),

            lgb.log_evaluation(
                period=50
            )
        ]
    )

    # ========================================================
    # 7. Evaluate V5
    # ========================================================

    print(
        "\n[7/7] Evaluating V5..."
    )

    val_predictions = model.predict(
        X_val,
        num_iteration=model.best_iteration
    )

    auc = roc_auc_score(
        y_val,
        val_predictions
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "V5 EVALUATION"
    )

    print(
        "=" * 70
    )

    print(
        f"\nValidation ROC-AUC: "
        f"{auc:.6f}"
    )

    print(
        f"Best iteration: "
        f"{model.best_iteration}"
    )

    print(
        f"\nBaseline ROC-AUC: "
        f"{BASELINE_AUC:.6f}"
    )

    print(
        f"V2 ROC-AUC:       "
        f"{V2_AUC:.6f}"
    )

    print(
        f"V5 ROC-AUC:       "
        f"{auc:.6f}"
    )

    print(
        f"\nV5 vs Baseline: "
        f"{auc - BASELINE_AUC:+.6f}"
    )

    print(
        f"V5 vs V2:       "
        f"{auc - V2_AUC:+.6f}"
    )

    # ========================================================
    # Determine winner
    # ========================================================

    print(
        "\n" + "-" * 70
    )

    if auc > V2_AUC:

        print(
            "RESULT: V5 IMPROVED OVER V2"
        )

        print(
            f"New best ROC-AUC: "
            f"{auc:.6f}"
        )

    else:

        print(
            "RESULT: V5 DID NOT IMPROVE OVER V2"
        )

        print(
            f"V2 remains best at "
            f"{V2_AUC:.6f}"
        )

    print(
        "-" * 70
    )

    # ========================================================
    # Save model
    # ========================================================

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_model(
        str(MODEL_PATH)
    )

    print(
        f"\nModel saved to: "
        f"{MODEL_PATH}"
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "LIGHTGBM V5 TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()