import pandas as pd
import lightgbm as lgb

from pathlib import Path
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


# ============================================================
# FineX - AI Risk Manager
#
# Final Model:
#   LightGBM final development model
#
# Evaluation strategy:
#   1. Validation set -> choose operating threshold
#   2. Test set       -> FINAL evaluation only
#
# The test set is NEVER used for threshold selection.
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

TEST_IDS_PATH = Path(
    "data/processed/test_ids.csv"
)

MODEL_PATH = Path(
    "models/lightgbm_final.txt"
)

RESULTS_PATH = Path(
    "data/processed/final_test_predictions.csv"
)


# ------------------------------------------------------------
# Dataset columns
# ------------------------------------------------------------

ID_COLUMN = "TransactionID"
TARGET = "isFraud"
AMOUNT_COLUMN = "TransactionAmt"


# ------------------------------------------------------------
# Previous model benchmark
# ------------------------------------------------------------

DEVELOPMENT_AUC = 0.924023


# ------------------------------------------------------------
# Threshold search
# ------------------------------------------------------------

THRESHOLDS = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]


def prepare_features(
    dataframe,
    categorical_columns,
    category_mappings,
):
    """
    Prepare dataframe using the same feature representation
    used during final model training.
    """

    X = dataframe.drop(
        columns=[
            ID_COLUMN,
            TARGET,
        ]
    ).copy()

    for column in categorical_columns:

        X[column] = X[
            column
        ].astype(
            category_mappings[column]
        )

    return X


def calculate_metrics(
    y_true,
    predictions,
    amounts,
    threshold,
):
    """
    Calculate classification and financial metrics
    at a particular decision threshold.
    """

    decisions = (
        predictions >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        decisions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        decisions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        decisions,
        zero_division=0
    )

    total_legitimate = tn + fp

    if total_legitimate > 0:
        false_positive_rate = (
            fp / total_legitimate
        )
    else:
        false_positive_rate = 0.0

    # --------------------------------------------------------
    # Financial false-positive cost
    #
    # Legitimate transactions incorrectly blocked/flagged
    # represent potential lost merchant revenue.
    # --------------------------------------------------------

    false_positive_mask = (
        (y_true == 0)
        & (decisions == 1)
    )

    false_positive_cost = amounts[
        false_positive_mask
    ].sum()

    # --------------------------------------------------------
    # Fraud amount missed
    #
    # Fraud transactions incorrectly allowed through.
    # --------------------------------------------------------

    false_negative_mask = (
        (y_true == 1)
        & (decisions == 0)
    )

    fraud_amount_missed = amounts[
        false_negative_mask
    ].sum()

    total_flagged_amount = amounts[
        decisions == 1
    ].sum()

    return {
        "threshold": threshold,

        "precision": precision,

        "recall": recall,

        "false_positive_rate": false_positive_rate,

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "false_positive_cost": float(
            false_positive_cost
        ),

        "fraud_amount_missed": float(
            fraud_amount_missed
        ),

        "total_flagged_amount": float(
            total_flagged_amount
        ),
    }


def choose_validation_threshold(
    y_val,
    val_predictions,
    val_amounts,
):
    """
    Select threshold using VALIDATION ONLY.

    Primary objective:
        Minimize amount-weighted operational cost.

    Operational cost =
        legitimate amount incorrectly flagged
        +
        fraud amount missed
    """

    results = []

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            y_val,
            val_predictions,
            val_amounts,
            threshold
        )

        operational_cost = (
            metrics["false_positive_cost"]
            +
            metrics["fraud_amount_missed"]
        )

        metrics[
            "operational_cost"
        ] = float(
            operational_cost
        )

        results.append(
            metrics
        )

    results_df = pd.DataFrame(
        results
    )

    best_row = results_df.loc[
        results_df[
            "operational_cost"
        ].idxmin()
    ]

    return (
        float(best_row["threshold"]),
        results_df
    )


def print_threshold_table(
    results_df
):
    """
    Display validation threshold comparison.
    """

    print(
        "\nValidation threshold analysis:"
    )

    print(
        "-" * 95
    )

    print(
        f"{'Threshold':>10} "
        f"{'Precision':>12} "
        f"{'Recall':>10} "
        f"{'FPR':>10} "
        f"{'FP Cost':>18} "
        f"{'Fraud Missed':>18}"
    )

    print(
        "-" * 95
    )

    for _, row in results_df.iterrows():

        print(
            f"{row['threshold']:>10.2f} "
            f"{row['precision']:>12.4f} "
            f"{row['recall']:>10.4f} "
            f"{row['false_positive_rate']:>10.4f} "
            f"{row['false_positive_cost']:>18,.2f} "
            f"{row['fraud_amount_missed']:>18,.2f}"
        )

    print(
        "-" * 95
    )


def main():

    print("=" * 75)
    print("FineX - AI RISK MANAGER")
    print("=" * 75)

    print(
        "\nFinal development ROC-AUC:"
        f" {DEVELOPMENT_AUC:.6f}"
    )

    # ========================================================
    # 1. Load dataset
    # ========================================================

    print(
        "\n[1/8] Loading feature dataset..."
    )

    df = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Total rows: {len(df):,}"
    )

    # --------------------------------------------------------
    # Verify required columns
    # --------------------------------------------------------

    required_columns = [
        ID_COLUMN,
        TARGET,
        AMOUNT_COLUMN,
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    # ========================================================
    # 2. Load IDs
    # ========================================================

    print(
        "\n[2/8] Loading final dataset splits..."
    )

    train_ids = pd.read_csv(
        TRAIN_IDS_PATH
    )

    val_ids = pd.read_csv(
        VAL_IDS_PATH
    )

    test_ids = pd.read_csv(
        TEST_IDS_PATH
    )

    train_id_set = set(
        train_ids[ID_COLUMN]
    )

    val_id_set = set(
        val_ids[ID_COLUMN]
    )

    test_id_set = set(
        test_ids[ID_COLUMN]
    )

    print(
        f"Training IDs:   {len(train_id_set):,}"
    )

    print(
        f"Validation IDs: {len(val_id_set):,}"
    )

    print(
        f"Test IDs:       {len(test_id_set):,}"
    )

    # ========================================================
    # 3. Leakage checks
    # ========================================================

    print(
        "\n[3/8] Checking for data leakage..."
    )

    train_val_overlap = (
        train_id_set
        & val_id_set
    )

    train_test_overlap = (
        train_id_set
        & test_id_set
    )

    val_test_overlap = (
        val_id_set
        & test_id_set
    )

    print(
        f"Train/Validation overlap: "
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

    if (
        train_val_overlap
        or train_test_overlap
        or val_test_overlap
    ):

        raise ValueError(
            "DATA LEAKAGE DETECTED."
        )

    print(
        "Leakage check: PASSED"
    )

    # ========================================================
    # 4. Build datasets
    # ========================================================

    print(
        "\n[4/8] Building validation and test datasets..."
    )

    val_df = df[
        df[ID_COLUMN].isin(
            val_id_set
        )
    ].copy()

    test_df = df[
        df[ID_COLUMN].isin(
            test_id_set
        )
    ].copy()

    print(
        f"Validation rows: "
        f"{len(val_df):,}"
    )

    print(
        f"Test rows: "
        f"{len(test_df):,}"
    )

    # ========================================================
    # 5. Reconstruct feature representation
    # ========================================================

    print(
        "\n[5/8] Preparing model features..."
    )

    # --------------------------------------------------------
    # We reconstruct categorical mappings from the
    # development training data.
    # --------------------------------------------------------

    train_df = df[
        df[ID_COLUMN].isin(
            train_id_set
        )
    ].copy()

    X_train_reference = train_df.drop(
        columns=[
            ID_COLUMN,
            TARGET,
        ]
    )

    categorical_columns = (
        X_train_reference
        .select_dtypes(
            exclude="number"
        )
        .columns
        .tolist()
    )

    category_mappings = {}

    for column in categorical_columns:

        category_series = (
            X_train_reference[column]
            .astype("category")
        )

        category_mappings[
            column
        ] = pd.CategoricalDtype(
            categories=(
                category_series
                .cat.categories
            )
        )

    print(
        f"Categorical features: "
        f"{len(categorical_columns)}"
    )

    X_val = prepare_features(
        val_df,
        categorical_columns,
        category_mappings
    )

    X_test = prepare_features(
        test_df,
        categorical_columns,
        category_mappings
    )

    y_val = val_df[
        TARGET
    ].copy()

    y_test = test_df[
        TARGET
    ].copy()

    val_amounts = val_df[
        AMOUNT_COLUMN
    ].astype(float)

    test_amounts = test_df[
        AMOUNT_COLUMN
    ].astype(float)

    # ========================================================
    # 6. Load final model
    # ========================================================

    print(
        "\n[6/8] Loading final LightGBM model..."
    )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = lgb.Booster(
        model_file=str(MODEL_PATH)
    )

    print(
        "Final model loaded successfully."
    )

    # --------------------------------------------------------
    # Validation predictions
    # --------------------------------------------------------

    print(
        "\nGenerating validation predictions..."
    )

    val_predictions = model.predict(
        X_val
    )

    validation_auc = roc_auc_score(
        y_val,
        val_predictions
    )

    print(
        f"Validation ROC-AUC: "
        f"{validation_auc:.6f}"
    )

    # --------------------------------------------------------
    # Select threshold using validation
    # --------------------------------------------------------

    print(
        "\nSelecting risk threshold using "
        "VALIDATION ONLY..."
    )

    selected_threshold, threshold_results = (
        choose_validation_threshold(
            y_val,
            val_predictions,
            val_amounts
        )
    )

    print_threshold_table(
        threshold_results
    )

    print(
        "\nSelected operating threshold:"
    )

    print(
        f"{selected_threshold:.2f}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The test set has NOT been used "
        "to select this threshold."
    )

    # ========================================================
    # 7. FINAL TEST EVALUATION
    # ========================================================

    print(
        "\n[7/8] FINAL HELD-OUT TEST EVALUATION..."
    )

    print(
        "\nThe test set is now being evaluated "
        "for the first time."
    )

    test_predictions = model.predict(
        X_test
    )

    test_auc = roc_auc_score(
        y_test,
        test_predictions
    )

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
        test_amounts,
        selected_threshold
    )

    # ========================================================
    # 8. Risk Manager results
    # ========================================================

    print(
        "\n" + "=" * 75
    )

    print(
        "FINAL AI RISK MANAGER RESULTS"
    )

    print(
        "=" * 75
    )

    print(
        f"\nHeld-out Test ROC-AUC:"
        f" {test_auc:.6f}"
    )

    print(
        f"Operating threshold:"
        f" {selected_threshold:.2f}"
    )

    print(
        f"\nPrecision:"
        f" {test_metrics['precision']:.4f}"
    )

    print(
        f"Recall:"
        f" {test_metrics['recall']:.4f}"
    )

    print(
        f"False Positive Rate:"
        f" {test_metrics['false_positive_rate']:.4f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        f"True Positives:  "
        f"{test_metrics['true_positives']:,}"
    )

    print(
        f"False Positives: "
        f"{test_metrics['false_positives']:,}"
    )

    print(
        f"True Negatives:  "
        f"{test_metrics['true_negatives']:,}"
    )

    print(
        f"False Negatives: "
        f"{test_metrics['false_negatives']:,}"
    )

    print(
        "\nFinancial impact:"
    )

    print(
        f"False-positive cost:"
        f" ₹{test_metrics['false_positive_cost']:,.2f}"
    )

    print(
        f"Fraud amount missed:"
        f" ₹{test_metrics['fraud_amount_missed']:,.2f}"
    )

    print(
        f"Total amount flagged:"
        f" ₹{test_metrics['total_flagged_amount']:,.2f}"
    )

    # --------------------------------------------------------
    # Risk categories
    # --------------------------------------------------------

    low_threshold = selected_threshold * 0.5

    high_threshold = selected_threshold

    def risk_level(probability):

        if probability < low_threshold:

            return "LOW"

        elif probability < high_threshold:

            return "MEDIUM"

        else:

            return "HIGH"

    def recommended_action(probability):

        if probability < low_threshold:

            return "APPROVE"

        elif probability < high_threshold:

            return "VERIFY"

        else:

            return "BLOCK"

    risk_levels = [
        risk_level(p)
        for p in test_predictions
    ]

    actions = [
        recommended_action(p)
        for p in test_predictions
    ]

    # --------------------------------------------------------
    # Save final test predictions
    # --------------------------------------------------------

    print(
        "\nSaving final test predictions..."
    )

    results_df = pd.DataFrame({

        ID_COLUMN:
            test_df[ID_COLUMN].values,

        TARGET:
            y_test.values,

        "fraud_probability":
            test_predictions,

        "risk_level":
            risk_levels,

        "recommended_action":
            actions,

        AMOUNT_COLUMN:
            test_amounts.values,
    })

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    print(
        f"Predictions saved to:"
        f"\n{RESULTS_PATH}"
    )

    # --------------------------------------------------------
    # Risk distribution
    # --------------------------------------------------------

    print(
        "\nRisk distribution:"
    )

    print(
        results_df[
            "risk_level"
        ].value_counts()
    )

    print(
        "\nRecommended actions:"
    )

    print(
        results_df[
            "recommended_action"
        ].value_counts()
    )

    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n" + "=" * 75
    )

    print(
        "FINAL FineX PERFORMANCE SUMMARY"
    )

    print(
        "=" * 75
    )

    print(
        f"\nDevelopment Validation ROC-AUC:"
        f" {validation_auc:.6f}"
    )

    print(
        f"Held-out Test ROC-AUC:"
        f"        {test_auc:.6f}"
    )

    print(
        f"Precision:"
        f"                    {test_metrics['precision']:.4f}"
    )

    print(
        f"Recall:"
        f"                       {test_metrics['recall']:.4f}"
    )

    print(
        f"False Positive Rate:"
        f"          {test_metrics['false_positive_rate']:.4f}"
    )

    print(
        f"Operating Threshold:"
        f"          {selected_threshold:.2f}"
    )

    print(
        f"False-positive cost:"
        f"          ₹{test_metrics['false_positive_cost']:,.2f}"
    )

    print(
        f"Fraud amount missed:"
        f"          ₹{test_metrics['fraud_amount_missed']:,.2f}"
    )

    print(
        "\n" + "=" * 75
    )

    print(
        "AI RISK MANAGER EVALUATION COMPLETE"
    )

    print(
        "=" * 75
    )

    print(
        "\nTEST SET STATUS:"
    )

    print(
        "EVALUATED ONCE AFTER THRESHOLD SELECTION"
    )


if __name__ == "__main__":
    main()