import pandas as pd
import lightgbm as lgb

from pathlib import Path


# ============================================================
# FineX — AI Risk Decision Engine
#
# PURPOSE
# -------
# Convert the final LightGBM fraud prediction into:
#
#   1. Fraud probability
#   2. Risk level
#   3. Recommended action
#   4. Explainable feature contributions
#
# DYNAMIC DECISION POLICY
# -----------------------
# The operating threshold can be supplied by the application.
#
# Example:
#
#   Operating threshold = 0.50
#   Verify threshold    = 0.25
#   Block threshold     = 0.50
#
# Therefore:
#
#   LOW    -> probability < 0.25
#   MEDIUM -> 0.25 <= probability < 0.50
#   HIGH   -> probability >= 0.50
#
# The verification threshold is always 50% of the selected
# operating/block threshold.
#
# This allows the Policy Simulator and Transaction Analyzer
# to use the SAME decision policy.
#
# IMPORTANT
# ---------
# The inference dataframe must use the exact feature schema
# used when training the final LightGBM model.
#
# The saved LightGBM model contains:
#
#   448 total features
#   31 categorical feature definitions
#
# We reconstruct the categorical schema directly from the
# saved Booster rather than guessing it from CSV dtypes.
# ============================================================


# ============================================================
# PATHS
# ============================================================

DATA_PATH = Path(
    "data/processed/features_base.csv"
)

MODEL_PATH = Path(
    "models/lightgbm_final.txt"
)


# ============================================================
# DYNAMIC DECISION POLICY
# ============================================================

# Default operating/block threshold.
#
# This is used when the application does not explicitly
# provide another threshold.
DEFAULT_OPERATING_THRESHOLD = 0.50


# Verification threshold is 50% of the operating threshold.
#
# Example:
#
# Operating threshold = 0.60
# Verification threshold = 0.30
#
# Operating threshold = 0.40
# Verification threshold = 0.20
VERIFY_THRESHOLD_RATIO = 0.50


# Number of strongest model contributions to display
TOP_EXPLANATIONS = 5


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "\nFinal LightGBM model not found:\n"
            f"{MODEL_PATH}\n\n"
            "Run train_final_model.py first."
        )

    print(
        "\nLoading final LightGBM model..."
    )

    model = lgb.Booster(
        model_file=str(MODEL_PATH)
    )

    print(
        f"Model loaded successfully "
        f"({model.num_feature()} features)."
    )

    return model


# ============================================================
# GET CATEGORICAL FEATURE NAMES
# ============================================================

def get_categorical_feature_names(model):

    """
    Recover categorical feature names from the saved
    LightGBM model.

    LightGBM's dumped feature information contains a
    non-empty 'values' field for categorical features.

    This avoids relying on pandas dtype inference during
    inference.
    """

    dumped_model = model.dump_model()

    feature_infos = dumped_model.get(
        "feature_infos",
        {}
    )

    categorical_features = []

    for feature_name, info in feature_infos.items():

        values = info.get(
            "values",
            []
        )

        if values:

            categorical_features.append(
                feature_name
            )

    return categorical_features


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(
    transaction_df,
    model
):

    print(
        "\nPreparing features for final model..."
    )

    # --------------------------------------------------------
    # Model feature schema
    # --------------------------------------------------------

    model_features = model.feature_name()

    print(
        f"Model expects features: "
        f"{len(model_features)}"
    )

    # --------------------------------------------------------
    # Verify all model features exist
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in model_features
        if feature not in transaction_df.columns
    ]

    if missing_features:

        print(
            "\nMissing model features:"
        )

        for feature in missing_features[:30]:

            print(
                f"  - {feature}"
            )

        raise ValueError(
            "\nInference dataset is missing "
            f"{len(missing_features)} model features."
        )

    # --------------------------------------------------------
    # Select EXACT model feature order
    # --------------------------------------------------------

    X = transaction_df[
        model_features
    ].copy()

    # --------------------------------------------------------
    # Recover categorical feature names
    # --------------------------------------------------------

    categorical_features = (
        get_categorical_feature_names(
            model
        )
    )

    print(
        f"Categorical features recovered: "
        f"{len(categorical_features)}"
    )

    # --------------------------------------------------------
    # Recover pandas categorical definitions
    # --------------------------------------------------------

    pandas_categories = getattr(
        model,
        "pandas_categorical",
        None
    )

    if pandas_categories is None:

        raise ValueError(
            "The saved LightGBM model does not contain "
            "pandas categorical definitions."
        )

    print(
        f"Stored categorical definitions: "
        f"{len(pandas_categories)}"
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if len(categorical_features) != len(
        pandas_categories
    ):

        raise ValueError(
            "\nCategorical schema mismatch.\n"
            f"Categorical feature names: "
            f"{len(categorical_features)}\n"
            f"Stored category definitions: "
            f"{len(pandas_categories)}"
        )

    # --------------------------------------------------------
    # Reconstruct EXACT pandas category schema
    #
    # pandas_categorical preserves the category values
    # used during model training.
    #
    # We assign those categories directly to the matching
    # feature names in the same categorical-feature order.
    # --------------------------------------------------------

    print(
        "\nReconstructing categorical schema..."
    )

    for feature_name, categories in zip(
        categorical_features,
        pandas_categories
    ):

        if feature_name not in X.columns:

            raise ValueError(
                f"Categorical feature "
                f"'{feature_name}' not found "
                "in inference dataframe."
            )

        # Convert source values to string only if the
        # stored categories are strings.
        #
        # Otherwise preserve their native values.
        source = X[
            feature_name
        ]

        if len(categories) == 0:

            X[
                feature_name
            ] = source.astype("category")

            continue

        # ----------------------------------------------------
        # Determine whether stored categories are strings
        # ----------------------------------------------------

        category_is_string = all(
            isinstance(category, str)
            for category in categories
        )

        if category_is_string:

            source = source.astype("string")

            X[
                feature_name
            ] = source.astype(
                pd.CategoricalDtype(
                    categories=categories
                )
            )

        else:

            X[
                feature_name
            ] = source.astype(
                pd.CategoricalDtype(
                    categories=categories
                )
            )

    # --------------------------------------------------------
    # Handle remaining columns
    # --------------------------------------------------------

    for feature_name in X.columns:

        if feature_name in categorical_features:

            continue

        # Boolean -> integer
        if X[
            feature_name
        ].dtype == "bool":

            X[
                feature_name
            ] = X[
                feature_name
            ].astype("int8")

        # Object/string columns that are NOT categorical
        #
        # This should normally not happen because the model
        # schema has already identified its categorical
        # columns. We handle it defensively.
        elif (
            X[
                feature_name
            ].dtype == "object"
            or
            str(
                X[
                    feature_name
                ].dtype
            ) == "string"
        ):

            X[
                feature_name
            ] = pd.to_numeric(
                X[
                    feature_name
                ],
                errors="coerce"
            )

    # --------------------------------------------------------
    # Final schema verification
    # --------------------------------------------------------

    if list(X.columns) != list(
        model_features
    ):

        raise ValueError(
            "\nFeature order mismatch between "
            "inference dataframe and model."
        )

    # --------------------------------------------------------
    # Verify categorical columns
    # --------------------------------------------------------

    actual_categorical = [
        column
        for column in X.columns
        if isinstance(
            X[column].dtype,
            pd.CategoricalDtype
        )
    ]

    print(
        f"Categorical columns reconstructed: "
        f"{len(actual_categorical)}"
    )

    if len(actual_categorical) != len(
        categorical_features
    ):

        raise ValueError(
            "\nCategorical reconstruction failed.\n"
            f"Expected: {len(categorical_features)}\n"
            f"Actual: {len(actual_categorical)}"
        )

    print(
        "\nFeature schema successfully reconstructed."
    )

    return X


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(
    probability,
    operating_threshold=DEFAULT_OPERATING_THRESHOLD
):

    """
    Convert fraud probability into a risk level using
    the currently selected operating policy.

    Policy:

        LOW
            probability < verification threshold

        MEDIUM
            verification threshold <= probability
            < operating threshold

        HIGH
            probability >= operating threshold

    The verification threshold is dynamically calculated
    as 50% of the operating threshold.
    """

    # --------------------------------------------------------
    # Validate threshold
    # --------------------------------------------------------

    if not 0.01 <= operating_threshold <= 0.99:

        raise ValueError(
            "Operating threshold must be between "
            "0.01 and 0.99."
        )

    verify_threshold = (
        operating_threshold
        * VERIFY_THRESHOLD_RATIO
    )

    if probability >= operating_threshold:

        return "HIGH"

    elif probability >= verify_threshold:

        return "MEDIUM"

    else:

        return "LOW"


# ============================================================
# RECOMMENDED ACTION
# ============================================================

def get_action(
    probability,
    operating_threshold=DEFAULT_OPERATING_THRESHOLD
):

    """
    Convert fraud probability into a business action
    using the currently selected operating threshold.

    Policy:

        LOW    -> APPROVE
        MEDIUM -> VERIFY
        HIGH   -> BLOCK
    """

    # --------------------------------------------------------
    # Validate threshold
    # --------------------------------------------------------

    if not 0.01 <= operating_threshold <= 0.99:

        raise ValueError(
            "Operating threshold must be between "
            "0.01 and 0.99."
        )

    verify_threshold = (
        operating_threshold
        * VERIFY_THRESHOLD_RATIO
    )

    if probability >= operating_threshold:

        return "BLOCK"

    elif probability >= verify_threshold:

        return "VERIFY"

    else:

        return "APPROVE"


# ============================================================
# EXPLAIN PREDICTION
# ============================================================

def generate_explanation(
    model,
    X,
    top_n=TOP_EXPLANATIONS
):

    """
    Use LightGBM prediction contributions.

    pred_contrib=True returns:

        feature contribution 1
        feature contribution 2
        ...
        feature contribution N
        bias term

    Positive contribution:
        pushes fraud risk upward

    Negative contribution:
        pushes fraud risk downward
    """

    contributions = model.predict(
        X,
        pred_contrib=True
    )

    # Single transaction
    contributions = contributions[0]

    feature_names = model.feature_name()

    # Last value is the bias/intercept
    feature_contributions = (
        contributions[:-1]
    )

    explanation_df = pd.DataFrame(
        {
            "feature": feature_names,
            "contribution":
                feature_contributions
        }
    )

    explanation_df[
        "absolute_contribution"
    ] = (
        explanation_df[
            "contribution"
        ].abs()
    )

    explanation_df = (
        explanation_df
        .sort_values(
            "absolute_contribution",
            ascending=False
        )
        .head(top_n)
    )

    explanations = []

    for _, row in explanation_df.iterrows():

        contribution = float(
            row["contribution"]
        )

        if contribution > 0:

            direction = (
                "increased fraud risk"
            )

        elif contribution < 0:

            direction = (
                "reduced fraud risk"
            )

        else:

            direction = (
                "had negligible effect"
            )

        explanations.append(
            {
                "feature":
                    row["feature"],

                "contribution":
                    contribution,

                "direction":
                    direction
            }
        )

    return explanations


# ============================================================
# ANALYZE TRANSACTION
# ============================================================

def analyze_transaction(
    transaction_id,
    operating_threshold=DEFAULT_OPERATING_THRESHOLD
):

    print(
        "\n" + "=" * 70
    )

    print(
        "FINEX AI RISK DECISION ENGINE"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Validate dynamic operating threshold
    # --------------------------------------------------------

    if not 0.01 <= operating_threshold <= 0.99:

        raise ValueError(
            "Operating threshold must be between "
            "0.01 and 0.99."
        )

    verify_threshold = (
        operating_threshold
        * VERIFY_THRESHOLD_RATIO
    )

    print(
        f"\nOperating threshold: "
        f"{operating_threshold:.2f}"
    )

    print(
        f"Verification threshold: "
        f"{verify_threshold:.2f}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Load feature dataset
    # --------------------------------------------------------

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            "\nFeature dataset not found:\n"
            f"{DATA_PATH}"
        )

    print(
        "\nLoading transaction features..."
    )

    df = pd.read_csv(
        DATA_PATH
    )

    print(
        f"Feature dataset loaded "
        f"({len(df):,} rows, "
        f"{len(df.columns):,} columns)."
    )

    # --------------------------------------------------------
    # Verify TransactionID
    # --------------------------------------------------------

    if "TransactionID" not in df.columns:

        raise ValueError(
            "TransactionID column not found "
            "in features_base.csv."
        )

    # --------------------------------------------------------
    # Find transaction
    # --------------------------------------------------------

    transaction = df[
        df["TransactionID"]
        == transaction_id
    ].copy()

    if transaction.empty:

        raise ValueError(
            f"\nTransactionID "
            f"{transaction_id} "
            "was not found."
        )

    if len(transaction) > 1:

        raise ValueError(
            f"\nMultiple rows found for "
            f"TransactionID "
            f"{transaction_id}."
        )

    print(
        f"Transaction "
        f"{transaction_id} found."
    )

    # --------------------------------------------------------
    # Prepare exact model input
    # --------------------------------------------------------

    X = prepare_features(
        transaction,
        model
    )

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    print(
        "\nRunning fraud prediction..."
    )

    probability = float(
        model.predict(
            X
        )[0]
    )

    # --------------------------------------------------------
    # Decision layer
    # --------------------------------------------------------

    risk_level = get_risk_level(
        probability,
        operating_threshold
    )

    action = get_action(
        probability,
        operating_threshold
    )

    # --------------------------------------------------------
    # Explanation
    # --------------------------------------------------------

    explanations = (
        generate_explanation(
            model,
            X
        )
    )

    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    print(
        "\n" + "-" * 70
    )

    print(
        "TRANSACTION RISK ASSESSMENT"
    )

    print(
        "-" * 70
    )

    print(
        f"\nTransaction ID:       "
        f"{transaction_id}"
    )

    print(
        f"Fraud Probability:    "
        f"{probability * 100:.2f}%"
    )

    print(
        f"Verification Threshold:"
        f" {verify_threshold:.2f}"
    )

    print(
        f"Operating Threshold:  "
        f"{operating_threshold:.2f}"
    )

    print(
        f"Risk Level:           "
        f"{risk_level}"
    )

    print(
        f"Recommended Action:   "
        f"{action}"
    )

    # ========================================================
    # WHY?
    # ========================================================

    print(
        "\n" + "-" * 70
    )

    print(
        "WHY THIS DECISION?"
    )

    print(
        "-" * 70
    )

    if not explanations:

        print(
            "\nNo feature-level explanation available."
        )

    else:

        for index, explanation in enumerate(
            explanations,
            start=1
        ):

            print(
                f"\n{index}. "
                f"{explanation['feature']}"
            )

            print(
                f"   Contribution: "
                f"{explanation['contribution']:+.6f}"
            )

            print(
                f"   Effect: "
                f"{explanation['direction']}"
            )

    # ========================================================
    # RISK RESPONSE
    # ========================================================

    print(
        "\n" + "-" * 70
    )

    print(
        "RISK RESPONSE"
    )

    print(
        "-" * 70
    )

    if action == "BLOCK":

        print(
            "\nBLOCK transaction."
        )

        print(
            "Reason: Fraud probability "
            "crosses the operating block threshold."
        )

        print(
            "Recommended control: "
            "decline or hold the transaction "
            "for fraud investigation."
        )

    elif action == "VERIFY":

        print(
            "\nVERIFY transaction."
        )

        print(
            "Reason: Transaction shows "
            "meaningful fraud risk but "
            "does not cross the operating block threshold."
        )

        print(
            "Recommended control: "
            "additional authentication "
            "or customer verification."
        )

    else:

        print(
            "\nAPPROVE transaction."
        )

        print(
            "Reason: Fraud probability is "
            "below the verification threshold."
        )

        print(
            "Recommended control: "
            "allow transaction while "
            "continuing normal monitoring."
        )

    # ========================================================
    # FINAL
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "FINEX DECISION COMPLETE"
    )

    print(
        "=" * 70
    )

    return {
        "transaction_id":
            transaction_id,

        "fraud_probability":
            probability,

        "operating_threshold":
            operating_threshold,

        "verify_threshold":
            verify_threshold,

        "risk_level":
            risk_level,

        "recommended_action":
            action,

        "explanations":
            explanations
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\nFineX Transaction Risk Analyzer"
    )

    transaction_id_input = input(
        "\nEnter TransactionID to analyze: "
    ).strip()

    if not transaction_id_input:

        raise ValueError(
            "TransactionID cannot be empty."
        )

    try:

        transaction_id = int(
            transaction_id_input
        )

    except ValueError:

        raise ValueError(
            "TransactionID must be an integer."
        )

    # --------------------------------------------------------
    # CLI uses the default operating threshold.
    #
    # Streamlit can supply its own dynamic threshold.
    # --------------------------------------------------------

    analyze_transaction(
        transaction_id,
        operating_threshold=DEFAULT_OPERATING_THRESHOLD
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()