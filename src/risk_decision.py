import sys
from pathlib import Path
from urllib.request import Request, urlopen
import shutil

import pandas as pd
import lightgbm as lgb


# ============================================================
# FineX — AI Risk Decision Engine
#
# DEPLOYMENT ARCHITECTURE
# ----------------------
#
# Large inference artifacts are stored on Hugging Face:
#
#   Hugging Face Dataset:
#   arneshbera/FineX-storage
#
#   features_base.csv
#   lightgbm_final.txt
#
# The Streamlit application does NOT require these large files
# to be committed into GitHub.
#
# The model is downloaded once and cached locally.
#
# The feature dataset is read in chunks so that the complete
# 763 MB CSV does not have to be loaded into RAM.
#
#
# DECISION POLICY
# ---------------
#
# Operating threshold:
#
#   probability >= operating threshold
#       -> HIGH
#       -> BLOCK
#
# Verification threshold:
#
#   operating threshold * 0.50
#
# Therefore:
#
#   probability < verify threshold
#       -> LOW
#       -> APPROVE
#
#   verify threshold <= probability < operating threshold
#       -> MEDIUM
#       -> VERIFY
#
#   probability >= operating threshold
#       -> HIGH
#       -> BLOCK
#
#
# MODEL
# -----
#
# Final LightGBM model:
#
#   448 total features
#   31 categorical feature definitions
#
# The categorical schema is recovered from the saved Booster.
#
# IMPORTANT
# ---------
#
# The inference dataframe must preserve the exact feature schema
# used when the final model was trained.
# ============================================================


# ============================================================
# HUGGING FACE CONFIGURATION
# ============================================================

HF_BASE_URL = (
    "https://huggingface.co/datasets/"
    "arneshbera/FineX-storage/resolve/main"
)

HF_FEATURES_URL = (
    f"{HF_BASE_URL}/features_base.csv"
)

HF_MODEL_URL = (
    f"{HF_BASE_URL}/lightgbm_final.txt"
)


# ============================================================
# LOCAL PROJECT PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

LOCAL_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features_base.csv"
)

LOCAL_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "lightgbm_final.txt"
)


# ============================================================
# STREAMLIT / CLOUD CACHE DIRECTORY
# ============================================================
#
# Streamlit Cloud provides writable temporary storage.
#
# The LightGBM model is only ~5 MB, so keeping a cached local
# copy avoids downloading it for every transaction analysis.
#
# The feature CSV is intentionally NOT permanently copied here.
# It is streamed/read in chunks from Hugging Face.
# ============================================================

CACHE_DIR = (
    Path("/tmp")
    / "finex_cache"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


CACHED_MODEL_PATH = (
    CACHE_DIR
    / "lightgbm_final.txt"
)


# ============================================================
# DYNAMIC DECISION POLICY
# ============================================================

DEFAULT_OPERATING_THRESHOLD = 0.50

VERIFY_THRESHOLD_RATIO = 0.50

TOP_EXPLANATIONS = 5


# ============================================================
# FEATURE CSV CHUNK SIZE
# ============================================================
#
# The original features_base.csv is large.
#
# Reading the entire file with:
#
#     pd.read_csv(...)
#
# can consume several GB of RAM after pandas expands the CSV.
#
# Instead we read manageable chunks and search for the requested
# TransactionID.
# ============================================================

CSV_CHUNK_SIZE = 25_000


# ============================================================
# DOWNLOAD HELPER
# ============================================================

def download_file(
    url,
    destination,
):
    """
    Download a remote file to a local destination.

    Uses urllib from Python's standard library so this module
    does not require another external dependency.

    The Hugging Face resolve URL automatically follows the
    repository's file redirect.
    """

    destination = Path(
        destination
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_destination = (
        destination.with_suffix(
            destination.suffix + ".download"
        )
    )

    request = Request(
        url,
        headers={
            "User-Agent": "FineX/1.0"
        },
    )

    try:

        with urlopen(
            request,
            timeout=120,
        ) as response:

            with open(
                temporary_destination,
                "wb",
            ) as output_file:

                shutil.copyfileobj(
                    response,
                    output_file,
                    length=1024 * 1024,
                )

        temporary_destination.replace(
            destination
        )

    except Exception:

        if temporary_destination.exists():

            temporary_destination.unlink()

        raise


# ============================================================
# RESOLVE MODEL PATH
# ============================================================

def resolve_model_path():
    """
    Resolve the final LightGBM model.

    Priority:

        1. Cached Hugging Face download
        2. Local project model
        3. Fresh Hugging Face download
    """

    # --------------------------------------------------------
    # Cached deployment copy
    # --------------------------------------------------------

    if CACHED_MODEL_PATH.exists():

        if (
            CACHED_MODEL_PATH.stat().st_size
            > 0
        ):

            return CACHED_MODEL_PATH


    # --------------------------------------------------------
    # Local development model
    # --------------------------------------------------------

    if LOCAL_MODEL_PATH.exists():

        return LOCAL_MODEL_PATH


    # --------------------------------------------------------
    # Hugging Face model
    # --------------------------------------------------------

    try:

        download_file(
            HF_MODEL_URL,
            CACHED_MODEL_PATH,
        )

    except Exception as error:

        raise FileNotFoundError(
            "\nFinal LightGBM model could not be loaded.\n\n"
            f"Local path:\n"
            f"{LOCAL_MODEL_PATH}\n\n"
            f"Hugging Face URL:\n"
            f"{HF_MODEL_URL}\n\n"
            f"Download error:\n"
            f"{error}"
        ) from error


    if not CACHED_MODEL_PATH.exists():

        raise FileNotFoundError(
            "LightGBM model download completed "
            "but the cached file does not exist."
        )


    if CACHED_MODEL_PATH.stat().st_size == 0:

        raise ValueError(
            "Downloaded LightGBM model is empty."
        )


    return CACHED_MODEL_PATH


# ============================================================
# LOAD MODEL
# ============================================================

_MODEL_CACHE = None


def load_model():
    """
    Load the final LightGBM model.

    The Booster is cached in memory so subsequent transaction
    analyses do not repeatedly parse the model file.
    """

    global _MODEL_CACHE


    if _MODEL_CACHE is not None:

        return _MODEL_CACHE


    model_path = resolve_model_path()


    print(
        "\nLoading final LightGBM model..."
    )

    model = lgb.Booster(
        model_file=str(model_path)
    )


    print(
        f"Model loaded successfully "
        f"({model.num_feature()} features)."
    )


    _MODEL_CACHE = model

    return model


# ============================================================
# GET CATEGORICAL FEATURE NAMES
# ============================================================

def get_categorical_feature_names(
    model,
):
    """
    Recover categorical feature names from the saved
    LightGBM model.

    LightGBM's dumped feature information contains a non-empty
    'values' field for categorical features.

    This avoids relying on pandas dtype inference.
    """

    dumped_model = (
        model.dump_model()
    )


    feature_infos = (
        dumped_model.get(
            "feature_infos",
            {},
        )
    )


    categorical_features = []


    for feature_name, info in (
        feature_infos.items()
    ):

        values = info.get(
            "values",
            [],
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
    model,
):
    """
    Prepare one transaction using the exact feature schema
    expected by the saved LightGBM model.
    """

    print(
        "\nPreparing features for final model..."
    )


    # --------------------------------------------------------
    # Model feature schema
    # --------------------------------------------------------

    model_features = (
        model.feature_name()
    )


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
        if feature
        not in transaction_df.columns
    ]


    if missing_features:

        print(
            "\nMissing model features:"
        )


        for feature in (
            missing_features[:30]
        ):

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
        None,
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
    # Reconstruct exact pandas categories
    # --------------------------------------------------------

    print(
        "\nReconstructing categorical schema..."
    )


    for feature_name, categories in zip(
        categorical_features,
        pandas_categories,
    ):

        if feature_name not in X.columns:

            raise ValueError(
                f"Categorical feature "
                f"'{feature_name}' not found "
                "in inference dataframe."
            )


        source = X[
            feature_name
        ]


        if len(categories) == 0:

            X[
                feature_name
            ] = source.astype(
                "category"
            )

            continue


        # ----------------------------------------------------
        # Determine whether stored categories are strings
        # ----------------------------------------------------

        category_is_string = all(
            isinstance(
                category,
                str,
            )
            for category in categories
        )


        if category_is_string:

            source = source.astype(
                "string"
            )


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

        if feature_name in (
            categorical_features
        ):

            continue


        # Boolean -> integer
        if X[
            feature_name
        ].dtype == "bool":

            X[
                feature_name
            ] = X[
                feature_name
            ].astype(
                "int8"
            )


        # Defensive conversion for object/string columns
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
                errors="coerce",
            )


    # --------------------------------------------------------
    # Final schema verification
    # --------------------------------------------------------

    if list(
        X.columns
    ) != list(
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
            pd.CategoricalDtype,
        )
    ]


    print(
        f"Categorical columns reconstructed: "
        f"{len(actual_categorical)}"
    )


    if len(
        actual_categorical
    ) != len(
        categorical_features
    ):

        raise ValueError(
            "\nCategorical reconstruction failed.\n"
            f"Expected: "
            f"{len(categorical_features)}\n"
            f"Actual: "
            f"{len(actual_categorical)}"
        )


    print(
        "\nFeature schema successfully reconstructed."
    )


    return X


# ============================================================
# FIND TRANSACTION IN LOCAL CSV
# ============================================================

def find_transaction_in_dataframe(
    dataframe,
    transaction_id,
):
    """
    Find the requested transaction inside one CSV chunk.
    """

    if "TransactionID" not in dataframe.columns:

        raise ValueError(
            "TransactionID column not found "
            "in the feature dataset."
        )


    transaction_ids = pd.to_numeric(
        dataframe["TransactionID"],
        errors="coerce",
    )


    matches = (
        transaction_ids
        == transaction_id
    )


    return dataframe.loc[
        matches
    ].copy()


# ============================================================
# FIND TRANSACTION FROM HUGGING FACE CSV
# ============================================================

def find_transaction_from_huggingface(
    transaction_id,
    model,
):
    """
    Search features_base.csv hosted on Hugging Face.

    IMPORTANT:
    The complete 763 MB CSV is NOT loaded into memory.

    Instead:

        1. Read the model's exact 448 feature names.
        2. Add TransactionID.
        3. Read the CSV in chunks.
        4. Search each chunk.
        5. Stop immediately when the transaction is found.

    This is substantially safer for Streamlit Cloud memory.
    """

    model_features = (
        model.feature_name()
    )


    # --------------------------------------------------------
    # Only load columns required for inference.
    # --------------------------------------------------------

    required_columns = list(
        dict.fromkeys(
            [
                "TransactionID",
                *model_features,
            ]
        )
    )


    print(
        "\nSearching Hugging Face feature dataset..."
    )


    print(
        f"Reading {len(required_columns)} "
        f"required columns in chunks."
    )


    try:

        reader = pd.read_csv(
            HF_FEATURES_URL,
            usecols=required_columns,
            chunksize=CSV_CHUNK_SIZE,
            low_memory=False,
        )

    except ValueError as error:

        # This normally means the CSV does not contain one
        # or more expected model features.

        raise ValueError(
            "\nThe Hugging Face feature dataset does not "
            "match the saved model schema.\n\n"
            f"Expected model features: "
            f"{len(model_features)}\n\n"
            f"CSV loading error:\n{error}"
        ) from error


    rows_scanned = 0


    try:

        for chunk_number, chunk in enumerate(
            reader,
            start=1,
        ):

            rows_scanned += len(
                chunk
            )


            print(
                f"Scanning feature chunk "
                f"{chunk_number} "
                f"({rows_scanned:,} rows scanned)..."
            )


            matches = (
                find_transaction_in_dataframe(
                    chunk,
                    transaction_id,
                )
            )


            if not matches.empty:

                if len(matches) > 1:

                    raise ValueError(
                        f"\nMultiple rows found for "
                        f"TransactionID "
                        f"{transaction_id}."
                    )


                print(
                    f"Transaction "
                    f"{transaction_id} found."
                )


                return matches


    except Exception:

        raise


    raise ValueError(
        f"\nTransactionID "
        f"{transaction_id} "
        "was not found in features_base.csv."
    )


# ============================================================
# LOAD LOCAL FEATURE DATASET
# ============================================================

def find_transaction_from_local_file(
    transaction_id,
    model,
):
    """
    Local-development fallback.

    The local CSV is also read in chunks to avoid unnecessarily
    loading the entire feature dataset into RAM.
    """

    if not LOCAL_DATA_PATH.exists():

        return None


    model_features = (
        model.feature_name()
    )


    required_columns = list(
        dict.fromkeys(
            [
                "TransactionID",
                *model_features,
            ]
        )
    )


    print(
        "\nSearching local feature dataset..."
    )


    try:

        reader = pd.read_csv(
            LOCAL_DATA_PATH,
            usecols=required_columns,
            chunksize=CSV_CHUNK_SIZE,
            low_memory=False,
        )

    except ValueError as error:

        raise ValueError(
            "\nLocal feature dataset does not match "
            "the saved model schema.\n\n"
            f"{error}"
        ) from error


    for chunk in reader:

        matches = (
            find_transaction_in_dataframe(
                chunk,
                transaction_id,
            )
        )


        if not matches.empty:

            if len(matches) > 1:

                raise ValueError(
                    f"\nMultiple rows found for "
                    f"TransactionID "
                    f"{transaction_id}."
                )


            print(
                f"Transaction "
                f"{transaction_id} found."
            )


            return matches


    return None


# ============================================================
# FIND TRANSACTION
# ============================================================

def load_transaction(
    transaction_id,
    model,
):
    """
    Find a transaction using:

        1. Local project dataset if available
        2. Hugging Face dataset otherwise

    This makes the same module work both locally and on
    Streamlit Cloud.
    """

    # --------------------------------------------------------
    # Local development
    # --------------------------------------------------------

    if LOCAL_DATA_PATH.exists():

        transaction = (
            find_transaction_from_local_file(
                transaction_id,
                model,
            )
        )


        if transaction is not None:

            return transaction


    # --------------------------------------------------------
    # Streamlit Cloud / Hugging Face
    # --------------------------------------------------------

    return (
        find_transaction_from_huggingface(
            transaction_id,
            model,
        )
    )


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(
    probability,
    operating_threshold=(
        DEFAULT_OPERATING_THRESHOLD
    ),
):
    """
    Convert fraud probability into a risk level.
    """

    if not (
        0.01
        <= operating_threshold
        <= 0.99
    ):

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
    operating_threshold=(
        DEFAULT_OPERATING_THRESHOLD
    ),
):
    """
    Convert fraud probability into a business action.
    """

    if not (
        0.01
        <= operating_threshold
        <= 0.99
    ):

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
    top_n=TOP_EXPLANATIONS,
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
        pushes fraud risk upward.

    Negative contribution:
        pushes fraud risk downward.
    """

    contributions = model.predict(
        X,
        pred_contrib=True,
    )


    # Single transaction
    contributions = (
        contributions[0]
    )


    feature_names = (
        model.feature_name()
    )


    # Last value is the bias/intercept.
    feature_contributions = (
        contributions[:-1]
    )


    explanation_df = pd.DataFrame(
        {
            "feature":
                feature_names,

            "contribution":
                feature_contributions,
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
            ascending=False,
        )
        .head(
            top_n
        )
    )


    explanations = []


    for _, row in (
        explanation_df.iterrows()
    ):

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
                    direction,
            }
        )


    return explanations


# ============================================================
# ANALYZE TRANSACTION
# ============================================================

def analyze_transaction(
    transaction_id,
    operating_threshold=(
        DEFAULT_OPERATING_THRESHOLD
    ),
):
    """
    Complete FineX transaction analysis pipeline.

    Returns:

        transaction_id
        fraud_probability
        operating_threshold
        verify_threshold
        risk_level
        recommended_action
        explanations
    """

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
    # Validate transaction ID
    # --------------------------------------------------------

    try:

        transaction_id = int(
            transaction_id
        )

    except (
        TypeError,
        ValueError,
    ):

        raise ValueError(
            "TransactionID must be an integer."
        )


    if transaction_id < 0:

        raise ValueError(
            "TransactionID must be a non-negative integer."
        )


    # --------------------------------------------------------
    # Validate operating threshold
    # --------------------------------------------------------

    if not (
        0.01
        <= operating_threshold
        <= 0.99
    ):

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
    # Load requested transaction
    # --------------------------------------------------------

    transaction = load_transaction(
        transaction_id,
        model,
    )


    if transaction is None:

        raise ValueError(
            f"\nTransactionID "
            f"{transaction_id} "
            "could not be loaded."
        )


    if transaction.empty:

        raise ValueError(
            f"\nTransactionID "
            f"{transaction_id} "
            "was not found."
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
        model,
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


    probability = min(
        max(
            probability,
            0.0,
        ),
        1.0,
    )


    # --------------------------------------------------------
    # Decision layer
    # --------------------------------------------------------

    risk_level = get_risk_level(
        probability,
        operating_threshold,
    )


    action = get_action(
        probability,
        operating_threshold,
    )


    # --------------------------------------------------------
    # Explainability
    # --------------------------------------------------------

    explanations = (
        generate_explanation(
            model,
            X,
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
        f"\nTransaction ID:        "
        f"{transaction_id}"
    )


    print(
        f"Fraud Probability:     "
        f"{probability * 100:.2f}%"
    )


    print(
        f"Verification Threshold:"
        f" {verify_threshold:.2f}"
    )


    print(
        f"Operating Threshold:   "
        f"{operating_threshold:.2f}"
    )


    print(
        f"Risk Level:            "
        f"{risk_level}"
    )


    print(
        f"Recommended Action:    "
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
            start=1,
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
            explanations,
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


    analyze_transaction(
        transaction_id,
        operating_threshold=(
            DEFAULT_OPERATING_THRESHOLD
        ),
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()