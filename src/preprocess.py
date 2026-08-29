from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "house_prices.csv"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TARGET = "SalePrice"

ID_COLUMN = "Id"


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():
    """
    Load the raw house-price dataset.

    Returns:
        pd.DataFrame: Raw dataset.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return df


# ============================================================
# 4. PREPARE FEATURES AND TARGET
# ============================================================

def prepare_data(df):
    """
    Separate features (X) and target (y).

    The ID column is removed because it is only
    an identifier and does not represent a useful
    predictive feature.

    Returns:
        X: Feature DataFrame.
        y: Target Series.
    """

    # Remove rows where target is missing
    df = df.dropna(
        subset=[TARGET]
    )

    # Separate features
    X = df.drop(
        columns=[TARGET]
    )

    # Separate target
    y = df[TARGET]

    # Remove ID column
    if ID_COLUMN in X.columns:
        X = X.drop(
            columns=[ID_COLUMN]
        )

    return X, y


# ============================================================
# 5. GET NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

def get_feature_types(X):
    """
    Identify numerical and categorical features.

    Returns:
        numerical_features: List of numerical columns.
        categorical_features: List of categorical columns.
    """

    numerical_features = (
        X.select_dtypes(
            include=["int64", "float64"]
        ).columns.tolist()
    )

    categorical_features = (
        X.select_dtypes(
            include=["object"]
        ).columns.tolist()
    )

    return (
        numerical_features,
        categorical_features,
    )


# ============================================================
# 6. NUMERICAL PIPELINE
# ============================================================

def create_numerical_pipeline():
    """
    Create preprocessing pipeline for numerical features.

    Steps:
        1. Fill missing values using median.
        2. Standardize numerical features.
    """

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            ),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    return numerical_pipeline


# ============================================================
# 7. CATEGORICAL PIPELINE
# ============================================================

def create_categorical_pipeline():
    """
    Create preprocessing pipeline for categorical features.

    Steps:
        1. Fill missing values using most frequent value.
        2. Convert categories into numerical values
           using One-Hot Encoding.
    """

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
        ),
    ])

    return categorical_pipeline


# ============================================================
# 8. CREATE COMPLETE PREPROCESSOR
# ============================================================

def create_preprocessor(
    numerical_features,
    categorical_features,
):
    """
    Combine numerical and categorical pipelines.

    Returns:
        ColumnTransformer: Complete preprocessing object.
    """

    numerical_pipeline = (
        create_numerical_pipeline()
    )

    categorical_pipeline = (
        create_categorical_pipeline()
    )

    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numerical_features,
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features,
        ),
    ])

    return preprocessor


# ============================================================
# 9. CREATE PREPROCESSOR FROM DATA
# ============================================================

def build_preprocessor(X):
    """
    Automatically identify feature types and create
    the complete preprocessing object.

    Returns:
        ColumnTransformer: Ready-to-use preprocessor.
    """

    (
        numerical_features,
        categorical_features,
    ) = get_feature_types(X)

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    return preprocessor


# ============================================================
# 10. MAIN
# ============================================================

if __name__ == "__main__":

    # Load dataset
    df = load_data()

    print(
        "Dataset loaded successfully."
    )

    print(
        f"Dataset shape: {df.shape}"
    )

    # Prepare X and y
    X, y = prepare_data(df)

    print(
        f"\nFeature shape: {X.shape}"
    )

    print(
        f"Target shape: {y.shape}"
    )

    # Identify feature types
    (
        numerical_features,
        categorical_features,
    ) = get_feature_types(X)

    print(
        "\nNumerical features:"
    )

    print(
        numerical_features
    )

    print(
        f"\nTotal numerical features: "
        f"{len(numerical_features)}"
    )

    print(
        "\nCategorical features:"
    )

    print(
        categorical_features
    )

    print(
        f"\nTotal categorical features: "
        f"{len(categorical_features)}"
    )

    # Create preprocessor
    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    print(
        "\nPreprocessor created successfully."
    )

    print(
        "\nPipeline structure:"
    )

    print(
        preprocessor
    )
