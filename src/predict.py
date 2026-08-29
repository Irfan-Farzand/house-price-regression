from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# 1. PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_house_price_model.pkl"
)


# ============================================================
# 2. LOAD MODEL
# ============================================================

def load_model():
    """
    Load the trained machine learning pipeline.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. "
            "Train the model first."
        )

    model = joblib.load(
        MODEL_PATH
    )

    return model


# ============================================================
# 3. CREATE NEW HOUSE DATA
# ============================================================

def create_house_data():
    """
    Create one new house for prediction.

    These features must match the features
    used during model training.
    """

    house = pd.DataFrame({
        # ----------------------------------------------------
        # Numerical Features
        # ----------------------------------------------------

        "OverallQual": [7],
        "OverallCond": [5],
        "MSSubClass": [60],

        "GrLivArea": [1800],

        "GarageCars": [2],
        "GarageArea": [500],

        "TotalBsmtSF": [1000],

        "1stFlrSF": [1000],
        "2ndFlrSF": [800],

        "TotRmsAbvGrd": [7],

        "FullBath": [2],
        "HalfBath": [1],

        "BedroomAbvGr": [3],
        "KitchenAbvGr": [1],

        "Fireplaces": [1],

        "WoodDeckSF": [100],
        "OpenPorchSF": [50],

        "LotArea": [9000],
        "LotFrontage": [70],

        "YearBuilt": [2005],
        "YearRemodAdd": [2005],

        "GarageYrBlt": [2005],

        "BsmtFinSF1": [500],
        "BsmtFinSF2": [0],
        "BsmtUnfSF": [500],
        "MasVnrArea": [100],
        "LowQualFinSF": [0],
        "BsmtFullBath": [1],
        "BsmtHalfBath": [0],
        "EnclosedPorch": [0],
        "3SsnPorch": [0],
        "ScreenPorch": [0],
        "PoolArea": [0],
        "MiscVal": [0],
        "MoSold": [6],
        "YrSold": [2010],

        # ----------------------------------------------------
        # Categorical Features
        # ----------------------------------------------------

        "MSZoning": ["RL"],
        "Street": ["Pave"],
        "Alley": [float("nan")],
        "LotShape": ["Reg"],
        "LandContour": ["Lvl"],
        "Utilities": ["AllPub"],
        "LotConfig": ["Inside"],
        "LandSlope": ["Gtl"],

        "Neighborhood": ["CollgCr"],

        "Condition1": ["Norm"],
        "Condition2": ["Norm"],
        "BldgType": ["1Fam"],
        "HouseStyle": ["2Story"],

        "RoofStyle": ["Gable"],
        "RoofMatl": ["CompShg"],

        "Exterior1st": ["VinylSd"],
        "Exterior2nd": ["VinylSd"],

        "MasVnrType": ["BrkFace"],

        "ExterQual": ["Gd"],
        "ExterCond": ["TA"],

        "Foundation": ["PConc"],

        "BsmtQual": ["Gd"],
        "BsmtCond": ["TA"],
        "BsmtExposure": ["No"],

        "BsmtFinType1": ["GLQ"],
        "BsmtFinType2": ["Unf"],

        "Heating": ["GasA"],
        "HeatingQC": ["Ex"],

        "CentralAir": ["Y"],

        "Electrical": ["SBrkr"],

        "KitchenQual": ["Gd"],

        "Functional": ["Typ"],

        "FireplaceQu": ["Gd"],

        "GarageType": ["Attchd"],
        "GarageFinish": ["RFn"],
        "GarageQual": ["TA"],
        "GarageCond": ["TA"],

        "PavedDrive": ["Y"],

        "PoolQC": [float("nan")],
        "Fence": [float("nan")],
        "MiscFeature": [float("nan")],

        "SaleType": ["WD"],
        "SaleCondition": ["Normal"],
    })

    return house


# ============================================================
# 4. CHECK INPUT FEATURES
# ============================================================

def validate_input(
    model,
    house,
):
    """
    Check whether the input contains
    all features expected by the model.
    """

    if not hasattr(
        model,
        "feature_names_in_",
    ):
        raise ValueError(
            "Model does not contain feature names."
        )

    expected_features = list(
        model.feature_names_in_
    )

    provided_features = list(
        house.columns
    )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in provided_features
    ]

    extra_features = [
        feature
        for feature in provided_features
        if feature not in expected_features
    ]

    if missing_features:
        raise ValueError(
            "\nMissing features:\n"
            + "\n".join(
                f"- {feature}"
                for feature in missing_features
            )
        )

    if extra_features:
        print(
            "\nWarning: Extra features ignored:"
        )

        for feature in extra_features:
            print(
                f"- {feature}"
            )

    # Keep exactly the training features
    # in exactly the same order.

    house = house[
        expected_features
    ]

    return house


# ============================================================
# 5. PREDICT PRICE
# ============================================================

def predict_price(
    model,
    house,
):
    """
    Generate house price prediction.
    """

    house = validate_input(
        model,
        house,
    )

    prediction = model.predict(
        house
    )

    return prediction[0]


# ============================================================
# 6. MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    print(
        "Model loaded successfully."
    )

    # --------------------------------------------------------
    # Create new house
    # --------------------------------------------------------

    house = create_house_data()

    print(
        "New house data created."
    )

    # --------------------------------------------------------
    # Show input
    # --------------------------------------------------------

    print(
        "\n========== INPUT HOUSE =========="
    )

    print(
        house.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    price = predict_price(
        model,
        house,
    )

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    print(
        "\n========== HOUSE PRICE PREDICTION =========="
    )

    print(
        f"Predicted Price: "
        f"${price:,.2f}"
    )


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
