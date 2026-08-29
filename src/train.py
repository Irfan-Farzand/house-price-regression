from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

if __package__:
    from .preprocess import (
        create_preprocessor,
        get_feature_types,
        load_data,
        prepare_data,
    )
else:
    from preprocess import (
        create_preprocessor,
        get_feature_types,
        load_data,
        prepare_data,
    )


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = (
    MODEL_DIR / "best_house_price_model.pkl"
)


# ============================================================
# 2. CREATE MODELS
# ============================================================

def create_models():
    """
    Create the ML models that we want to compare.
    """

    models = {
        "Linear Regression": LinearRegression(),

        "Ridge": Ridge(
            alpha=1.0
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        ),
    }

    return models


# ============================================================
# 3. CREATE PIPELINE
# ============================================================

def create_model_pipeline(
    preprocessor,
    model,
):
    """
    Combine preprocessing and model
    into one complete pipeline.
    """

    return Pipeline([
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "model",
            model,
        ),
    ])


# ============================================================
# 4. TRAIN AND COMPARE MODELS
# ============================================================

def train_models():

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = load_data()

    print(
        "Dataset loaded successfully."
    )

    print(
        f"Dataset shape: {df.shape}"
    )


    # --------------------------------------------------------
    # Prepare X and y
    # --------------------------------------------------------

    X, y = prepare_data(df)


    # --------------------------------------------------------
    # Feature types
    # --------------------------------------------------------

    (
        numerical_features,
        categorical_features,
    ) = get_feature_types(X)


    # --------------------------------------------------------
    # Train/Test Split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
        )
    )


    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = create_models()


    # Store results
    results = []


    # ========================================================
    # MODEL COMPARISON
    # ========================================================

    print(
        "\n========== MODEL COMPARISON =========="
    )


    for model_name, model in models.items():

        print(
            f"\nTraining: {model_name}"
        )


        # ----------------------------------------------------
        # Create a NEW preprocessor for every model
        # ----------------------------------------------------

        preprocessor = create_preprocessor(
            numerical_features,
            categorical_features,
        )


        # ----------------------------------------------------
        # Create complete pipeline
        # ----------------------------------------------------

        pipeline = create_model_pipeline(
            preprocessor,
            model,
        )


        # ----------------------------------------------------
        # 5-Fold Cross Validation
        # ----------------------------------------------------

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="r2",
            n_jobs=-1,
        )


        mean_cv = cv_scores.mean()

        std_cv = cv_scores.std()


        print(
            f"Mean CV R²: {mean_cv:.4f}"
        )

        print(
            f"CV Std: {std_cv:.4f}"
        )


        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        results.append({
            "Model": model_name,
            "Mean CV R²": mean_cv,
            "CV Std": std_cv,
        })


    # ========================================================
    # RESULTS TABLE
    # ========================================================

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        by="Mean CV R²",
        ascending=False,
    )


    print(
        "\n========== RESULTS =========="
    )

    print(
        results_df.to_string(
            index=False
        )
    )


    # ========================================================
    # SELECT BEST MODEL
    # ========================================================

    best_model_name = (
        results_df.iloc[0]["Model"]
    )

    best_model = models[
        best_model_name
    ]


    print(
        f"\nBest model based on CV: "
        f"{best_model_name}"
    )


    # ========================================================
    # CREATE FINAL PIPELINE
    # ========================================================

    final_preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    final_pipeline = create_model_pipeline(
        final_preprocessor,
        best_model,
    )


    # ========================================================
    # TRAIN FINAL MODEL
    # ========================================================

    print(
        "\n========== FINAL TRAINING =========="
    )

    final_pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "Final model trained."
    )


    # ========================================================
    # FINAL TEST
    # ========================================================

    y_pred = final_pipeline.predict(
        X_test
    )


    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        y_pred,
    )

    rmse = mean_squared_error(
        y_test,
        y_pred,
    ) ** 0.5

    r2 = r2_score(
        y_test,
        y_pred,
    )


    print(
        "\n========== FINAL TEST =========="
    )

    print(
        f"Model: {best_model_name}"
    )

    print(
        f"MAE : {mae:,.2f}"
    )

    print(
        f"RMSE: {rmse:,.2f}"
    )

    print(
        f"R²  : {r2:.4f}"
    )


    # ========================================================
    # SAVE BEST PIPELINE
    # ========================================================

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        final_pipeline,
        MODEL_PATH,
    )

    print(
        f"\nBest pipeline saved to:"
        f"\n{MODEL_PATH}"
    )


    return final_pipeline, results_df


# ============================================================
# 5. MAIN
# ============================================================

if __name__ == "__main__":
    train_models()
