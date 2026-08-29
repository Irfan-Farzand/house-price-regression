from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import (
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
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
    MODEL_DIR
    / "best_house_price_model.pkl"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

CV_FOLDS = 5


# ============================================================
# 3. CREATE MODEL PIPELINE
# ============================================================

def create_pipeline(
    numerical_features,
    categorical_features,
):
    """
    Create the complete ML pipeline.

    Preprocessing and model are kept together
    to prevent preprocessing inconsistencies
    and data leakage.
    """

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    model = GradientBoostingRegressor(
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline([
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "model",
            model,
        ),
    ])

    return pipeline


# ============================================================
# 4. HYPERPARAMETER SEARCH SPACE
# ============================================================

def create_parameter_distributions():
    """
    Define the hyperparameter search space.

    RandomizedSearchCV will sample combinations
    from these distributions.
    """

    parameter_distributions = {

        "model__n_estimators": [
            100,
            150,
            200,
            250,
            300,
            400,
        ],

        "model__learning_rate": [
            0.01,
            0.03,
            0.05,
            0.08,
            0.10,
            0.15,
        ],

        "model__max_depth": [
            2,
            3,
            4,
            5,
        ],

        "model__min_samples_split": [
            2,
            5,
            10,
            15,
        ],

        "model__min_samples_leaf": [
            1,
            2,
            4,
            8,
        ],

        "model__subsample": [
            0.7,
            0.8,
            0.9,
            1.0,
        ],
    }

    return parameter_distributions


# ============================================================
# 5. EVALUATE FINAL MODEL
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
):
    """
    Evaluate the final model on the untouched test set.
    """

    y_pred = model.predict(
        X_test
    )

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

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


# ============================================================
# 6. MAIN TUNING FUNCTION
# ============================================================

def tune_model():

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


    print(
        f"\nNumerical features: "
        f"{len(numerical_features)}"
    )

    print(
        f"Categorical features: "
        f"{len(categorical_features)}"
    )


    # ========================================================
    # TRAIN / TEST SPLIT
    # ========================================================

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )
    )


    print(
        "\n========== DATA SPLIT =========="
    )

    print(
        f"Training samples: "
        f"{len(X_train)}"
    )

    print(
        f"Testing samples: "
        f"{len(X_test)}"
    )


    # ========================================================
    # CREATE PIPELINE
    # ========================================================

    pipeline = create_pipeline(
        numerical_features,
        categorical_features,
    )


    # ========================================================
    # SEARCH SPACE
    # ========================================================

    parameter_distributions = (
        create_parameter_distributions()
    )


    # ========================================================
    # RANDOMIZED SEARCH
    # ========================================================

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=(
            parameter_distributions
        ),

        n_iter=30,

        cv=CV_FOLDS,

        scoring="neg_root_mean_squared_error",

        random_state=RANDOM_STATE,

        n_jobs=-1,

        verbose=1,

        return_train_score=True,
    )


    print(
        "\n========== HYPERPARAMETER TUNING =========="
    )

    print(
        "Starting RandomizedSearchCV..."
    )

    print(
        f"Random combinations: 30"
    )

    print(
        f"Cross-validation folds: {CV_FOLDS}"
    )


    # IMPORTANT:
    # Only X_train / y_train are used.
    #
    # X_test / y_test remain untouched.

    search.fit(
        X_train,
        y_train,
    )


    # ========================================================
    # BEST PARAMETERS
    # ========================================================

    print(
        "\n========== BEST PARAMETERS =========="
    )

    for parameter, value in (
        search.best_params_.items()
    ):
        print(
            f"{parameter}: {value}"
        )


    # ========================================================
    # BEST CV SCORE
    # ========================================================

    best_cv_rmse = (
        -search.best_score_
    )


    print(
        "\n========== BEST CV SCORE =========="
    )

    print(
        f"CV RMSE: "
        f"{best_cv_rmse:,.2f}"
    )


    # ========================================================
    # BEST MODEL
    # ========================================================

    best_pipeline = (
        search.best_estimator_
    )


    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    print(
        "\n========== FINAL TEST =========="
    )

    metrics = evaluate_model(
        best_pipeline,
        X_test,
        y_test,
    )


    print(
        f"MAE : {metrics['MAE']:,.2f}"
    )

    print(
        f"RMSE: {metrics['RMSE']:,.2f}"
    )

    print(
        f"R²  : {metrics['R2']:.4f}"
    )


    # ========================================================
    # CV RESULTS
    # ========================================================

    cv_results = pd.DataFrame(
        search.cv_results_
    )

    cv_results = cv_results.sort_values(
        by="rank_test_score"
    )


    print(
        "\n========== TOP 5 CONFIGURATIONS =========="
    )

    columns_to_show = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "params",
    ]

    print(
        cv_results[
            columns_to_show
        ]
        .head(5)
        .to_string(index=False)
    )


    # ========================================================
    # SAVE FINAL PIPELINE
    # ========================================================

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        best_pipeline,
        MODEL_PATH,
    )


    print(
        "\n========== MODEL SAVED =========="
    )

    print(
        f"Model saved to:"
        f"\n{MODEL_PATH}"
    )


    return (
        best_pipeline,
        metrics,
        cv_results,
    )


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    tune_model()
