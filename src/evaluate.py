
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

if __package__:
    from .preprocess import load_data, prepare_data
else:
    from preprocess import load_data, prepare_data


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "best_house_price_model.pkl"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

TEST_SIZE = 0.20

RANDOM_STATE = 42


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

def load_model():
    """
    Load the complete trained ML pipeline.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(
        MODEL_PATH
    )

    return model


# ============================================================
# 4. CREATE TEST SET
# ============================================================

def create_test_set():
    """
    Recreate the same train/test split
    used during training.
    """

    # Load dataset
    df = load_data()

    # Prepare features and target
    X, y = prepare_data(df)

    # Recreate exact same split
    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    return X_test, y_test


# ============================================================
# 5. CALCULATE METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):
    """
    Calculate regression metrics.
    """

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = mean_squared_error(
        y_true,
        y_pred,
    ) ** 0.5

    r2 = r2_score(
        y_true,
        y_pred,
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


# ============================================================
# 6. CREATE ERROR ANALYSIS TABLE
# ============================================================

def create_error_analysis(
    y_true,
    y_pred,
):
    """
    Create detailed prediction error table.
    """

    results = pd.DataFrame({
        "ActualPrice": y_true.values,
        "PredictedPrice": y_pred,
    })

    # Signed error
    #
    # Positive:
    # Model underpredicted.
    #
    # Negative:
    # Model overpredicted.

    results["Error"] = (
        results["ActualPrice"]
        - results["PredictedPrice"]
    )

    # Absolute error
    results["AbsoluteError"] = (
        results["Error"]
        .abs()
    )

    # Percentage error
    results["PercentageError"] = (
        results["AbsoluteError"]
        / results["ActualPrice"]
        * 100
    )

    return results


# ============================================================
# 7. PRINT ERROR ANALYSIS
# ============================================================

def print_error_analysis(
    results,
):
    """
    Print summary and worst predictions.
    """

    print(
        "\n========== ERROR ANALYSIS =========="
    )

    # Average absolute error
    print(
        f"\nAverage Absolute Error: "
        f"{results['AbsoluteError'].mean():,.2f}"
    )

    # Median absolute error
    print(
        f"Median Absolute Error: "
        f"{results['AbsoluteError'].median():,.2f}"
    )

    # Maximum absolute error
    print(
        f"Maximum Absolute Error: "
        f"{results['AbsoluteError'].max():,.2f}"
    )

    # Mean percentage error
    print(
        f"Mean Percentage Error: "
        f"{results['PercentageError'].mean():.2f}%"
    )

    # --------------------------------------------------------
    # Worst predictions
    # --------------------------------------------------------

    print(
        "\n========== 10 WORST PREDICTIONS =========="
    )

    worst_predictions = (
        results
        .sort_values(
            by="AbsoluteError",
            ascending=False,
        )
        .head(10)
    )

    print(
        worst_predictions.to_string(
            index=False
        )
    )


# ============================================================
# 8. ACTUAL VS PREDICTED PLOT
# ============================================================

def plot_actual_vs_predicted(
    y_test,
    y_pred,
):
    """
    Plot actual prices against predicted prices.

    Ideal predictions should be close to
    the diagonal reference line.
    """

    plt.figure(
        figsize=(8, 6)
    )

    plt.scatter(
        y_test,
        y_pred,
        alpha=0.6,
    )

    # --------------------------------------------------------
    # Ideal prediction line
    # --------------------------------------------------------

    min_value = min(
        y_test.min(),
        y_pred.min(),
    )

    max_value = max(
        y_test.max(),
        y_pred.max(),
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
    )

    plt.xlabel(
        "Actual Sale Price"
    )

    plt.ylabel(
        "Predicted Sale Price"
    )

    plt.title(
        "Actual vs Predicted House Prices"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# 9. RESIDUAL PLOT
# ============================================================

def plot_residuals(
    y_test,
    y_pred,
):
    """
    Plot residuals against predicted prices.

    Residual:
        Actual - Predicted
    """

    residuals = (
        y_test.values
        - y_pred
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.6,
    )

    # --------------------------------------------------------
    # Zero residual reference line
    # --------------------------------------------------------

    plt.axhline(
        y=0,
        linestyle="--",
    )

    plt.xlabel(
        "Predicted Sale Price"
    )

    plt.ylabel(
        "Residual"
    )

    plt.title(
        "Residual Plot"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# 10. ERROR DISTRIBUTION
# ============================================================

def plot_error_distribution(
    y_test,
    y_pred,
):
    """
    Plot the distribution of prediction errors.
    """

    errors = (
        y_test.values
        - y_pred
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.hist(
        errors,
        bins=30,
    )

    plt.axvline(
        x=0,
        linestyle="--",
    )

    plt.xlabel(
        "Prediction Error"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        "Prediction Error Distribution"
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# 11. ERROR BY PRICE RANGE
# ============================================================

def analyze_error_by_price_range(
    y_test,
    y_pred,
):
    """
    Analyze prediction errors across
    different actual price ranges.
    """

    analysis = pd.DataFrame({
        "ActualPrice": y_test.values,
        "PredictedPrice": y_pred,
    })

    # --------------------------------------------------------
    # Calculate absolute error
    # --------------------------------------------------------

    analysis["AbsoluteError"] = (
        analysis["ActualPrice"]
        - analysis["PredictedPrice"]
    ).abs()

    # --------------------------------------------------------
    # Create price ranges
    # --------------------------------------------------------

    analysis["PriceRange"] = pd.cut(
        analysis["ActualPrice"],
        bins=[
            0,
            100000,
            200000,
            300000,
            500000,
            float("inf"),
        ],
        labels=[
            "<100k",
            "100k-200k",
            "200k-300k",
            "300k-500k",
            ">500k",
        ],
    )

    # --------------------------------------------------------
    # Group by price range
    # --------------------------------------------------------

    grouped = (
        analysis
        .groupby(
            "PriceRange",
            observed=False,
        )
        ["AbsoluteError"]
        .agg(
            [
                "count",
                "mean",
                "median",
            ]
        )
    )

    # Rename columns
    grouped = grouped.rename(
        columns={
            "mean": "MAE",
            "median": "MedianAbsoluteError",
        }
    )

    print(
        "\n========== ERROR BY PRICE RANGE =========="
    )

    print(
        grouped.to_string()
    )

    return grouped


# ============================================================
# 12. RUN VISUAL ANALYSIS
# ============================================================

def run_visual_analysis(
    y_test,
    y_pred,
):
    """
    Run all visual and segmented
    error analysis.
    """

    print(
        "\n========== VISUAL ANALYSIS =========="
    )

    # --------------------------------------------------------
    # Actual vs Predicted
    # --------------------------------------------------------

    plot_actual_vs_predicted(
        y_test,
        y_pred,
    )

    # --------------------------------------------------------
    # Residuals
    # --------------------------------------------------------

    plot_residuals(
        y_test,
        y_pred,
    )

    # --------------------------------------------------------
    # Error distribution
    # --------------------------------------------------------

    plot_error_distribution(
        y_test,
        y_pred,
    )

    # --------------------------------------------------------
    # Error by price range
    # --------------------------------------------------------

    analyze_error_by_price_range(
        y_test,
        y_pred,
    )


# ============================================================
# 13. MAIN EVALUATION
# ============================================================

def evaluate_model(
    model=None,
    show_plots=True,
):

    # --------------------------------------------------------
    # Load trained pipeline
    # --------------------------------------------------------

    if model is None:
        model = load_model()
        print(
            "Model loaded successfully."
        )
    else:
        print(
            "Trained model received successfully."
        )


    # --------------------------------------------------------
    # Create test set
    # --------------------------------------------------------

    X_test, y_test = (
        create_test_set()
    )

    print(
        f"Test samples: "
        f"{len(X_test)}"
    )


    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test
    )


    # ========================================================
    # FINAL METRICS
    # ========================================================

    metrics = calculate_metrics(
        y_test,
        y_pred,
    )

    print(
        "\n========== FINAL MODEL EVALUATION =========="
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
    # ERROR ANALYSIS
    # ========================================================

    results = create_error_analysis(
        y_test,
        y_pred,
    )

    print_error_analysis(
        results
    )


    # ========================================================
    # VISUAL ANALYSIS
    # ========================================================

    if show_plots:
        run_visual_analysis(
            y_test,
            y_pred,
        )


    return (
        metrics,
        results,
    )


# ============================================================
# 14. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    evaluate_model()
