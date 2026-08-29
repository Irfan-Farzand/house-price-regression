from src.train import train_models
from src.evaluate import evaluate_model
from src.predict import create_house_data, predict_price


def main():

    print("\n")
    print("==============================")
    print(" HOUSE PRICE REGRESSION")
    print("==============================")

    # ----------------------------
    # 1. Train
    # ----------------------------

    print("\n[1/3] Training model...")

    model, _ = train_models()

    # ----------------------------
    # 2. Evaluate
    # ----------------------------

    print("\n[2/3] Evaluating model...")

    metrics, _ = evaluate_model(
        model=model,
        show_plots=False,
    )

    # ----------------------------
    # 3. Prediction
    # ----------------------------

    print("\n[3/3] Making new prediction...")

    price = predict_price(
        model,
        create_house_data(),
    )

    print("\n==============================")
    print("RESULT")
    print("==============================")

    print(
        f"R² Score: {metrics['R2']:.4f}"
    )

    print(
        f"Predicted Price: "
        f"${price:,.2f}"
    )

    print(
        "\nProject completed successfully!"
    )


if __name__ == "__main__":
    main()
