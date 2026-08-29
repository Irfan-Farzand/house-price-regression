from pathlib import Path

import joblib

from src.predict import (
    create_house_data,
    predict_price,
    validate_input,
)


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR /
    "models" /
    "best_house_price_model.pkl"
)


def test_model_exists():

    assert MODEL_PATH.exists()


def test_model_prediction():

    model = joblib.load(
        MODEL_PATH
    )

    house = create_house_data()

    validated_house = validate_input(
        model,
        house,
    )

    prediction = model.predict(validated_house)

    assert len(prediction) == 1

    assert prediction[0] > 0


def test_predict_price_uses_full_model_schema():

    model = joblib.load(MODEL_PATH)

    prediction = predict_price(
        model,
        create_house_data(),
    )

    assert prediction > 0
