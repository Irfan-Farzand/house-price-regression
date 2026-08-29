# House Price Regression

A machine-learning project that predicts a home's sale price from its
structural, location, and quality features. The project trains multiple
regression models, evaluates their accuracy, tunes the best model, and makes
predictions for new houses.

## Dataset

The project uses the [Kaggle House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
dataset. The local training data is stored at
`data/raw/house_prices.csv` and contains 1,460 labelled house records.

The target variable is `SalePrice`. The identifier column (`Id`) is removed
before training because it has no predictive value.

## Project Workflow

```text
house_prices.csv
        |
        v
preprocess.py  -> missing-value imputation, scaling, and one-hot encoding
        |
        v
train.py / tune.py  -> model training and selection
        |
        v
models/best_house_price_model.pkl
        |
        +--> evaluate.py  -> metrics, error analysis, and charts
        |
        +--> predict.py   -> price prediction for a new house
```

## Models

The standard training workflow compares these models:

- Linear Regression
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The best default model is selected through 5-fold cross-validation on the
training split. `tune.py` then performs `RandomizedSearchCV` to find stronger
Gradient Boosting hyperparameters.

## Final Tuned Results

The tuned Gradient Boosting model achieved the following results on the held-out
test set:

| Metric | Score |
|---|---:|
| R² | 0.9079 |
| MAE | 16,060.02 |
| RMSE | 26,582.82 |

The preprocessing steps are stored inside the model pipeline. This ensures that
imputation, scaling, and categorical encoding are learned from training data
only, helping prevent data leakage.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How to Run

### Train the default model

```bash
python -m src.train
```

This compares the four baseline models and saves the selected pipeline to
`models/best_house_price_model.pkl`.

### Tune the model

```bash
python -m src.tune
```

This tries multiple Gradient Boosting configurations and saves the tuned model
to the same path. Run this once when preparing the final model.

### Evaluate the saved model

```bash
python -m src.evaluate
```

This reports MAE, RMSE, R², detailed error analysis, and visualizations.

### Predict a house price

```bash
python src/predict.py
```

Edit the example feature values in `create_house_data()` within
`src/predict.py` to predict a different house.

### Run tests

```bash
pytest -q
```

## Important Note About `main.py`

```bash
python main.py
```

This command runs the baseline flow: training, evaluation, and prediction.
Because it retrains the default model, do **not** run it after tuning if you
want to preserve the tuned model. After running `src.tune`, use
`src.evaluate` and `src/predict.py` directly.

## Project Structure

```text
.
├── data/raw/house_prices.csv          # Training dataset
├── models/best_house_price_model.pkl  # Saved model pipeline
├── src/
│   ├── preprocess.py                  # Data preparation and preprocessing
│   ├── train.py                       # Baseline model comparison
│   ├── tune.py                        # Hyperparameter tuning
│   ├── evaluate.py                    # Evaluation and visual analysis
│   ├── predict.py                     # New-house prediction
│   └── eda.py                         # Exploratory data analysis
├── tests/test_model.py                # Automated tests
├── main.py                            # Baseline end-to-end workflow
└── requirements.txt                   # Python dependencies
```
