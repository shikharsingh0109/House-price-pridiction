import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error
)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("data.csv")

print("\n================ DATASET INFO ================\n")

print("Shape :", df.shape)

print("\nFirst 5 Rows:\n")
print(df.head())

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nDataset Description:\n")
print(df.describe())

# =========================================================
# DATA CLEANING
# =========================================================

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove null values
df.dropna(inplace=True)
# Remove invalid prices
df = df[df['price'] > 0]

# Remove extreme outliers
q1 = df['price'].quantile(0.01)
q99 = df['price'].quantile(0.99)

df = df[(df['price'] >= q1) & (df['price'] <= q99)]

# =========================================================
# FEATURE ENGINEERING
# =========================================================

# Convert date column
df['date'] = pd.to_datetime(df['date'])

# Extract useful features
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

# House age
df['house_age'] = 2026 - df['yr_built']

# Renovated or not
df['is_renovated'] = np.where(df['yr_renovated'] > 0, 1, 0)

# =========================================================
# DROP USELESS COLUMNS
# =========================================================

drop_columns = [
    'date',
    'street',
    'country'
]

df.drop(columns=drop_columns, inplace=True)

# =========================================================
# FEATURES & TARGET
# =========================================================

X = df.drop(columns=['price'])
y = df['price']

# =========================================================
# NUMERIC & CATEGORICAL COLUMNS
# =========================================================

numeric_features = X.select_dtypes(
    include=['int64', 'float64']
).columns

categorical_features = X.select_dtypes(
    include=['object']
).columns

print("\nNumeric Features:\n", numeric_features)
print("\nCategorical Features:\n", categorical_features)

# =========================================================
# PREPROCESSING
# =========================================================

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# RIDGE REGRESSION MODEL
# =========================================================

ridge_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', Ridge(alpha=10))
])

print("\nTraining Ridge Regression Model...\n")

ridge_model.fit(X_train, y_train)

# Predictions
ridge_pred = ridge_model.predict(X_test)

# =========================================================
# RANDOM FOREST MODEL
# =========================================================

rf_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(
        n_estimators=500,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

print("Training Random Forest Model...\n")

rf_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)

# =========================================================
# EVALUATION FUNCTION
# =========================================================

def evaluate_model(name, y_true, y_pred):

    r2 = r2_score(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    mae = mean_absolute_error(y_true, y_pred)

    print(f"\n========== {name} ==========")

    print(f"R2 Score : {r2:.4f}")

    print(f"RMSE     : {rmse:.2f}")

    print(f"MAE      : {mae:.2f}")

# =========================================================
# MODEL EVALUATION
# =========================================================

evaluate_model(
    "Ridge Regression",
    y_test,
    ridge_pred
)

evaluate_model(
    "Random Forest Regression",
    y_test,
    rf_pred
)

# =========================================================
# PLOT - RANDOM FOREST
# =========================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    rf_pred,
    alpha=0.6
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual House Prices")

plt.ylabel("Predicted House Prices")

plt.title("Random Forest: Actual vs Predicted")

plt.tight_layout()

plt.savefig("prediction_plot.png")

plt.show()

print("\nPlot saved as prediction_plot.png")
gb_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    ))
])

print("Training Gradient Boosting Model...\n")

gb_model.fit(X_train, y_train)

gb_pred = gb_model.predict(X_test)

evaluate_model(
    "Gradient Boosting Regression",
    y_test,
    gb_pred
)

# =========================================================
# SAMPLE PREDICTIONS
# =========================================================

results = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': rf_pred
})

print("\nSample Predictions:\n")

print(results.head(10))

# =========================================================
# SAVE RESULTS
# =========================================================

results.to_csv(
    "house_price_predictions.csv",
    index=False
)

print("\nPredictions saved as house_price_predictions.csv")