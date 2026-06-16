# House Price Prediction using Machine Learning

## Overview

This project predicts house prices using Machine Learning techniques.  
The model is trained on housing data containing features such as:

- Bedrooms
- Bathrooms
- Square Foot Area
- Floors
- Waterfront
- House Condition
- Year Built
- Location Information

The project uses data preprocessing, feature engineering, and regression algorithms to predict house prices with good accuracy.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

# Machine Learning Models Used

1. Ridge Regression
2. Random Forest Regression

---

# Features

- Data Cleaning
- Outlier Removal
- Feature Engineering
- One-Hot Encoding
- Data Standardization
- Model Evaluation
- Price Prediction Visualization

---

# Dataset Information

The dataset contains housing-related features such as:

| Feature | Description |
|---|---|
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| sqft_living | Living area size |
| sqft_lot | Lot size |
| floors | Number of floors |
| waterfront | Waterfront availability |
| view | House view rating |
| condition | Overall condition |
| yr_built | Year house was built |
| city | House city location |

---

# Data Preprocessing Steps

The following preprocessing techniques were applied:

- Removed missing values
- Removed duplicate records
- Removed invalid price values
- Removed extreme outliers
- Converted date columns
- Created new engineered features
- Encoded categorical variables
- Standardized numerical features

---

# Model Performance

## Ridge Regression

- R² Score: 0.7562
- RMSE: 131566
- MAE: 86870

## Random Forest Regression

- R² Score: 0.6863
- RMSE: 149245
- MAE: 94008

---

# Project Structure

```bash
House-Price-Prediction/
│
├── data.csv
├── house_price_prediction.py
├── prediction_plot.png
├── house_price_predictions.csv
├── requirements.txt
└── README.md