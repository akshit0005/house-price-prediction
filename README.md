# house-price-prediction
House Price Prediction using Ridge Regression

Overview

This project implements an end-to-end machine learning pipeline to predict house sale prices using the Ames Housing dataset.

The objective was to build the full workflow from raw CSV to a trained, reproducible regression model, with proper preprocessing and model evaluation.

Dataset

-Dataset: Ames Housing Dataset

-Target variable: SalePrice

-Final dataset size after cleaning: 1456 houses

Workflow
1. Exploratory Data Analysis

Inspected data types and missing values

Identified skewed target distribution

Detected strong predictors such as OverallQual and GrLivArea

Removed extreme outliers (GrLivArea > 4000)

2. Data Preprocessing

Applied contextual missing value strategies

Used median imputation for LotFrontage (grouped by Neighborhood)

Filled categorical absence with "None"

Log-transformed SalePrice to reduce skewness

One-hot encoded categorical features

3. Modeling

Baseline: Linear Regression

Improved model: Ridge Regression (alpha = 10)

Evaluation using 5-fold cross-validation

Cross-validated RMSE ≈ 0.116 (log scale)


Key Observations

-Location-related features (Neighborhood) significantly influence price

=Regularization reduced overfitting compared to baseline linear regression

-Lasso regression performed feature selection but Ridge achieved better performance


How to Run

Install dependencies:

"pip install -r requirements.txt"


Run the training script from the project root:

"python src/model.py"


The script will:

1.Train the model
2.Print the test RMSE
3.Save the trained model as ridge_model.pkl


Project Structure
house-price-prediction/
│
├── data/
│   └── train.csv
├── notebook/
│   └── day1_data_exploration.ipynb
├── src/
│   └── model.py
├── ridge_model.pkl
├── requirements.txt
└── README.md
