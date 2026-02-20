import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib


def load_data(data_path):
    return pd.read_csv(data_path)


def preprocess(df):
    # Remove outliers
    df = df[df["GrLivArea"] < 4000]

    # Fill categorical missing that represent absence
    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu"]
    for col in none_cols:
        df[col] = df[col].fillna("None")

    garage_cat_cols = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]
    bsmt_cat_cols = ["BsmtExposure", "BsmtFinType1", "BsmtFinType2", "BsmtQual", "BsmtCond"]

    for col in garage_cat_cols + bsmt_cat_cols:
        df[col] = df[col].fillna("None")

    df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0)

    # LotFrontage grouped median
    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
        lambda x: x.fillna(x.median())
    )

    # Masonry veneer
    df["MasVnrType"] = df["MasVnrType"].fillna("None")
    df["MasVnrArea"] = df["MasVnrArea"].fillna(0)

    # Electrical
    df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

    # Log transform target
    df["SalePrice"] = np.log1p(df["SalePrice"])

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    return df



def train_model(df):
    X = df.drop("SalePrice", axis=1)
    y = df["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return pipeline, rmse


if __name__ == "__main__":
    df = load_data("data/train.csv")
    df = preprocess(df)
    model, rmse = train_model(df)

    print(f"Test RMSE: {rmse}")

    joblib.dump(model, "ridge_model.pkl")
    print("Model saved as ridge_model.pkl")
