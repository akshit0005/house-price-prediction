import pandas as pd
import numpy as np
import joblib


def load_model(model_path):
    return joblib.load(model_path)


def preprocess_input(df):
    # Must match training preprocessing logic
    df = df[df["GrLivArea"] < 4000]

    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu"]
    for col in none_cols:
        df[col] = df[col].fillna("None")

    garage_cat_cols = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]
    bsmt_cat_cols = ["BsmtExposure", "BsmtFinType1", "BsmtFinType2", "BsmtQual", "BsmtCond"]

    for col in garage_cat_cols + bsmt_cat_cols:
        df[col] = df[col].fillna("None")

    df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0)

    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
        lambda x: x.fillna(x.median())
    )

    df["MasVnrType"] = df["MasVnrType"].fillna("None")
    df["MasVnrArea"] = df["MasVnrArea"].fillna(0)

    df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

    df = pd.get_dummies(df, drop_first=True)

    return df


if __name__ == "__main__":
    model = load_model("ridge_model.pkl")

    # Example: use first row from training data as demo
    df = pd.read_csv("data/train.csv")
    df = preprocess_input(df)

    X = df.drop("SalePrice", axis=1)

    prediction_log = model.predict(X.iloc[[0]])
    prediction_price = np.expm1(prediction_log)

    print(f"Predicted price: ${prediction_price[0]:,.2f}")
