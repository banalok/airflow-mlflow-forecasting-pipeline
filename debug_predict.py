import os
import pickle
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBRegressor

# Adjust these paths to your downloaded artifact folder
ARTIFACT_DIR = r"G:\Alok\Astro\artifacts"

FEATURE_COLS_PATH = os.path.join(ARTIFACT_DIR, "feature_cols.pkl")
SCALERS_PATH = os.path.join(ARTIFACT_DIR, "scalers.pkl")
ENCODERS_PATH = os.path.join(ARTIFACT_DIR, "encoders.pkl")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "models", "xgboost", "xgboost_model.pkl")  # adjust if needed


def make_sample_data(days=60, avg_sales=800, volatility=15):
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    sales = avg_sales * (1 + np.random.normal(0, volatility / 100, size=days))
    sales = np.maximum(sales, 0)

    df = pd.DataFrame({
        "date": dates,
        "store_id": "store_001",
        "sales": sales,
        "quantity_sold": 10000,
        "profit": 100000,
        "has_promotion": 1,
        "customer_traffic": 50000,
        "is_holiday": 1,
    })
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["quarter"] = df["date"].dt.quarter
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["day_sin"] = np.sin(2 * np.pi * df["day"] / 31)
    df["day_cos"] = np.cos(2 * np.pi * df["day"] / 31)
    df["dayofweek_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dayofweek_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)

    if "sales" in df.columns:
        for lag in [1, 2, 3, 7, 14, 21, 30]:
            df[f"sales_lag_{lag}"] = df["sales"].shift(lag)

        for window in [3, 7, 14, 21, 30]:
            df[f"sales_rolling_{window}_mean"] = df["sales"].rolling(window).mean()
            df[f"sales_rolling_{window}_std"] = df["sales"].rolling(window).std()
            df[f"sales_rolling_{window}_min"] = df["sales"].rolling(window).min()
            df[f"sales_rolling_{window}_max"] = df["sales"].rolling(window).max()
            df[f"sales_rolling_{window}_median"] = df["sales"].rolling(window).median()

        sales_mean = df["sales"].mean()
        for col in df.columns:
            if "sales_lag" in col or "sales_rolling" in col:
                if "std" in col:
                    df[col] = df[col].fillna(0)
                else:
                    df[col] = df[col].fillna(sales_mean)

    return df


def main():
    with open(FEATURE_COLS_PATH, "rb") as f:
        feature_cols = joblib.load(f)

    with open(SCALERS_PATH, "rb") as f:
        scalers = joblib.load(f)

    with open(ENCODERS_PATH, "rb") as f:
        encoders = joblib.load(f)

    with open(MODEL_PATH, "rb") as f:
        model = joblib.load(f)

    df = make_sample_data(days=60, avg_sales=800, volatility=15)
    df = prepare_features(df)

    # predict next day only
    next_date = df["date"].max() + pd.Timedelta(days=1)
    future_row = pd.DataFrame({
        "date": [next_date],
        "store_id": ["store_001"],
        "quantity_sold": [10000],
        "profit": [100000],
        "has_promotion": [1],
        "customer_traffic": [50000],
        "is_holiday": [1],
    })

    full_df = pd.concat([df, future_row], ignore_index=True)
    full_df = prepare_features(full_df)

    row = full_df.iloc[[-1]].copy()

    if "store_id" in row.columns and row["store_id"].dtype == object and "store_id" in encoders:
        encoder = encoders["store_id"]
        known = list(encoder.classes_)
        row["store_id"] = row["store_id"].apply(lambda x: x if x in known else known[0])
        row["store_id"] = encoder.transform(row["store_id"])

    for col in feature_cols:
        if col not in row.columns:
            row[col] = 0

    X = row[feature_cols]

    scaler = scalers.get("standard") or scalers.get("features")
    if scaler is not None:
        X = scaler.transform(X)
    print("\nFeatures sent to model:")
    print(row[feature_cols])
    print(X)

    pred = model.predict(X)

    print("\nLast 5 historical sales:")
    print(df[["date", "sales"]].tail())

    print("\nNext-day prediction:")
    print(float(pred[0]))

    print("\nFeature row sent to model:")
    print(row[feature_cols].T.head(50))


if __name__ == "__main__":
    main()
