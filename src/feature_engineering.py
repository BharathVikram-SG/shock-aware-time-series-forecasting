import pandas as pd

def feature_engineer(df):
    
    df["week_start"] = pd.to_datetime(df["week_start"])
    df = df.sort_values(by=["market", "sku_id", "week_start"])

    
    df["year"] = df["week_start"].dt.year
    df["month"] = df["week_start"].dt.month
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["week_start"].dt.dayofweek

    
    df_fe = df.copy()
    for col in ["units", "price", "promo_flag", "holiday_flag", "temp_c", "rain_mm", "event_flag", "event_intensity"]:
    
        if col == "units":
            df_fe[f"lag_1_{col}"] = df_fe.groupby(["market", "sku_id"])[col].shift(1)
            df_fe[f"rolling_mean_4_{col}"] = df_fe.groupby(["market", "sku_id"])[col].transform(lambda x: x.rolling(window=4).mean().shift(1))
            df_fe[f"rolling_std_4_{col}"] = df_fe.groupby(["market", "sku_id"])[col].transform(lambda x: x.rolling(window=4).std().shift(1))
        else:
            df_fe[f"lag_1_{col}"] = df_fe.groupby(["market", "sku_id"])[col].shift(1)
            df_fe[f"rolling_mean_4_{col}"] = df_fe.groupby(["market", "sku_id"])[col].transform(lambda x: x.rolling(window=4).mean().shift(1))
            df_fe[f"rolling_std_4_{col}"] = df_fe.groupby(["market", "sku_id"])[col].transform(lambda x: x.rolling(window=4).std().shift(1))

   
    df_fe["price_promo_interaction"] = df_fe["price"] * df_fe["promo_flag"]
    df_fe["price_event_interaction"] = df_fe["price"] * df_fe["event_flag"]
    df_fe["temp_rain_interaction"] = df_fe["temp_c"] * df_fe["rain_mm"]

    # One-hot encode categorical features
    df_fe = pd.get_dummies(df_fe, columns=["market", "sku_id", "promo_type"], prefix=["market", "sku", "promo_type"])

    
    df_fe = df_fe.drop(columns=["day_of_year"], errors='ignore') # day_of_year is highly correlated with week_of_year

   
    for col in df_fe.columns:
        if col != 'units' and df_fe[col].isnull().any():
            df_fe[col] = df_fe[col].fillna(0)

    return df_fe

if __name__ == '__main__':
    # Load the preprocessed data
    full_data = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/outputs/preprocessed_data.csv')
    
    
    engineered_data = feature_engineer(full_data)
    
    
    engineered_data.to_csv('engineered_data.csv', index=False)
    print('Engineered data saved to engineered_data.csv')
    print('\nEngineered Data Info:')
    engineered_data.info()
    print('\nEngineered Data Head:')
    print(engineered_data.head())
    print('\nEngineered Data Missing Values:')
    print(engineered_data.isnull().sum())


