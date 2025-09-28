import pandas as pd
import joblib
import numpy as np

def generate_forecasts(engineered_data_path='/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/outputs/engineered_data.csv',
                       features_path='features.txt',
                       output_forecast_path='forecast.csv',
                       quantiles=[0.05, 0.5, 0.95]):
    
    
    engineered_data = pd.read_csv(engineered_data_path)
    engineered_data["week_start"] = pd.to_datetime(engineered_data["week_start"])

    
    with open(features_path, 'r') as f:
        features = [line.strip() for line in f]


    future_data = engineered_data[engineered_data["units"].isna()].copy()


    X_future = future_data[features]


    forecast_df = future_data[["week_start"]].copy()


    market_cols = [col for col in future_data.columns if col.startswith("market_")]
    sku_cols = [col for col in future_data.columns if col.startswith("sku_S")]
    
    forecast_df["market"] = future_data[market_cols].idxmax(axis=1).str.replace("market_", "")
    forecast_df["sku_id"] = future_data[sku_cols].idxmax(axis=1).str.replace("sku_", "")

    for q in quantiles:
        model_filename = f'lgbm_model_q{str(q).replace(".", "_")}.pkl'
        model = joblib.load(model_filename)
        forecast_df[f'units_q{str(q).replace(".", "_")}'] = model.predict(X_future)
        
        forecast_df[f'units_q{str(q).replace(".", "_")}'] = forecast_df[f'units_q{str(q).replace(".", "_")}'].apply(lambda x: max(0, x))

    
    forecast_df = forecast_df[['week_start', 'market', 'sku_id'] + [f'units_q{str(q).replace(".", "_")}' for q in quantiles]]

    
    forecast_df.to_csv(output_forecast_path, index=False)
    print(f'Forecasts saved to {output_forecast_path}')
    print(forecast_df.head())

if __name__ == '__main__':
    generate_forecasts()


