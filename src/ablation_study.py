import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import mean_squared_error
from time_series_cv import create_time_series_cv
import lightgbm as lgb

def run_ablation_study(engineered_data_path='/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/outputs/engineered_data.csv',
                       target='units',
                       n_splits=3,
                       test_size=13):
    
    engineered_data = pd.read_csv(engineered_data_path)
    engineered_data["week_start"] = pd.to_datetime(engineered_data["week_start"])
    historical_df = engineered_data[engineered_data[target].notna()].copy()

    base_features = [col for col in engineered_data.columns if col not in ["week_start", "units", "market", "sku_id", "promo_type", "holiday_flag", "temp_c", "rain_mm", "event_flag", "event_intensity", "price_promo_interaction", "price_event_interaction", "temp_rain_interaction"]]

    feature_sets = {
        "all_features": [col for col in engineered_data.columns if col not in ["week_start", "units", "market", "sku_id", "promo_type"]],
        "no_events": [f for f in base_features if not ("event" in f or "holiday" in f)],
        "no_promos": [f for f in base_features if not ("promo" in f or "promo_type" in f)],
        "no_weather": [f for f in base_features if not ("temp" in f or "rain" in f)],
    }

    results = {}

    for name, current_features in feature_sets.items():
        print(f"\nRunning ablation for: {name}")
        
        cv_splits = create_time_series_cv(historical_df, n_splits=n_splits, test_size=test_size)
        
        oof_preds = []
        oof_true = []

        for i, (train_df, test_df) in enumerate(cv_splits):
            X_train = train_df[current_features]
            y_train = train_df[target]
            X_test = test_df[current_features]
            y_test = test_df[target]

            lgb_params = {
                "objective": "regression_l1",
                "metric": "rmse",
                "n_estimators": 1000,
                "learning_rate": 0.05,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "verbose": -1,
                "n_jobs": -1,
                "seed": 42 + i,
                "boosting_type": "gbdt",
            }
            model = lgb.LGBMRegressor(**lgb_params)
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=[lgb.early_stopping(100, verbose=False)])
            
            oof_preds.extend(model.predict(X_test))
            oof_true.extend(y_test)
        
        oof_rmse = np.sqrt(mean_squared_error(oof_true, oof_preds))
        results[name] = oof_rmse
        print(f"  OOF RMSE for {name}: {oof_rmse}")

   
    report_content = """# Ablation Study Report

This report details the impact of different feature sets on model performance (measured by Out-of-Fold RMSE). The baseline is the model trained with all features.

## Results

| Feature Set | OOF RMSE | Relative Change (%) |
|-------------|----------|---------------------|
"""

    baseline_rmse = results["all_features"]
    for name, rmse in results.items():
        relative_change = ((rmse - baseline_rmse) / baseline_rmse) * 100
        report_content += f"| {name.replace('_', ' ').title()} | {rmse:.4f} | {relative_change:.2f} |\n"

    with open('ablation_report.md', 'w') as f:
        f.write(report_content)
    print("Ablation report saved to ablation_report.md")

if __name__ == '__main__':
    run_ablation_study()


