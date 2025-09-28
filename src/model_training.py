import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from time_series_cv import create_time_series_cv
import joblib
import numpy as np

def train_quantile_models(df, features, target='units', n_splits=3, test_size=13, quantiles=[0.05, 0.5, 0.95]):
    
    historical_df = df[df[target].notna()].copy()

    # Create time series splits using only historical data
    cv_splits = create_time_series_cv(historical_df, n_splits=n_splits, test_size=test_size)

    all_models = {q: [] for q in quantiles}
    oof_preds = {q: [] for q in quantiles}
    oof_true = []

    for i, (train_df, test_df) in enumerate(cv_splits):
        print(f"\nTraining Split {i+1}...")
        X_train = train_df[features]
        y_train = train_df[target]
        X_test = test_df[features]
        y_test = test_df[target]

        for q in quantiles:
            print(f"  Training for quantile {q}...")
            lgb_params = {
                'objective': 'quantile',
                'alpha': q,
                'metric': 'quantile',
                'n_estimators': 1000,
                'learning_rate': 0.05,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 1,
                'verbose': -1,
                'n_jobs': -1,
                'seed': 42 + i,
                'boosting_type': 'gbdt',
            }
            model = lgb.LGBMRegressor(**lgb_params)
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=[lgb.early_stopping(100, verbose=False)])
            all_models[q].append(model)
            oof_preds[q].extend(model.predict(X_test))
        oof_true.extend(y_test)

    
    oof_rmse_median = np.sqrt(mean_squared_error(oof_true, oof_preds[0.5]))
    print(f"\nOverall Out-of-Fold RMSE (Median Model): {oof_rmse_median}")

    return all_models, oof_rmse_median

if __name__ == '__main__':
    engineered_data = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/outputs/engineered_data.csv')
    engineered_data['week_start'] = pd.to_datetime(engineered_data['week_start'])

    features = [col for col in engineered_data.columns if col not in ['week_start', 'units', 'market', 'sku_id', 'promo_type']]
    target = 'units'

    quantile_models, oof_rmse = train_quantile_models(engineered_data, features, target)

    
    for q, models in quantile_models.items():
        model_filename = f'lgbm_model_q{str(q).replace(".", "_")}.pkl'
        joblib.dump(models[-1], model_filename)
        print(f"Trained model for quantile {q} saved to {model_filename}")

    with open('features.txt', 'w') as f:
        for item in features:
            f.write(f"%s\n" % item)
    print("Features list saved to features.txt")


