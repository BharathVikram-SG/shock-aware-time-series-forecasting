import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

def create_time_series_cv(df, n_splits=3, test_size=13):
  
    df = df.sort_values(by=["week_start"]).reset_index(drop=True)

  
    unique_weeks = df["week_start"].unique()
    n_weeks = len(unique_weeks)

  
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)

    splits = []
    for train_week_indices, test_week_indices in tscv.split(unique_weeks):
        train_weeks = unique_weeks[train_week_indices]
        test_weeks = unique_weeks[test_week_indices]

        train_df = df[df["week_start"].isin(train_weeks)]
        test_df = df[df["week_start"].isin(test_weeks)]
        splits.append((train_df, test_df))
    
    return splits

if __name__ == '__main__':
    engineered_data = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/outputs/engineered_data.csv')
    engineered_data['week_start'] = pd.to_datetime(engineered_data['week_start'])

    
    cv_splits = create_time_series_cv(engineered_data, n_splits=3, test_size=13)

    print(f"Created {len(cv_splits)} time-series cross-validation splits.")
    for i, (train_df, test_df) in enumerate(cv_splits):
        print(f"\nSplit {i+1}:")
        print(f"  Train data from {train_df['week_start'].min()} to {train_df['week_start'].max()} (rows: {len(train_df)}) ")
        print(f"  Test data from {test_df['week_start'].min()} to {test_df['week_start'].max()} (rows: {len(test_df)}) ")
      
        if train_df['week_start'].max() >= test_df['week_start'].min():
            print("  WARNING: Potential data leakage detected in split!")
        else:
            print("  No data leakage detected in split.")

   
