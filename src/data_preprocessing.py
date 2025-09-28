import pandas as pd

def preprocess_data():
    
    panel_train_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/panel_train.csv')
    calendar_future_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/calendar_future.csv')
    events_future_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/events_future.csv')
    events_history_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/events_history.csv')
    price_plan_future_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/price_plan_future.csv')
    promos_future_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/promos_future.csv')
    weather_future_df = pd.read_csv('/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/data/weather_future.csv')

    
    panel_train_df['week_start'] = pd.to_datetime(panel_train_df['week_start'])
    calendar_future_df['week_start'] = pd.to_datetime(calendar_future_df['week_start'])
    events_future_df['week_start'] = pd.to_datetime(events_future_df['week_start'])
    events_future_df['week_end'] = pd.to_datetime(events_future_df['week_end'])
    events_history_df['week_start'] = pd.to_datetime(events_history_df['week_start'])
    events_history_df['week_end'] = pd.to_datetime(events_history_df['week_end'])
    price_plan_future_df['week_start'] = pd.to_datetime(price_plan_future_df['week_start'])
    promos_future_df['week_start'] = pd.to_datetime(promos_future_df['week_start'])
    promos_future_df['week_end'] = pd.to_datetime(promos_future_df['week_end'])
    weather_future_df['week_start'] = pd.to_datetime(weather_future_df['week_start'])

    
    panel_train_df['promo_type'] = 'None'

    
    future_panel_base = price_plan_future_df.copy()
    future_panel_base = pd.merge(future_panel_base, calendar_future_df, on='week_start', how='left')
    future_panel_base = pd.merge(future_panel_base, weather_future_df, on=['market', 'week_start'], how='left')

    
    future_panel_base['promo_flag'] = 0
    future_panel_base['promo_type'] = 'None'
    for index, row in promos_future_df.iterrows():
        mask = (future_panel_base['market'] == row['market']) & \
               (future_panel_base['sku_id'] == row['sku_id']) & \
               (future_panel_base['week_start'] >= row['week_start']) & \
               (future_panel_base['week_start'] <= row['week_end'])
        future_panel_base.loc[mask, 'promo_flag'] = 1
        future_panel_base.loc[mask, 'promo_type'] = row['promo_type']

    
    future_panel_base['event_flag'] = 0
    future_panel_base['event_intensity'] = 0.0
    for index, row in events_future_df.iterrows():
        mask = (future_panel_base['market'] == row['market']) & \
               (future_panel_base['week_start'] >= row['week_start']) & \
               (future_panel_base['week_start'] <= row['week_end'])
        future_panel_base.loc[mask, 'event_flag'] = 1
        future_panel_base.loc[mask, 'event_intensity'] = row['intensity']

   
    panel_train_df['event_flag'] = 0
    panel_train_df['event_intensity'] = 0.0
    for index, row in events_history_df.iterrows():
        mask = (panel_train_df['market'] == row['market']) & \
               (panel_train_df['week_start'] >= row['week_start']) & \
               (panel_train_df['week_start'] <= row['week_end'])
        panel_train_df.loc[mask, 'event_flag'] = 1
        panel_train_df.loc[mask, 'event_intensity'] = row['intensity']

   
    required_cols = ['week_start', 'market', 'sku_id', 'units', 'price', 'promo_flag', 'promo_type', 'holiday_flag', 'temp_c', 'rain_mm', 'event_flag', 'event_intensity']
    for col in required_cols:
        if col not in future_panel_base.columns:
            if col == 'units':
                future_panel_base[col] = float('nan')
            elif col == 'price':
                future_panel_base[col] = future_panel_base['planned_price'] # Use planned_price for future price

    
    panel_train_df = panel_train_df[required_cols]
    future_panel_base = future_panel_base[required_cols]

    
    full_panel_df = pd.concat([panel_train_df, future_panel_base], ignore_index=True)

    
    full_panel_df = full_panel_df.sort_values(by=['market', 'sku_id', 'week_start']).reset_index(drop=True)

    print('\nFull Panel DataFrame Info:')
    full_panel_df.info()
    print('\nFull Panel DataFrame Head:')
    print(full_panel_df.head())
    print('\nFull Panel DataFrame Missing Values:')
    print(full_panel_df.isnull().sum())

    return full_panel_df

if __name__ == '__main__':
    full_data = preprocess_data()
    full_data.to_csv('preprocessed_data.csv', index=False)
    print('\nPreprocessed data saved to preprocessed_data.csv')


