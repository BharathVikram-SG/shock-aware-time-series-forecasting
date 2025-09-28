# Shock-Aware Time-Series Forecasting

**Task**: Forecast the next 13 weeks of **units** for all `(SKU, Market)` pairs using historical sales data. The data includes **calendar/festival shocks** and promotional events, which should be considered in the forecasting model.

## Overview
This project aims to build a time-series forecasting model that accounts for calendar-based events (holidays, festivals), promotions, and weather conditions. The goal is to predict future sales (units) for different SKU (Stock Keeping Units) and market combinations.

### **Data Sources**
- `panel_train.csv`: Historical sales and features for training the model.
  - **Columns**:
    - `week_start`: Start date of the week.
    - `market`: Identifier for the market.
    - `sku_id`: Identifier for the SKU.
    - `units`: Number of units sold.
    - `price`: Price of the SKU.
    - `promo_flag`: Flag indicating whether a promotion was active.
    - `holiday_flag`: Flag indicating whether the week had a holiday.
    - `temp_c`: Temperature in Celsius for the week.
    - `rain_mm`: Rainfall in mm for the week.
  
- `events_history.csv`: Historical events that might impact sales (e.g., promotions, festivals).
- `events_future.csv`: Upcoming events that might affect sales.
- `calendar_future.csv`: Future calendar data (including holidays and weekends).
- `weather_future.csv`: Future weather conditions.
- `promos_future.csv`: Future promotional activities.
- `price_plan_future.csv`: Future price changes for SKUs.
- `metadata.json`: Metadata containing additional information about the dataset and modeling constraints.

**Primary key**: `(week_start, market, sku_id)`

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/BharathVikram-SG/shock-aware-time-series-forecasting.git
cd shock-aware-time-series-forecasting
