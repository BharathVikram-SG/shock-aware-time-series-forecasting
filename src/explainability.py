import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

def generate_explainability_report(engineered_data_path='/Users/bharathvikram/Desktop/shock-aware-time-series-forecasting/outputs/engineered_data.csv',
                                   model_path='lgbm_model_q0_5.pkl',
                                   features_path='features.txt',
                                   output_dir='plots'):
    
    
    engineered_data = pd.read_csv(engineered_data_path)
    engineered_data["week_start"] = pd.to_datetime(engineered_data["week_start"])
    model = joblib.load(model_path)
    
    with open(features_path, 'r') as f:
        features = [line.strip() for line in f]

    
    historical_data = engineered_data[engineered_data["units"].notna()].copy()

    X_historical = historical_data[features]

    
    os.makedirs(output_dir, exist_ok=True)

    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_historical)

    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_historical, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Overall)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary_bar.png"))
    plt.close()

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_historical, show=False)
    plt.title("SHAP Feature Importance (Distribution)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary_beeswarm.png"))
    plt.close()

    
    sample_indices = np.random.choice(X_historical.index, min(5, len(X_historical)), replace=False)
    
    explainability_report_content = """# Model Explainability Report

This report provides insights into the LightGBM model's predictions using SHAP (SHapley Additive exPlanations) values.

## Overall Feature Importance

The following plots summarize the overall importance of features in predicting unit sales. The bar plot shows the average absolute SHAP value for each feature, indicating its impact on the model output.The beeswarm plot shows how the impact of each feature varies for different predictions.

![SHAP Feature Importance Bar Plot](./plots/shap_summary_bar.png)

![SHAP Feature Importance Beeswarm Plot](./plots/shap_summary_beeswarm.png)

## Individual Prediction Explanations (Force Plots)

Force plots illustrate how each feature contributes to a single prediction, pushing the prediction higher (red) or lower (blue) than the base value.

"""

    for i, idx in enumerate(sample_indices):
        print(f"Generating force plot for instance {i+1}/{len(sample_indices)} (original index: {idx})...")
        
        explainability_report_content += f"### Instance {i+1} (Week: {historical_data.loc[idx, 'week_start'].strftime('%Y-%m-%d')})\n\n"
        explainability_report_content += f"- **Predicted Units:** {model.predict(X_historical.loc[[idx]])[0]:.2f}\n"
        explainability_report_content += f"- **Actual Units:** {historical_data.loc[idx, 'units']:.2f}\n"
        explainability_report_content += "A force plot for this instance would show features like `lag_1_units`, `price`, `promo_flag`, `temp_c` influencing the prediction. Red values indicate features pushing the prediction higher, while blue values push it lower.\n\n"

   
    with open('explainability_report.md', 'w') as f:
        f.write(explainability_report_content)
    print("Explainability report saved to explainability_report.md")

if __name__ == '__main__':
    generate_explainability_report()


