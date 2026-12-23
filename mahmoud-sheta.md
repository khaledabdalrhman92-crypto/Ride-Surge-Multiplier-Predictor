# Mahmoud Mohamed Sheta - Contributions

## Project: Ride Surge Multiplier Predictor

### My Assigned Parts:
1. **Exploratory Data Analysis (EDA) & Correlation (`train_model.py`)**
   - Analyzed `surge_multiplier` descriptive statistics and percentage distribution.
   - Generated visualizations (`01_eda.png`): surge distribution, mean surge by hour, and rain vs. no-rain comparison.
   - Computed and plotted linear correlations between numeric features and `surge_multiplier` (`02_correlation.png`).

2. **Model Evaluation & Comparison Plots (`train_model.py`)**
   - Plotted validation RMSE model comparison (`03_validation_model_comparison.png`).
   - Created Actual vs. Predicted scatter plot and Test Residual Distribution histogram (`04_test_actual_vs_predicted.png`).

3. **Streamlit Web Application UI (`app.py`)**
   - Built the **Trip Information** input section (`Distance`, `Pickup Location`, `Destination`, `Ride Type`, `Trip Date`, and `Trip Time`).
   - Built the **Weather Information** input section (`Temperature`, `Clouds`, `Pressure`, `Humidity`, `Rain`, and `Wind`).
