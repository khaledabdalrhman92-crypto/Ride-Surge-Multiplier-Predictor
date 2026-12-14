# Mostafa Mohamed - Contribution

## My part: Feature engineering + creating the model input (section 6 in `app.py`)

### What it does
The model was trained on a table of numeric and categorical feature columns.
In the GUI, the user's inputs are separate variables, so `create_input_dataframe()`
collects them into a one-row DataFrame that has the same column names and the same
order as the training data. The saved model pipeline does the encoding and scaling
itself, so this function only builds the raw input row.

### Steps
1. Put every user input in a dictionary: distance, hour, day of week, day, month,
   the derived flags (`is_weekend`, `is_rush`, `is_raining`), the weather values,
   pickup (`source`), drop-off (`destination`) and ride type (`name`).
2. If the model uses `cab_type`, set it to "Lyft" (the project predicts Lyft surge).
3. Any numeric feature the user is not asked about gets a default value from `get_default()`.
4. Build the DataFrame in the exact feature order (numeric features, then categorical).

### Why it matters
- The column names must match the training data, otherwise the pipeline cannot find its columns.
- Missing numeric features get safe default values, so the model never receives a missing column.

### Code
```python
def create_input_dataframe():
    input_values = {
        "distance": distance, "hour": hour, "dayofweek": dayofweek,
        "day": day, "month": month,
        "is_weekend": is_weekend, "is_rush": is_rush, "is_raining": is_raining,
        "temp": temp, "clouds": clouds, "pressure": pressure,
        "rain": rain, "humidity": humidity, "wind": wind,
        "source": source, "destination": destination, "name": ride_type,
    }

    # Handle optional categorical features.
    if "cab_type" in categorical_features:
        input_values["cab_type"] = "Lyft"

    # Handle optional numeric features.
    for feature in numeric_features:
        if feature not in input_values:
            input_values[feature] = get_default(feature, 0.0)

    # Create DataFrame using model feature order.
    all_features = numeric_features + categorical_features
    input_data = {feature: input_values[feature] for feature in all_features}
    return pd.DataFrame([input_data], columns=all_features)
```
