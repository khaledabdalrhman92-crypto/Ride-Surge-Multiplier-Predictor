# Ahmed Hamdy – Project Contribution

## Project

Lyft Surge Multiplier Prediction

## Responsibilities

* Data Splitting: Dividing the dataset into training, validation, and testing sets.
* Data Preprocessing: Preparing data for machine learning models.
* Feature Preparation: Preparing features for model training.
* Model Evaluation Support: Assisting in evaluating model performance.

## Tools

* Python
* Pandas
* NumPy
* Scikit-learn
* \# =========================================================
* \# 7. GRID SEARCH WITH TIMESERIESPLIT
* \# =========================================================
* 
* heading("7. GRID SEARCH WITH TIMESERIESPLIT")
* 
* 
* ranked\_candidates = \[
* 
* &#x20;   name
* 
* &#x20;   for name in default\_df.drop(
* 
* &#x20;       index="Baseline (mean)",
* 
* &#x20;       errors="ignore"
* 
* &#x20;   ).sort\_values("RMSE").index
* 
* &#x20;   if next(
* 
* &#x20;       spec\[2]
* 
* &#x20;       for spec in model\_specs
* 
* &#x20;       if spec\[0] == name
* 
* &#x20;   )
* 
* ]
* 
* 
* to\_tune = ranked\_candidates\[
* &#x20;   :max(1, TOP\_K\_TUNE)
* ]
* 
* 
* print(
* &#x20;   "Models selected for tuning:",
* &#x20;   to\_tune
* )
* 
* 
* \# USE LATEST TRAINING ROWS FOR TUNING
* 
* if TUNE\_SAMPLE and len(X\_train) > TUNE\_SAMPLE:
* 
* &#x20;   X\_tune = X\_train.tail(
* &#x20;       TUNE\_SAMPLE
* &#x20;   ).copy()
* 
* 
* &#x20;   y\_tune = y\_train.tail(
* &#x20;       TUNE\_SAMPLE
* &#x20;   ).copy()
* 
* 
* else:
* 
* &#x20;   X\_tune = X\_train.copy()
* 
* &#x20;   y\_tune = y\_train.copy()
* 
* 
* tscv = TimeSeriesSplit(
* &#x20;   n\_splits=3
* )
* 
* 
* tuned\_results = \[]
* 
* tuned\_params = {}
* 
* 
* for name in to\_tune:
* 
* &#x20;   \_, estimator, param\_grid = next(
* 
* &#x20;       spec
* 
* &#x20;       for spec in model\_specs
* 
* &#x20;       if spec\[0] == name
* 
* &#x20;   )
* 
* 
* &#x20;   if not param\_grid:
* 
* &#x20;       continue
* 
* 
* &#x20;   start = time.time()
* 
* 
* &#x20;   search = GridSearchCV(
* 
* &#x20;       estimator=Pipeline(\[
* 
* &#x20;           (
* 
* &#x20;               "outliers",
* 
* &#x20;               IQRClipper(
* &#x20;                   columns=OUTLIER\_COLS
* &#x20;               )
* 
* &#x20;           ),
* 
* &#x20;           (
* 
* &#x20;               "pre",
* 
* &#x20;               make\_preprocessor(
* &#x20;                   NUM,
* &#x20;                   CAT
* &#x20;               )
* 
* &#x20;           ),
* 
* &#x20;           (
* 
* &#x20;               "model",
* 
* &#x20;               estimator
* 
* &#x20;           )
* 
* &#x20;       ]),
* 
* &#x20;       param\_grid=param\_grid,
* 
* &#x20;       cv=tscv,
* 
* &#x20;       scoring="neg\_mean\_squared\_error",
* 
* &#x20;       n\_jobs=1,
* 
* &#x20;       refit=True
* 
* &#x20;   )
* 
* 
* &#x20;   search.fit(
* &#x20;       X\_tune,
* &#x20;       y\_tune
* &#x20;   )
* 
* 
* &#x20;   validation\_predictions = (
* 
* &#x20;       search.best\_estimator\_
* 
* &#x20;       .predict(X\_validation)
* 
* &#x20;   )
* 
* 
* &#x20;   metrics = evaluate(
* 
* &#x20;       y\_validation,
* 
* &#x20;       validation\_predictions
* 
* &#x20;   )
* 
* 
* &#x20;   tuned\_params\[name] = search.best\_params\_
* 
* 
* &#x20;   metrics.update({
* 
* &#x20;       "Model": name + " (tuned)",
* 
* &#x20;       "CV\_RMSE": float(
* &#x20;           np.sqrt(-search.best\_score\_)
* &#x20;       ),
* 
* &#x20;       "Best\_Params": str(
* &#x20;           search.best\_params\_
* &#x20;       ),
* 
* &#x20;       "Seconds": round(
* &#x20;           time.time() - start,
* &#x20;           2
* &#x20;       )
* 
* &#x20;   })
* 
* 
* &#x20;   tuned\_results.append(
* &#x20;       metrics
* &#x20;   )
* 
* 
* &#x20;   print(
* 
* &#x20;       f"{name:<25} "
* 
* &#x20;       f"CV RMSE={np.sqrt(-search.best\_score\_):.5f} "
* 
* &#x20;       f"Validation RMSE={metrics\['RMSE']:.5f}"
* 
* &#x20;   )
* 
* 
* tuned\_df = (
* 
* &#x20;   pd.DataFrame(tuned\_results)
* 
* &#x20;   .set\_index("Model")
* 
* &#x20;   if tuned\_results
* 
* &#x20;   else pd.DataFrame()
* 
* )
* 
* 
* if not tuned\_df.empty:
* 
* &#x20;   tuned\_df.to\_csv(
* 
* &#x20;       os.path.join(
* &#x20;           OUT,
* &#x20;           "results\_tuned\_validation.csv"
* &#x20;       )
* 
* &#x20;   )
* 
* 
* \# =========================================================
* \# 8. FINAL MODEL SELECTION
* \# =========================================================
* 
* heading("8. FINAL MODEL SELECTION")
* 
* 
* comparison\_parts = \[
* 
* &#x20;   default\_df\[
* &#x20;       \["MSE", "RMSE", "MAE", "R2"]
* &#x20;   ].copy()
* 
* ]
* 
* 
* if not tuned\_df.empty:
* 
* &#x20;   comparison\_parts.append(
* 
* &#x20;       tuned\_df\[
* &#x20;           \["MSE", "RMSE", "MAE", "R2"]
* &#x20;       ].copy()
* 
* &#x20;   )
* 
* 
* validation\_comparison = pd.concat(
* &#x20;   comparison\_parts
* )
* 
* 
* validation\_comparison = (
* 
* &#x20;   validation\_comparison
* 
* &#x20;   .sort\_values("RMSE")
* 
* )
* 
* 
* validation\_comparison.to\_csv(
* 
* &#x20;   os.path.join(
* &#x20;       OUT,
* &#x20;       "results\_validation\_comparison.csv"
* &#x20;   )
* 
* )
* 
* 
* print(
* &#x20;   validation\_comparison.round(5)
* )
* 
* 
* best\_validation\_name = (
* &#x20;   validation\_comparison.index\[0]
* )
* 
* 
* is\_tuned = best\_validation\_name.endswith(
* &#x20;   "(tuned)"
* )
* 
* 
* base\_model\_name = best\_validation\_name.replace(
* &#x20;   " (tuned)",
* &#x20;   ""
* )
* 
* 
* best\_spec = next(
* 
* &#x20;   spec
* 
* &#x20;   for spec in model\_specs
* 
* &#x20;   if spec\[0] == base\_model\_name
* 
* )
* 
* 
* best\_estimator = best\_spec\[1]
* 
* 
* if is\_tuned:
* 
* &#x20;   final\_params = tuned\_params\[
* &#x20;       base\_model\_name
* &#x20;   ]
* 
* else:
* 
* &#x20;   final\_params = {}
* 
* 
* \# TRAIN + VALIDATION
* 
* X\_train\_validation = pd.concat(
* 
* &#x20;   \[
* &#x20;       X\_train,
* &#x20;       X\_validation
* &#x20;   ],
* 
* &#x20;   axis=0
* 
* )
* 
* 
* y\_train\_validation = pd.concat(
* 
* &#x20;   \[
* &#x20;       y\_train,
* &#x20;       y\_validation
* &#x20;   ],
* 
* &#x20;   axis=0
* 
* )
* 
* 
* best\_pipe = Pipeline(\[
* 
* &#x20;   (
* 
* &#x20;       "outliers",
* 
* &#x20;       IQRClipper(
* &#x20;           columns=OUTLIER\_COLS
* &#x20;       )
* 
* &#x20;   ),
* 
* &#x20;   (
* 
* &#x20;       "pre",
* 
* &#x20;       make\_preprocessor(
* &#x20;           NUM,
* &#x20;           CAT
* &#x20;       )
* 
* &#x20;   ),
* 
* &#x20;   (
* 
* &#x20;       "model",
* 
* &#x20;       best\_estimator
* 
* &#x20;   )
* 
* ])
* 
* 
* if final\_params:
* 
* &#x20;   best\_pipe.set\_params(
* &#x20;       \*\*final\_params
* &#x20;   )
* 
* 
* best\_pipe.fit(
* 
* &#x20;   X\_train\_validation,
* 
* &#x20;   y\_train\_validation
* 
* )
* 
* 
* print(
* &#x20;   "\\nSelected model:",
* &#x20;   best\_validation\_name
* )
* 
* 
* print(
* &#x20;   "Selection basis: lowest validation RMSE."
* )
* 
* 
* \# =========================================================
* \# 9. FINAL TEST EVALUATION
* \# =========================================================
* 
* heading("9. FINAL TEST EVALUATION")
* 
* 
* test\_predictions = best\_pipe.predict(
* &#x20;   X\_test
* )
* 
* 
* test\_metrics = evaluate(
* 
* &#x20;   y\_test,
* 
* &#x20;   test\_predictions
* 
* )
* 
* 
* print(
* &#x20;   "Best model:",
* &#x20;   best\_validation\_name
* )
* 
* 
* for metric, value in test\_metrics.items():
* 
* &#x20;   print(
* &#x20;       f"{metric}: {value:.6f}"
* &#x20;   )
* 
* 
* \# BASELINE COMPARISON
* 
* baseline\_pipe = Pipeline(\[
* 
* &#x20;   (
* 
* &#x20;       "outliers",
* 
* &#x20;       IQRClipper(
* &#x20;           columns=OUTLIER\_COLS
* &#x20;       )
* 
* &#x20;   ),
* 
* &#x20;   (
* 
* &#x20;       "pre",
* 
* &#x20;       make\_preprocessor(
* &#x20;           NUM,
* &#x20;           CAT
* &#x20;       )
* 
* &#x20;   ),
* 
* &#x20;   (
* 
* &#x20;       "model",
* 
* &#x20;       DummyRegressor(
* &#x20;           strategy="mean"
* &#x20;       )
* 
* &#x20;   )
* 
* ])
* 
* 
* baseline\_pipe.fit(
* 
* &#x20;   X\_train\_validation,
* 
* &#x20;   y\_train\_validation
* 
* )
* 
* 
* baseline\_predictions = baseline\_pipe.predict(
* &#x20;   X\_test
* )
* 
* 
* baseline\_metrics = evaluate(
* 
* &#x20;   y\_test,
* 
* &#x20;   baseline\_predictions
* 
* )
* 
* 
* print(
* &#x20;   "\\nBaseline test RMSE:",
* &#x20;   round(baseline\_metrics\["RMSE"], 6)
* )
* 
* 
* print(
* &#x20;   "Selected model test RMSE:",
* &#x20;   round(test\_metrics\["RMSE"], 6)
* )
* 
* 
* 
* 
* \# ===== app.py =====
* 
* \# =========================================================
* \# 14. PREDICTION
* \# =========================================================
* 
* st.divider()
* 
* st.header("3. Surge Prediction")
* 
* if st.button(
* &#x20;   "Predict Surge Multiplier",
* &#x20;   type="primary",
* &#x20;   use\_container\_width=True
* ):
* 
* &#x20;   try:
* 
* &#x20;       prediction = model.predict(
* &#x20;           input\_data
* &#x20;       )\[0]
* 
* &#x20;       prediction = max(
* &#x20;           1.0,
* &#x20;           float(prediction)
* &#x20;       )
* 
* &#x20;       st.success(
* &#x20;           "Prediction completed successfully!"
* &#x20;       )
* 
* &#x20;       result\_col1, result\_col2 = st.columns(2)
* 
* &#x20;       if prediction <= 1.05:
* 
* &#x20;           category = "Normal Pricing"
* 
* &#x20;       elif prediction <= 1.25:
* 
* &#x20;           category = "Low Surge"
* 
* &#x20;       elif prediction <= 1.75:
* 
* &#x20;           category = "Moderate Surge"
* 
* &#x20;       else:
* 
* &#x20;           category = "High Surge"
* 
* 
* &#x20;       with result\_col1:
* 
* &#x20;           st.metric(
* &#x20;               "Predicted Surge Multiplier",
* &#x20;               f"{prediction:.2f}x"
* &#x20;           )
* 
* 
* &#x20;       with result\_col2:
* 
* &#x20;           st.metric(
* &#x20;               "Surge Category",
* &#x20;               category
* &#x20;           )
* 
* 
* &#x20;       st.subheader("Prediction Details")
* 
* &#x20;       st.write(
* &#x20;           f"Estimated multiplier: \*\*{prediction:.2f}x\*\*"
* &#x20;       )
* 
* &#x20;       st.write(
* &#x20;           f"Pickup: \*\*{source}\*\*"
* &#x20;       )
* 
* &#x20;       st.write(
* &#x20;           f"Destination: \*\*{destination}\*\*"
* &#x20;       )
* 
* &#x20;       st.write(
* &#x20;           f"Ride Type: \*\*{ride\_type}\*\*"
* &#x20;       )
* 
* &#x20;       st.write(
* &#x20;           f"Distance: \*\*{distance:.2f} miles\*\*"
* &#x20;       )
* 
* &#x20;       st.write(
* &#x20;           f"Date and Time: \*\*{trip\_datetime}\*\*"
* &#x20;       )
* 
* 
* &#x20;       # Store prediction in session state
* 
* &#x20;       st.session\_state\["last\_prediction"] = prediction
* 
* &#x20;       st.session\_state\["last\_category"] = category
* 
* 
* &#x20;   except Exception as error:
* 
* &#x20;       st.error(
* &#x20;           f"Prediction Error: {error}"
* &#x20;       )
* 
* &#x20;       st.exception(error)
* 
* 
* \# =========================================================
* \# 15. MODEL PERFORMANCE
* \# =========================================================
* 
* st.divider()
* 
* st.header("4. Model Performance")
* 
* if METRICS:
* 
* &#x20;   metric\_cols = st.columns(
* &#x20;       len(METRICS)
* &#x20;   )
* 
* &#x20;   for col, (metric\_name, metric\_value) in zip(
* &#x20;       metric\_cols,
* &#x20;       METRICS.items()
* &#x20;   ):
* 
* &#x20;       with col:
* 
* &#x20;           st.metric(
* &#x20;               metric\_name,
* &#x20;               f"{float(metric\_value):.5f}"
* &#x20;           )
* 
* else:
* 
* &#x20;   st.info(
* &#x20;       "Model evaluation metrics are not available."
* &#x20;   )
* 
* 
* 

