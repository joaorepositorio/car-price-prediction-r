# Used Car Price Prediction – Northern Germany (R)

Supervised machine learning project that predicts the price of used cars listed for sale in northern Germany.

Group project for **Forecasting Models**, MSc in Data Science, ISCTE – University Institute of Lisbon (2026/27).
Authors: Diogo Ventura, Francisco Sebadelhe, Inês Batista, João Martins, Maria Costa.

## Data

`BD_Carros_Alemanha_Norte.csv.gz`: 8,000 car listings (brand, model, mileage, power, fuel, gearbox, age, previous owners, etc.).
After cleaning, **7,404 cars** remain. The steps were:
- removing 88 duplicate rows
- handling missing values (median imputation and an "unknown" category where it made sense)
- removing price outliers

## Approach (CRISP-DM, 10 stages)

1. Business understanding and variable selection, with statistical justification
2. Data cleaning: duplicates, missing values, outliers
3. Descriptive analysis
4. Correlation analysis. The strongest drivers of price are power (r = 0.64) and mileage (r = −0.57).
5. Pre-processing and feature engineering
6. Train/test split (70% / 30%)
7. Modelling with 10-fold cross-validation using `caret`:
   - multiple linear regression
   - regression tree
   - bagging
   - random forest
   - gradient boosting (GBM)
8. Validation of the chosen model
9. Evaluation on the test set
10. Critical interpretation of the results

## Results

The selected model is a **tuned GBM** (1,000 trees, depth 7):

| | RMSE (€) | MAE (€) | R² |
|---|---|---|---|
| Cross-validation (train) | 6,572 | 4,321 | 0.947 |
| **Test set** | **6,902** | **4,357** | **0.941** |

- The model explains **94% of price variation** on cars it never saw.
- The typical error is about 9.7% of the average price (€44,900).
- Test results are very close to cross-validation, so there is no significant overfitting.
- For comparison, multiple linear regression reached R² = 0.86.

## How to run

Open `car_price_prediction.R` in RStudio, with the data file in the same folder, and run it from top to bottom.
Main packages: `caret`, `gbm`, `ranger`, `rpart`, `ggplot2`, `corrplot`, `psych`, `car`.

> Code comments are in Portuguese.
