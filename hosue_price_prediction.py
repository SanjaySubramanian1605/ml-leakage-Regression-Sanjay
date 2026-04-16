# 🏠 House Price Prediction using Linear Regression

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 🔹 Task 1: Create Dataset


np.random.seed(42)

n = 100  # number of records

data = pd.DataFrame({
    'area_sqft': np.random.randint(500, 3000, n),
    'num_bedrooms': np.random.randint(1, 5, n),
    'age_years': np.random.randint(0, 30, n)
})

# Create target with some pattern + noise
data['price_lakhs'] = (
    data['area_sqft'] * 0.05 +
    data['num_bedrooms'] * 10 -
    data['age_years'] * 0.3 +
    np.random.normal(0, 5, n)
)

# Features and target
X = data[['area_sqft', 'num_bedrooms', 'age_years']]
y = data['price_lakhs']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Print intercept and coefficients
print("=== Model Parameters ===")
print("Intercept:", model.intercept_)
print("Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")

# Predictions
y_pred = model.predict(X_test)

# Display first 5 actual vs predicted
print("\n=== Actual vs Predicted (First 5) ===")
for actual, pred in list(zip(y_test.values, y_pred))[:5]:
    print(f"Actual: {actual:.2f}, Predicted: {pred:.2f}")

# 🔹 Task 2: Evaluation Metrics


mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n=== Model Evaluation ===")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Explanation:
# MAE shows the average absolute error between predicted and actual values.
# RMSE penalizes larger errors more heavily, giving insight into model accuracy.
# R² indicates how well the model explains variance (closer to 1 is better).


# 🔹 Task 3: Residual Analysis


residuals = y_test - y_pred

plt.figure()
plt.hist(residuals, bins=15)
plt.title("Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.show()

# Explanation:
# A residual is the difference between actual and predicted value.
# If residuals are normally distributed around zero, the model is well-fitted.
# Any skewness or pattern suggests model bias or missing features.