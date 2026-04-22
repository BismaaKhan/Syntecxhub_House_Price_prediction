import pandas as pd

print(" House Price Prediction Project")

# LOAD & EXPLORE DATA

data = pd.read_csv("Housing.csv")

print("\n Dataset Loaded Successfully!\n")

print("First 5 Rows:")
print(data.head())

print("\n Dataset Info:")
print(data.info())

# CLEAN DATA

data.replace({
    "yes": 1,
    "no": 0
}, inplace=True)

# Convert furnishing status (categorical → numeric)
data["furnishingstatus"] = data["furnishingstatus"].map({
    "furnished": 2,
    "semi-furnished": 1,
    "unfurnished": 0
})

# Check missing values
print("\n🔹 Missing Values:")
print(data.isnull().sum())

# Remove missing data
data = data.dropna()

# FEATURE SELECTION

X = data.drop("price", axis=1)
y = data["price"]

# TRAIN / TEST SPLIT

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TRAIN LINEAR REGRESSION MODEL

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("\n Model Training Completed!")

# 6. PREDICTIONS

y_pred = model.predict(X_test)

print("\n Sample Predictions:")
print("Predicted:", y_pred[:5])
print("Actual   :", y_test[:5].values)

# EVALUATION

from sklearn.metrics import mean_squared_error, r2_score

import numpy as np

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n Model Performance:")
print("RMSE:", rmse)
print("R2 Score:", r2)

# INTERPRET COEFFICIENTS

print("\n📌 Feature Coefficients:")

for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")

print("\n Interpretation:")
print("Positive value → increases price")
print("Negative value → decreases price")

# 9. SAVE MODEL

import joblib

joblib.dump(model, "house_price_model.pkl")

print("\n Model Saved Successfully!")

print("\n Project Completed!")
