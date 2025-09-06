
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib

# Load data
df = pd.read_csv("HousingData.csv")
df["Price"] = df["MEDV"]
df.drop("MEDV", axis=1, inplace=True)

# Features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Impute NaNs with median
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
joblib.dump(imputer, 'imputer.pkl')  # Save imputer

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=29)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
joblib.dump(scaler, 'scaler.pkl')  # Save scaler

# Train model
regressor = LinearRegression()
regressor.fit(X_train_scaled, y_train)
joblib.dump(regressor, 'linear_model.pkl')  # Save model

# Verify performance
from sklearn.metrics import r2_score
X_test_scaled = scaler.transform(X_test)
y_pred = regressor.predict(X_test_scaled)
print("Test R²:", r2_score(y_test, y_pred))