import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load dataset (FIXED PATH)
df = pd.read_csv(r"C:\Users\DESKTOP\OneDrive\Desktop\python\ML\train.csv")

# Select numerical features only
df = df.select_dtypes(include=['int64', 'float64']).dropna()

# Separate features and target
X = df.drop("SalePrice", axis=1)
Y = df["SalePrice"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

# Train the model
model.fit(X_train_scaled, y_train)

# Predict
predictions = model.predict(X_test_scaled)

# Evaluate
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("MSE:", mse)
print("R2 Score:", r2)
