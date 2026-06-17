import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from xgboost import plot_importance

# Load dataset
df = pd.read_csv("posa_shaktoi.csv")

# Replace invalid zeros with NaN
cols = ["glucose_conc","diastolic_bp","thickness","insulin","bmi"]
df[cols] = df[cols].replace(0, np.nan)

# Features and target
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Imputation
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train XGBoost
model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# Feature Importance Plot
plt.figure(figsize=(8,6))
plot_importance(model)
plt.title("Feature Importance")
plt.show()

# Numerical Feature Importance
feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df)
