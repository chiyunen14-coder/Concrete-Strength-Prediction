print("HELLO")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# =========================
# 1. Load dataset
# =========================

df = pd.read_csv(
    "/Users/wangjiyun/Desktop/Concrete_AI_Project/cement_slump.csv"
)

# =========================
# 2. Dataset information
# =========================

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print(df.head())

# =========================
# 3. Select features and target
# =========================

X = df[
    [
        "Cement",
        "Slag",
        "Fly ash",
        "Water",
        "SP",
        "Coarse Aggr.",
        "Fine Aggr."
    ]
]

y = df["Compressive Strength (28-day)(Mpa)"]

# =========================
# 4. Define models
# =========================

models = {

    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "ANN (7-64-32-16-1)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32, 16),
            random_state=42,
            max_iter=5000,
            alpha=0.001
        ))
    ])
}

# =========================
# 5. 5-Fold Cross Validation
# =========================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

rows = []

for name, model in models.items():

    result = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error"
        }
    )

    rows.append({

        "Model": name,

        "Mean R2":
            round(result["test_r2"].mean(), 3),

        "Mean RMSE (MPa)":
            round(np.sqrt(-result["test_mse"]).mean(), 3),

        "Mean MAE (MPa)":
            round((-result["test_mae"]).mean(), 3),

        "Mean Fit Time (s)":
            round(result["fit_time"].mean(), 4)
    })

cv_results = pd.DataFrame(rows)

print("\n===== 5-Fold Cross-Validation Results =====")
print(cv_results)

# =========================
# 6. Hold-out Test
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

test_rows = []

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    test_rows.append({

        "Model": name,

        "Test R2":
            round(r2_score(y_test, prediction), 3),

        "Test RMSE (MPa)":
            round(np.sqrt(mean_squared_error(y_test, prediction)), 3),

        "Test MAE (MPa)":
            round(mean_absolute_error(y_test, prediction), 3)
    })

test_results = pd.DataFrame(test_rows)

print("\n===== Hold-out Test Results =====")
print(test_results)

# =========================
# 7. ANN Scatter Plot
# =========================

ann_model = models["ANN (7-64-32-16-1)"]

ann_model.fit(X_train, y_train)

y_pred = ann_model.predict(X_test)

plt.figure(figsize=(7,7))

plt.scatter(y_test, y_pred)

# Ideal line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

plt.xlabel("Actual Strength (MPa)")
plt.ylabel("Predicted Strength (MPa)")

plt.title(
    "ANN: Actual vs Predicted Concrete Strength"
)

plt.show()

# =========================
# 8. Model Comparison Bar Chart
# =========================

models_name = [
    "Linear Regression",
    "ANN"
]

r2_scores = [
    0.853,
    0.915
]

plt.figure(figsize=(6,4))

plt.bar(models_name, r2_scores)

plt.ylabel("Mean R²")

plt.title("Model Performance Comparison")

plt.ylim(0,1)

plt.show()

# =========================
# 9. Linear Regression Line Plot
# =========================

X_simple = df[["Cement"]]

y_simple = df["Compressive Strength (28-day)(Mpa)"]

lr = LinearRegression()

lr.fit(X_simple, y_simple)

y_line = lr.predict(X_simple)

plt.figure(figsize=(7,5))

plt.scatter(X_simple, y_simple)

plt.plot(X_simple, y_line)

plt.xlabel("Cement")

plt.ylabel("Strength (MPa)")

plt.title(
    "Linear Regression: Cement vs Strength"
)

plt.show()
