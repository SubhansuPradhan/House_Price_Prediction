import os
import pandas as pd 
import numpy as np 
import joblib 

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression 
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error

os.makedirs("Model", exist_ok=True)

df = pd.read_csv("../data/housing.csv")

df = df.drop_duplicates()

x = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

num_col = x.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

cat_col = x.select_dtypes(
    include=["object"]
).columns.tolist()

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer([
    ("num", num_pipeline, num_col),
    ("cat", cat_pipeline, cat_col)
])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.20,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth = 15,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        random_state=42,
        min_samples_leaf=2
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        random_state=42,
        learning_rate=0.05
    )
}

results = []
trained_model = {}

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("model", algorithm)
    ])
    
    print(f"\nTraining {name}...")

    pipeline.fit(x_train, y_train)

    prediction = pipeline.predict(x_test)

    mae = mean_absolute_error(y_test, prediction) 
    rmse = root_mean_squared_error(y_test, prediction)
    r2 = r2_score(y_test, prediction)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2_score
    })
    trained_model[name] = pipeline

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by = "RMSE",
    ascending = True
)

print("\nModel Comparison Table")
print(results_df.to_string(index = False))

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_model[best_model_name]

print("\nBest Model: ", best_model_name)

joblib.dump(best_model, "Model/best_model.pkl")

joblib.dump(
    {
        "best_moel_name": best_model_name,
        "results": results_df,
        "feature_column": x.columns.to_list()
    },
    "Model/model_info.pkl"
)

best_perdiction = best_model.predict(x_test)

prediction_df = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": best_perdiction,
    "Error": y_test.values - best_perdiction
})

prediction_df.to_csv(
    "Model/Prediction.csv",
    index= False
)

results_df.to_csv(
    "Model/Model_Comparison.csv",
    index=False
)

print("\nModel saved successfully")
