"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import PolynomialFeatures

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Data
df = pd.read_csv('diamonds.csv')

x = df.drop(columns=["price"])
y = df["price"]

# Split Data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

print(f"x_train shape: {x_train.shape}")
print(f"x_test shape: {x_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}\n")

# --- STEP 1: SPLIT NUMERICAL AND CATEGORICAL ---
num_train = x_train.drop(columns=['cut', 'color', 'clarity'])
num_test = x_test.drop(columns=['cut', 'color', 'clarity'])

cat_train = x_train[['cut', 'color', 'clarity']]
cat_test = x_test[['cut', 'color', 'clarity']]

# --- STEP 2: SCALING NUMERICAL DATA ---
scaler = StandardScaler()
num_train_s = scaler.fit_transform(num_train)
num_train_s = pd.DataFrame(num_train_s, columns=num_train.columns, index=num_train.index)

num_test_s = scaler.transform(num_test)
num_test_s = pd.DataFrame(num_test_s, columns=num_test.columns, index=num_test.index)

# --- STEP 3: ENCODING CATEGORICAL DATA ---
Encoder = OrdinalEncoder(categories=[
    ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    ['J', 'I', 'H', 'G', 'F', 'E', 'D'],
    ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']
])

cat_train_e = Encoder.fit_transform(cat_train)
cat_train_e = pd.DataFrame(cat_train_e, columns=['cut', 'color', 'clarity'], index=cat_train.index)

cat_test_e = Encoder.transform(cat_test)
cat_test_e = pd.DataFrame(cat_test_e, columns=['cut', 'color', 'clarity'], index=cat_test.index)

# --- STEP 4: COMBINE DATA ---
x_train_new = num_train_s.join(cat_train_e)
x_test_new = num_test_s.join(cat_test_e)
 
# --- STEP 5: TRAIN INLINE MODELS (ALIGNED WITH YOUR SIR'S PATTERN) ---

# Linear Models
liner = LinearRegression()
liner_model = liner.fit(x_train_new, y_train)

ridge = Ridge(alpha=2.0)
ridge_model = ridge.fit(x_train_new, y_train)
 
lasso = Lasso(alpha=0.5, max_iter=2000) 
lasso_model = lasso.fit(x_train_new, y_train)

degree = 2
poly_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
poly_model.fit(x_train_new, y_train)

# ----------------------------------------------------------------------------------

# Tree & Ensemble Models
DecisionTree = DecisionTreeRegressor(random_state=42)
DT_model = DecisionTree.fit(x_train_new, y_train)

RandomForest = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
RF_model = RandomForest.fit(x_train_new, y_train)

Gradient_Boosting = GradientBoostingRegressor(random_state=42)
GB_model = Gradient_Boosting.fit(x_train_new, y_train)

AdaBoost = AdaBoostRegressor(random_state=42)
AD_model = AdaBoost.fit(x_train_new, y_train)

KNN = KNeighborsRegressor(n_jobs=-1)
Knn_model = KNN.fit(x_train_new, y_train)

# Optional: XGBoost (Included in your imports, adding here for completeness)
xgb = XGBRegressor(random_state=42, n_jobs=-1)
xgb_model = xgb.fit(x_train_new, y_train)



# Note on SVR: SVR scales terribly on 40,000+ records. 
# It is excluded from fitting here to prevent your local computer from freezing.

# --- STEP 6: EVALUATING ALL MODELS ACCORDINGLY ---
all_models = {
    "Linear Regression": liner_model,
    "Ridge Regression": ridge_model,
    "Lasso Regression": lasso_model,
    "Decision Tree": DT_model,
    "Random Forest": RF_model,
    "Gradient Boosting": GB_model,
    "AdaBoost": AD_model,
    "KNN Regressor": Knn_model,
    "XGBoost": xgb_model
}

print("--- MODEL TESTING SCORES ---")
for name, model_obj in all_models.items():
    y_pred = model_obj.predict(x_test_new)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n{name} Evaluation:")
    print(f"  MAE: {mae:.2f} | RMSE: {rmse:.2f} | R² Score: {r2:.4f}")
# overfitting 
# underfitting
# bais
# variyance     

import streamlit as st

st.write("hello")"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

MODEL_PATH = "best_diamond_model.joblib"
SCALER_PATH = "scaler.joblib"
ENCODER_PATH = "ordinal_encoder.joblib"
DATA_PATH = "diamonds.csv"


def train_and_evaluate(csv_path: str = DATA_PATH):
  df = pd.read_csv(csv_path)
  if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

  x = df.drop(columns=["price"])
  y = df["price"]

  x_train, x_test, y_train, y_test = train_test_split(
      x, y, test_size=0.2, random_state=42
  )

  cat_cols = ["cut", "color", "clarity"]
  num_cols = [col for col in x_train.columns if col not in cat_cols]

  scaler = StandardScaler()
  num_train_s = pd.DataFrame(
      scaler.fit_transform(x_train[num_cols]),
      columns=num_cols,
      index=x_train.index,
  )
  num_test_s = pd.DataFrame(
      scaler.transform(x_test[num_cols]),
      columns=num_cols,
      index=x_test.index,
  )

  encoder = OrdinalEncoder(
      categories=[
          ["Fair", "Good", "Very Good", "Premium", "Ideal"],
          ["J", "I", "H", "G", "F", "E", "D"],
          ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
      ]
  )
  cat_train_e = pd.DataFrame(
      encoder.fit_transform(x_train[cat_cols]),
      columns=cat_cols,
      index=x_train.index,
  )
  cat_test_e = pd.DataFrame(
      encoder.transform(x_test[cat_cols]),
      columns=cat_cols,
      index=x_test.index,
  )

  x_train_new = pd.concat([num_train_s, cat_train_e], axis=1)
  x_test_new = pd.concat([num_test_s, cat_test_e], axis=1)

  all_models = {
      "Linear Regression": LinearRegression().fit(x_train_new, y_train),
      "Ridge Regression": Ridge(alpha=2.0).fit(x_train_new, y_train),
      "Lasso Regression": Lasso(alpha=0.5, max_iter=2000).fit(
          x_train_new, y_train
      ),
      "Polynomial Regression (deg=2)": make_pipeline(
          PolynomialFeatures(degree=2), LinearRegression()
      ).fit(x_train_new, y_train),
      "Decision Tree": DecisionTreeRegressor(random_state=42).fit(
          x_train_new, y_train
      ),
      "Random Forest": RandomForestRegressor(
          n_estimators=50, random_state=42, n_jobs=-1
      ).fit(x_train_new, y_train),
      "Gradient Boosting": GradientBoostingRegressor(random_state=42).fit(
          x_train_new, y_train
      ),
      "AdaBoost": AdaBoostRegressor(random_state=42).fit(
          x_train_new, y_train
      ),
      "KNN Regressor": KNeighborsRegressor(n_jobs=-1).fit(
          x_train_new, y_train
      ),
      "XGBoost": XGBRegressor(random_state=42, n_jobs=-1).fit(
          x_train_new, y_train
      ),
  }

  rows = []
  for name, model in all_models.items():
    y_tr_pred = model.predict(x_train_new)
    y_te_pred = model.predict(x_test_new)
    rows.append({
        "Model": name,
        "Train_R2": round(r2_score(y_train, y_tr_pred), 4),
        "Test_R2": round(r2_score(y_test, y_te_pred), 4),
        "Train_MAE": round(mean_absolute_error(y_train, y_tr_pred), 2),
        "Test_MAE": round(mean_absolute_error(y_test, y_te_pred), 2),
        "Train_RMSE": round(
            float(np.sqrt(mean_squared_error(y_train, y_tr_pred))), 2
        ),
        "Test_RMSE": round(
            float(np.sqrt(mean_squared_error(y_test, y_te_pred))), 2
        ),
    })

  results_df = pd.DataFrame(rows).sort_values(by="Test_R2", ascending=False)
  best_name = results_df.iloc[0]["Model"]
  best_model = all_models[best_name]

  joblib.dump(best_model, MODEL_PATH)
  joblib.dump(scaler, SCALER_PATH)
  joblib.dump(encoder, ENCODER_PATH)

  return best_model, scaler, encoder, best_name, results_df


@st.cache_resource
def get_pipeline_artifacts(csv_path: str = DATA_PATH):
  return train_and_evaluate(csv_path)


# --- STREAMLIT UI ---
st.set_page_config(
    page_title="Diamond Price Predictor",
    page_icon="💎",
    layout="centered",
)

st.title("💎 Diamond Price Predictor")
st.write("Single-file training + prediction app for `diamonds.csv`.")

if not os.path.exists(DATA_PATH):
  st.error(
      f"`{DATA_PATH}` not found in the current folder. Place `diamonds.csv` next"
      " to this script and run again."
  )
  st.stop()

with st.spinner("Training & evaluating models (cached after first run)..."):
  model, scaler, encoder, best_name, results_df = get_pipeline_artifacts(
      DATA_PATH
  )

with st.expander("View Model Comparison (Train vs. Test)"):
  st.info(f"Best Model Selected: **{best_name}**")
  st.dataframe(results_df, use_container_width=True, hide_index=True)

st.subheader("Predict Diamond Price")
col1, col2 = st.columns(2)

with col1:
  carat = st.number_input(
      "Carat", min_value=0.05, max_value=10.0, value=0.70, step=0.01
  )
  depth = st.number_input(
      "Depth (%)", min_value=40.0, max_value=80.0, value=61.5, step=0.1
  )
  table = st.number_input(
      "Table", min_value=40.0, max_value=100.0, value=57.0, step=0.1
  )
  x_dim = st.number_input(
      "Length x (mm)", min_value=0.0, max_value=15.0, value=5.70, step=0.01
  )
  y_dim = st.number_input(
      "Width y (mm)", min_value=0.0, max_value=15.0, value=5.70, step=0.01
  )
  z_dim = st.number_input(
      "Depth z (mm)", min_value=0.0, max_value=15.0, value=3.50, step=0.01
  )

with col2:
  cut = st.selectbox(
      "Cut", ["Fair", "Good", "Very Good", "Premium", "Ideal"], index=4
  )
  color = st.selectbox(
      "Color", ["J", "I", "H", "G", "F", "E", "D"], index=3
  )
  clarity = st.selectbox(
      "Clarity",
      ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
      index=3,
  )

if st.button("Predict Price", type="primary", use_container_width=True):
  num_cols = ["carat", "depth", "table", "x", "y", "z"]
  cat_cols = ["cut", "color", "clarity"]

  num_df = pd.DataFrame(
      [[carat, depth, table, x_dim, y_dim, z_dim]], columns=num_cols
  )
  cat_df = pd.DataFrame([[cut, color, clarity]], columns=cat_cols)

  num_scaled = pd.DataFrame(scaler.transform(num_df), columns=num_cols)
  cat_encoded = pd.DataFrame(encoder.transform(cat_df), columns=cat_cols)

  features = pd.concat([num_scaled, cat_encoded], axis=1)
  pred = float(model.predict(features)[0])

  st.success(f"Estimated Diamond Price: **${pred:,.2f}**")