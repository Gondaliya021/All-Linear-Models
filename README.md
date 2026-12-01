# All-Linear-Models
A collection of my all hands-on Machine Learning projects. 


# 💎 Diamond Price Prediction (Regression & Streamlit)

A machine learning regression project on the **Diamonds** dataset (`diamonds.csv`) that compares multiple regression models, evaluates **Train vs. Test** performance (to diagnose bias, variance, overfitting, and underfitting), selects the best-performing model, and serves predictions through a **Streamlit** web app.

---

## 📌 Features

- **Data Preprocessing:**
  - Splits features (`x`) and target (`price` / `y`) using an **80/20** train-test split (`random_state=42`).
  - Scales numerical features (`carat`, `depth`, `table`, `x`, `y`, `z`) using `StandardScaler`.
  - Encodes ordinal categorical features (`cut`, `color`, `clarity`) in domain order using `OrdinalEncoder`.
- **Models Compared:**
  - Linear Regression, Ridge Regression, Lasso Regression
  - Polynomial Regression (`degree=2`)
  - Decision Tree Regressor
  - Random Forest Regressor
  - Gradient Boosting Regressor, AdaBoost Regressor, XGBoost Regressor
  - K-Neighbors Regressor (`KNN`)
- **Evaluation Metrics:**
  - **MAE** (Mean Absolute Error)
  - **RMSE** (Root Mean Squared Error)
  - **R² Score** (Coefficient of Determination)
  - Compares **Train vs. Test** scores to check for overfitting (high variance) and underfitting (high bias).
- **Interactive Streamlit App:**
  - Predicts diamond prices from user-selected physical attributes and 4Cs characteristics.
  - Uses `@st.cache_resource` so models train once per session and predictions run instantaneously.

---

## 📂 Project Structure

```text
diamond-price-prediction/
├── diamond_app.py          # Single-file training, evaluation, and Streamlit app
├── diamonds.csv            # Dataset (place in project root)
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
