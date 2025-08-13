# app.py

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
from sklearn.metrics import mean_squared_error, r2_score

# Check for statsmodels availability
try:
    import statsmodels.api as sm
    STATS_MODELS_AVAILABLE = True
except ModuleNotFoundError:
    STATS_MODELS_AVAILABLE = False

# ------------------ Load Data & Model ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/boston.csv")
    return df

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

df = load_data()
model = load_model()

# ------------------ App Title ------------------
st.set_page_config(page_title="Boston Housing Price Predictor", layout="wide")
st.title("🏠 Boston Housing Price Predictor")
st.markdown("""
This interactive application allows you to:
- Explore the **Boston Housing dataset**
- Visualize important features
- Predict house prices using a trained machine learning model
- View model performance
""")

# ------------------ Sidebar ------------------
st.sidebar.title("🔍 Navigation")
section = st.sidebar.radio("Go to section:", ["Data Exploration", "Visualizations", "Model Prediction", "Model Performance"])

# ------------------ Section: Data Exploration ------------------
if section == "Data Exploration":
    st.header("📊 Data Overview")
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    st.write("### Dataset Shape")
    st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    st.write("### Data Types")
    st.write(df.dtypes)

    st.write("### Filter Columns")
    selected_cols = st.multiselect("Select columns to view", df.columns.tolist(), default=df.columns.tolist())
    st.dataframe(df[selected_cols])

# ------------------ Section: Visualizations ------------------
elif section == "Visualizations":
    st.header("📈 Visualizations")

    plot_type = st.selectbox("Choose plot type", ["Histogram", "Scatter Plot", "Box Plot"])

    if plot_type == "Histogram":
        feature = st.selectbox("Select feature for histogram", df.columns[:-1])
        fig = px.histogram(df, x=feature, nbins=30, title=f"Histogram of {feature}")
        st.plotly_chart(fig)

    elif plot_type == "Scatter Plot":
        x_axis = st.selectbox("X-axis", df.columns[:-1])
        y_axis = st.selectbox("Y-axis", df.columns[:-1], index=len(df.columns)-2)
        fig = px.scatter(df, x=x_axis, y=y_axis, title=f"Scatter Plot: {x_axis} vs {y_axis}")
        st.plotly_chart(fig)

    elif plot_type == "Box Plot":
        feature = st.selectbox("Select feature for box plot", df.columns[:-1])
        fig = px.box(df, y=feature, title=f"Box Plot of {feature}")
        st.plotly_chart(fig)

# ------------------ Section: Model Prediction ------------------
elif section == "Model Prediction":
    st.header("🏡 Predict Housing Price")

    st.markdown("Enter the property details below to predict the price (in $1000's):")

    # Create input widgets for each feature
    user_input = {}
    for col in df.columns[:-1]:
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        mean_val = float(df[col].mean())
        user_input[col] = st.number_input(f"{col}", min_value=min_val, max_value=max_val, value=mean_val, step=0.1)

    if st.button("Predict Price"):
        input_df = pd.DataFrame([user_input])
        prediction = model.predict(input_df)[0]
        st.success(f"💰 Predicted House Price: **${prediction:.2f}k**")

# ------------------ Section: Model Performance ------------------
elif section == "Model Performance":
    st.header("📉 Model Performance")

    X = df.drop('MEDV', axis=1)
    y_true = df['MEDV']
    y_pred = model.predict(X)

    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    st.write("### Evaluation Metrics")
    st.metric("R² Score", f"{r2:.4f}")
    st.metric("RMSE", f"{rmse:.2f}")

    # Scatter plot: actual vs predicted
    st.write("### Actual vs Predicted Prices")
    scatter_df = pd.DataFrame({'Actual': y_true, 'Predicted': y_pred})

    if STATS_MODELS_AVAILABLE:
        fig = px.scatter(scatter_df, x='Actual', y='Predicted', trendline="ols",
                         title="Actual vs Predicted MEDV")
    else:
        st.warning("⚠️ 'statsmodels' is not installed. Install it with `pip install statsmodels` to view the OLS trendline.")
        fig = px.scatter(scatter_df, x='Actual', y='Predicted',
                         title="Actual vs Predicted MEDV (No Trendline)")

    st.plotly_chart(fig)

    # Residual plot
    st.write("### Residual Plot")
    residuals = y_true - y_pred
    fig_resid = px.scatter(x=y_pred, y=residuals,
                           labels={'x': 'Predicted', 'y': 'Residuals'},
                           title="Residuals vs Predicted")
    st.plotly_chart(fig_resid)
