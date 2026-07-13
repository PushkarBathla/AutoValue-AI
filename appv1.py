import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from datetime import datetime
# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load("model/car_price_model.pkl")
encoders = joblib.load("model/encoders.pkl")

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

# header{
# visibility:hidden;
# }

.main{

background-color:#F4F8FB;

}

.block-container{

padding-top:1.5rem;
padding-bottom:2rem;
padding-left:2rem;
padding-right:2rem;

}

h1{

color:#0B4F9C;
font-weight:bold;

}

h2,h3{

color:#0B4F9C;

}

div[data-testid="metric-container"]{

background:white;
padding:18px;
border-radius:15px;
border:1px solid #E6EEF7;
box-shadow:0px 3px 8px rgba(0,0,0,0.08);

}

div.stButton > button{

background:#0B4F9C;
color:white;
font-size:18px;
font-weight:bold;

height:55px;

border-radius:10px;

width:100%;

border:none;

}

div.stButton > button:hover{

background:#1565C0;
color:white;

}

hr{

margin-top:5px;
margin-bottom:10px;

}

</style>
""",unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🚗 AutoValue AI")

st.sidebar.markdown("---")

st.sidebar.subheader("📂 Project")

st.sidebar.write("Used Car Price Prediction Dashboard")

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Dataset")

st.sidebar.write("CarDekho Used Car Dataset")

st.sidebar.write("Records : **15,411**")

st.sidebar.write("Features Used : **12**")

st.sidebar.markdown("---")

st.sidebar.subheader("💻 Programming Language")

st.sidebar.success("Python")

st.sidebar.markdown("---")

st.sidebar.subheader("📚 Libraries")

st.sidebar.markdown("""
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib
- Streamlit
""")

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 Machine Learning Models")

st.sidebar.write("✔ Linear Regression")

st.sidebar.write("✔ Decision Tree Regression")

st.sidebar.markdown("---")

st.sidebar.subheader("🏆 Best Model")

st.sidebar.success("Decision Tree Regression")

st.sidebar.metric("R² Score","0.89")

st.sidebar.markdown("---")

st.sidebar.subheader("🖥 IDE")

st.sidebar.write("Jupyter Notebook")

st.sidebar.markdown("---")

st.sidebar.subheader("📦 Deployment")

st.sidebar.write("Streamlit")

st.sidebar.markdown("---")

st.sidebar.subheader("🔗 Dataset")

st.sidebar.markdown("[CarDekho Used Car Dataset](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data)")

# =====================================================
# HEADER
# =====================================================

st.title("🚗 AutoValue AI")

st.markdown(
"""
### Machine Learning Powered Used Car Price Prediction Dashboard

Predict the resale value of a used vehicle using **Decision Tree Regression** trained on the **CarDekho Used Car Dataset**.
"""
)

st.write("---")

# =====================================================
# DASHBOARD CARDS
# =====================================================

c1,c2,c3,c4 = st.columns(4)

with c1:

    st.metric(
        "Dataset Records",
        "15,411"
    )

with c2:

    st.metric(
        "Features",
        "12"
    )

with c3:

    st.metric(
        "Best Model",
        "Decision Tree"
    )

with c4:

    st.metric(
        "R² Score",
        "0.89"
    )

st.write("---")

st.subheader("🚘 Vehicle Information")

left,right=st.columns(2)
# =====================================================
# LEFT COLUMN
# =====================================================

with left:

    brand = st.selectbox(
        "🚘 Brand",
        encoders["brand"].classes_
    )

    model_name = st.selectbox(
        "🚗 Model",
        encoders["model"].classes_
    )

    fuel_type = st.selectbox(
        "⛽ Fuel Type",
        encoders["fuel_type"].classes_
    )

    seller_type = st.selectbox(
        "🏪 Seller Type",
        encoders["seller_type"].classes_
    )

    transmission_type = st.selectbox(
        "⚙️ Transmission",
        encoders["transmission_type"].classes_
    )

# =====================================================
# RIGHT COLUMN
# =====================================================

with right:

    vehicle_age = st.number_input(
        "📅 Vehicle Age (Years)",
        min_value=0,
        max_value=30,
        value=5
    )

    km_driven = st.number_input(
        "🛣️ Kilometers Driven",
        min_value=0,
        value=50000
    )

    mileage = st.number_input(
        "⛽ Mileage (km/l)",
        min_value=0.0,
        value=18.0
    )

    engine = st.number_input(
        "🔧 Engine Capacity (CC)",
        min_value=500,
        value=1200
    )

    max_power = st.number_input(
        "🏎️ Max Power (bhp)",
        min_value=20.0,
        value=80.0
    )

    seats = st.number_input(
        "💺 Number of Seats",
        min_value=2,
        max_value=10,
        value=5
    )

st.write("")

# =====================================================
# FEATURE ENGINEERING
# =====================================================

current_year = datetime.now().year - 2
year = current_year - vehicle_age

# =====================================================
# LABEL ENCODING
# =====================================================

brand_encoded = encoders["brand"].transform([brand])[0]

model_encoded = encoders["model"].transform([model_name])[0]

seller_encoded = encoders["seller_type"].transform([seller_type])[0]

fuel_encoded = encoders["fuel_type"].transform([fuel_type])[0]

transmission_encoded = encoders["transmission_type"].transform([transmission_type])[0]

# =====================================================
# PREDICTION BUTTON
# =====================================================

if st.button("🚗 Predict Selling Price"):

    input_data = pd.DataFrame({

        "brand":[brand_encoded],

        "model":[model_encoded],

        "vehicle_age":[vehicle_age],

        "km_driven":[km_driven],

        "seller_type":[seller_encoded],

        "fuel_type":[fuel_encoded],

        "transmission_type":[transmission_encoded],

        "mileage":[mileage],

        "engine":[engine],

        "max_power":[max_power],

        "seats":[seats],

        "year":[year]

    })

    prediction = model.predict(input_data)[0]

    st.balloons()

    st.success("Prediction Completed Successfully!")

    st.write("")

    a,b = st.columns([2,1])

    with a:

        st.metric(

            "💰 Estimated Selling Price",

            f"₹ {prediction:,.0f}"

        )

    with b:

        st.metric(

            "Manufacturing Year",

            year

        )

    st.write("---")

    st.subheader("📋 Vehicle Summary")

    col1,col2,col3 = st.columns(3)

    with col1:

        st.info(f"""
**Brand**

{brand}

**Model**

{model_name}

**Fuel**

{fuel_type}
""")

    with col2:

        st.info(f"""
**Transmission**

{transmission_type}

**Seller**

{seller_type}

**Seats**

{seats}
""")

    with col3:

        st.info(f"""
**Mileage**

{mileage} km/l

**Engine**

{engine} cc

**Power**

{max_power} bhp
""")

    st.write("---")

# =====================================================
# SAVE PREDICTION HISTORY
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if 'prediction' in locals():

    st.session_state.history.append({

        "Brand": brand,
        "Model": model_name,
        "Fuel": fuel_type,
        "Transmission": transmission_type,
        "Vehicle Age": vehicle_age,
        "Predicted Price": round(prediction,2)

    })

# =====================================================
# DOWNLOAD REPORT
# =====================================================

if 'prediction' in locals():

    report = pd.DataFrame({

        "Brand":[brand],
        "Model":[model_name],
        "Fuel Type":[fuel_type],
        "Seller Type":[seller_type],
        "Transmission":[transmission_type],
        "Vehicle Age":[vehicle_age],
        "Manufacturing Year":[year],
        "KM Driven":[km_driven],
        "Mileage":[mileage],
        "Engine":[engine],
        "Max Power":[max_power],
        "Seats":[seats],
        "Predicted Selling Price":[prediction]

    })

    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(

        label="📥 Download Prediction Report",

        data=csv,

        file_name="prediction_report.csv",

        mime="text/csv"

    )

# =====================================================
# PREDICTION HISTORY
# =====================================================

st.write("")

st.subheader("🕒 Prediction History")

if len(st.session_state.history)==0:

    st.info("No predictions made yet.")

else:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(

        history_df,

        use_container_width=True,

        hide_index=True

    )

st.write("---")

# =====================================================
# MODEL INFORMATION
# =====================================================

with st.expander("🤖 Model Information"):

    st.markdown("""

### Algorithm

Decision Tree Regression

---

### Target Variable

Selling Price

---

### Training Dataset

CarDekho Used Car Dataset

---

### Number of Records

15,411

---

### Features Used

- Brand
- Model
- Vehicle Age
- KM Driven
- Seller Type
- Fuel Type
- Transmission Type
- Mileage
- Engine
- Max Power
- Seats
- Manufacturing Year

---

### Evaluation Metrics

- Mean Absolute Error (MAE)

- Mean Squared Error (MSE)

- Root Mean Squared Error (RMSE)

- R² Score

---

### Best Model Accuracy

**R² Score : 0.89**

""")

# =====================================================
# DATASET INFORMATION
# =====================================================

with st.expander("📂 Dataset Information"):

    st.markdown("""

### Dataset Name

CarDekho Used Car Dataset

---

### Source

https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data

---

### Records

15,411

---

### Original Columns

14

---

### Features Used

12

---

### Target Variable

selling_price

""")

# =====================================================
# TECHNOLOGIES USED
# =====================================================

with st.expander("💻 Technologies Used"):

    st.markdown("""

### Programming Language

Python

---

### Libraries

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib
- Streamlit

---

### IDE

Jupyter Notebook

---

### Deployment

Streamlit

""")

st.write("---")

# =====================================================
# EDA VISUALIZATION DASHBOARD
# =====================================================

st.header("📊 Exploratory Data Analysis")

tab1, tab2, tab3 = st.tabs([
    "📈 Model Performance",
    "🚘 Vehicle Insights",
    "📊 Data Analysis"
])

# =====================================================
# TAB 1
# =====================================================

with tab1:

    st.subheader("Model Performance")

    c1, c2 = st.columns(2)

    with c1:
        st.image(
            "graphs/feature_importance.png",
            caption="Feature Importance",
            use_container_width=True
        )

    with c2:
        st.image(
            "graphs/ActualVsPred(DT).png",
            caption="Decision Tree : Actual vs Predicted",
            use_container_width=True
        )

    st.image(
        "graphs/ActualVsPred(LR).png",
        caption="Linear Regression : Actual vs Predicted",
        use_container_width=True
    )

# =====================================================
# TAB 2
# =====================================================

with tab2:

    st.subheader("Vehicle Insights")

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            "graphs/AvgAgebyBrand.png",
            caption="Average Vehicle Age by Brand",
            use_container_width=True
        )

        st.image(
            "graphs/AvgSP.png",
            caption="Average Selling Price",
            use_container_width=True
        )

        st.image(
            "graphs/AvgSP_FuelType.png",
            caption="Average Selling Price by Fuel Type",
            use_container_width=True
        )

        st.image(
            "graphs/mostCommanCar.png",
            caption="Most Common Cars",
            use_container_width=True
        )

    with c2:

        st.image(
            "graphs/TranmissionVsSP.png",
            caption="Transmission vs Selling Price",
            use_container_width=True
        )

        st.image(
            "graphs/BarTranmissionVsSP.png",
            caption="Transmission Analysis",
            use_container_width=True
        )

        st.image(
            "graphs/SpVsTransmissionBox.png",
            caption="Selling Price Distribution",
            use_container_width=True
        )

# =====================================================
# TAB 3
# =====================================================

with tab3:

    st.subheader("Data Analysis")

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            "graphs/Heatmap.png",
            caption="Correlation Heatmap",
            use_container_width=True
        )

        st.image(
            "graphs/PairPlot.png",
            caption="Pair Plot",
            use_container_width=True
        )

        st.image(
            "graphs/HistPlot.png",
            caption="Histogram Distribution",
            use_container_width=True
        )

    with c2:

        st.image(
            "graphs/KmVsSP.png",
            caption="KM Driven vs Selling Price",
            use_container_width=True
        )

        st.image(
            "graphs/MaxPowvsSP.png",
            caption="Max Power vs Selling Price",
            use_container_width=True
        )

        st.image(
            "graphs/YearvsSP.png",
            caption="Manufacturing Year vs Selling Price",
            use_container_width=True
        )

# =====================================================
# FOOTER
# =====================================================

st.write("")
st.write("---")

st.markdown(
"""
<div style='text-align:center'>

<h2 style='color:#0B4F9C;'>🚗 AutoValue AI</h2>

<h4>Machine Learning Powered Used Car Price Prediction Dashboard</h4>

Developed By

<b>Pushkar Bathla</b>

B.Tech Computer Science Engineering
Lovely Professional University, Punjab

Data Science Project • 2026

</div>
""",
unsafe_allow_html=True
)