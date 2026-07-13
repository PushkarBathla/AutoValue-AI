import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# LOAD MODEL
# ==========================================================

model = joblib.load("model/car_price_model.pkl")
encoders = joblib.load("model/encoders.pkl")

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

.block-container{

padding-top:1rem;
padding-left:3rem;
padding-right:3rem;

}

.main{

background:#F4F8FC;

}

/* Hero Card */

.hero{

background:linear-gradient(90deg,#0B4F9C,#1976D2);

padding:30px;

border-radius:20px;

color:white;

box-shadow:0px 10px 25px rgba(0,0,0,.15);

margin-bottom:25px;

}

/* Navigation */

.nav{

background:white;

padding:15px;

border-radius:15px;

box-shadow:0px 2px 10px rgba(0,0,0,.08);

margin-bottom:20px;

}

/* Metric Cards */

div[data-testid="metric-container"]{

background:white;

padding:20px;

border-radius:15px;

border:1px solid #E8EEF5;

box-shadow:0px 4px 12px rgba(0,0,0,.08);

}

/* Button */

div.stButton > button{

width:100%;

height:55px;

background:#0B4F9C;

color:white;

border:none;

border-radius:12px;

font-size:18px;

font-weight:bold;

}

div.stButton > button:hover{

background:#1565C0;

color:white;

}

/* Section Card */

.section{

# background:white;

padding:20px;

border-radius:15px;

box-shadow:0px 2px 10px rgba(0,0,0,.08);

margin-bottom:20px;

}

</style>
""",unsafe_allow_html=True)

# ==========================================================
# HERO
# ==========================================================

st.markdown("""

<div class="hero">

<h1>🚗 AutoValue AI</h1>

<h3>Machine Learning Powered Used Car Price Prediction Dashboard</h3>

Predict the resale value of your vehicle using
Machine Learning and Data Analytics.

</div>

""",unsafe_allow_html=True)

# ==========================================================
# KPI DASHBOARD
# ==========================================================

c1,c2,c3,c4=st.columns(4)

with c1:

    st.metric(
        "🚘 Cars",
        "15,411"
    )

with c2:

    st.metric(
        "📊 Features",
        "12"
    )

with c3:

    st.metric(
        "🤖 Best Model",
        "Decision Tree"
    )

with c4:

    st.metric(
        "🏆 Accuracy",
        "0.89"
    )

st.write("")

# ==========================================================
# NAVIGATION
# ==========================================================

page = st.radio(

    "",

    [

        "🏠 Dashboard",

        "🚗 Prediction",

        "📊 Analytics",

        "📁 Dataset",

        "ℹ About"

    ],

    horizontal=True

)

st.write("")
# ==========================================================
# PREDICTION PAGE
# ==========================================================

if page == "🚗 Prediction":

    st.markdown("""
    <div class="section">
    <h2>🚘 Vehicle Information</h2>
    Enter the details below to estimate the selling price.
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        brand = st.selectbox(
            "Brand",
            encoders["brand"].classes_
        )

        model_name = st.selectbox(
            "Model",
            encoders["model"].classes_
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            encoders["fuel_type"].classes_
        )

        seller_type = st.selectbox(
            "Seller Type",
            encoders["seller_type"].classes_
        )

        transmission_type = st.selectbox(
            "Transmission",
            encoders["transmission_type"].classes_
        )

    with right:

        vehicle_age = st.slider(
            "Vehicle Age",
            0,
            30,
            5
        )

        km_driven = st.number_input(
            "KM Driven",
            min_value=0,
            value=50000
        )

        mileage = st.number_input(
            "Mileage",
            min_value=0.0,
            value=18.0
        )

        engine = st.number_input(
            "Engine (CC)",
            min_value=500,
            value=1200
        )

        max_power = st.number_input(
            "Max Power (bhp)",
            min_value=20.0,
            value=80.0
        )

        seats = st.selectbox(
            "Seats",
            [2,3,4,5,6,7,8,9,10],
            index=3
        )

    current_year = datetime.now().year - 2
    year = current_year - vehicle_age

    st.write("")

    if st.button("🚗 Predict Selling Price"):

        brand_encoded = encoders["brand"].transform([brand])[0]
        model_encoded = encoders["model"].transform([model_name])[0]
        seller_encoded = encoders["seller_type"].transform([seller_type])[0]
        fuel_encoded = encoders["fuel_type"].transform([fuel_type])[0]
        transmission_encoded = encoders["transmission_type"].transform([transmission_type])[0]

        input_df = pd.DataFrame({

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

        prediction = model.predict(input_df)[0]

        st.success("Prediction Completed Successfully")

        a, b = st.columns([3,1])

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

        st.markdown("### 📋 Vehicle Summary")

        c1, c2, c3 = st.columns(3)

        with c1:

            st.info(f"""
**Brand**

{brand}

**Model**

{model_name}

**Fuel**

{fuel_type}
""")

        with c2:

            st.info(f"""
**Transmission**

{transmission_type}

**Seller**

{seller_type}

**Seats**

{seats}
""")

        with c3:

            st.info(f"""
**Mileage**

{mileage} km/l

**Engine**

{engine} cc

**Power**

{max_power} bhp
""")

        report = pd.DataFrame({

            "Brand":[brand],
            "Model":[model_name],
            "Fuel":[fuel_type],
            "Seller":[seller_type],
            "Transmission":[transmission_type],
            "Vehicle Age":[vehicle_age],
            "KM Driven":[km_driven],
            "Mileage":[mileage],
            "Engine":[engine],
            "Max Power":[max_power],
            "Seats":[seats],
            "Predicted Selling Price":[prediction]

        })

        csv = report.to_csv(index=False).encode("utf-8")

        st.download_button(

            "📥 Download Prediction Report",

            data=csv,

            file_name="prediction_report.csv",

            mime="text/csv"

        )
# ==========================================================
# ANALYTICS PAGE
# ==========================================================

elif page == "📊 Analytics":

    import os

    st.markdown("""
    <div class="section">
    <h2>📊 Analytics Dashboard</h2>
    Explore all the visualizations generated during Exploratory Data Analysis.
    </div>
    """, unsafe_allow_html=True)

    graphs = {
        "Correlation Heatmap": "Heatmap.png",
        "Feature Importance": "feature_importance.png",
        "Decision Tree : Actual vs Predicted": "ActualVsPred(DT).png",
        "Linear Regression : Actual vs Predicted": "ActualVsPred(LR).png",
        "Average Vehicle Age by Brand": "AvgAgebyBrand.png",
        "Average Selling Price": "AvgSP.png",
        "Average Selling Price by Fuel": "AvgSP_FuelType.png",
        "Most Common Cars": "mostCommonCar.png",
        "Histogram": "HistPlot.png",
        "Pair Plot": "PairPlot.png",
        "KM Driven vs Selling Price": "KmVsSP.png",
        "Max Power vs Selling Price": "MaxPowvsSP.png",
        "Manufacturing Year vs Selling Price": "YearsVsSP.png",
        "Transmission vs Selling Price": "TranmissionVsSP.png",
        "Transmission Box Plot": "SpVsTransmissionBox.png",
        "Transmission Bar Chart": "BarTranmissionVsSP.png"
    }

    graph_name = st.selectbox(
        "📈 Select Visualization",
        list(graphs.keys())
    )

    graph_path = os.path.join("graphs", graphs[graph_name])

    if os.path.exists(graph_path):

        st.image(
            graph_path,
            caption=graph_name,
            use_container_width=True
        )

    else:

        st.warning(f"{graphs[graph_name]} not found inside graphs folder.")

    st.write("")

    if st.checkbox("📷 Show All Visualizations"):

        for title, file in graphs.items():

            path = os.path.join("graphs", file)

            if os.path.exists(path):

                st.markdown(f"### {title}")

                st.image(
                    path,
                    use_container_width=True
                )

                st.write("---")

# ==========================================================
# DATASET PAGE
# ==========================================================

elif page == "📁 Dataset":

    st.markdown("""
    <div class="section">
    <h2>📁 Dataset Explorer</h2>
    Browse the dataset used for training the machine learning models.
    </div>
    """, unsafe_allow_html=True)

    try:

        df = pd.read_csv("dataset.csv")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Records", len(df))

        with c2:
            st.metric("Columns", len(df.columns))

        with c3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        st.write("")

        option = st.radio(

            "Display",

            [

                "Top 10 Records",

                "Random 10 Records",

                "Complete Dataset"

            ],

            horizontal=True

        )

        if option == "Top 10 Records":

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

        elif option == "Random 10 Records":

            st.dataframe(
                df.sample(10),
                use_container_width=True
            )

        else:

            st.dataframe(
                df,
                use_container_width=True
            )

        st.write("")

        search_brand = st.text_input("🔍 Search Brand")

        if search_brand:

            result = df[
                df["brand"].str.contains(
                    search_brand,
                    case=False
                )
            ]

            st.write(f"Found {len(result)} records")

            st.dataframe(
                result,
                use_container_width=True
            )

    except:

        st.error("Dataset file not found.")
# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ About":

    st.markdown("""
    <div class="section">
    <h2>🚗 About AutoValue AI</h2>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([2,1])

    with c1:

        st.markdown("""
### 📌 Project Overview

AutoValue AI is a Machine Learning powered web application that predicts the selling price of used cars.

The project compares multiple regression algorithms and deploys the best-performing model using Streamlit.

---

### 🎯 Objectives

- Predict Used Car Selling Price
- Perform Exploratory Data Analysis
- Compare Machine Learning Models
- Deploy the Model using Streamlit
- Build an Interactive Dashboard

---

### 📂 Dataset

**Name**

CarDekho Used Car Dataset

**Records**

15,411

**Original Features**

14

**Features Used**

12

**Target Variable**

selling_price

---

### 🤖 Machine Learning Models

✔ Linear Regression

✔ Decision Tree Regression

---

### 🏆 Best Model

Decision Tree Regression

R² Score : **0.89**
""")

    with c2:

        st.info("""
### 👨‍💻 Developer

**Pushkar**

B.Tech Computer Science Engineering

Lovely Professional University

---

### 💻 Programming Language

Python

---

### 📚 Libraries

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib
- Streamlit

---

### 🖥 IDE

Jupyter Notebook

---

### 🚀 Deployment

Streamlit
""")

    st.write("")

    st.subheader("🛠 Technologies Used")

    t1, t2, t3, t4 = st.columns(4)

    with t1:
        st.metric("Language", "Python")

    with t2:
        st.metric("Framework", "Streamlit")

    with t3:
        st.metric("ML Library", "Scikit-Learn")

    with t4:
        st.metric("Visualization", "Matplotlib")

    st.write("")

    st.subheader("📚 Dataset Source")

    st.markdown(
        "[CarDekho Used Car Dataset (Kaggle)](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data)"
    )

# ==========================================================
# DASHBOARD PAGE
# ==========================================================

elif page == "🏠 Dashboard":

    st.markdown("""
    <div class="section">
    <h2>📊 Dashboard Overview</h2>
    </div>
    """, unsafe_allow_html=True)

    d1, d2, d3 = st.columns(3)

    with d1:
        st.metric("Dataset Records", "15,411")

    with d2:
        st.metric("Features", "12")

    with d3:
        st.metric("Graphs Generated", "16")

    st.write("")

    st.subheader("📈 Project Highlights")

    st.success("✔ End-to-End Machine Learning Pipeline")

    st.success("✔ Data Cleaning & Feature Engineering")

    st.success("✔ Exploratory Data Analysis")

    st.success("✔ Model Comparison")

    st.success("✔ Decision Tree Regression Deployment")

    st.success("✔ Interactive Streamlit Dashboard")

    st.write("")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("""
### 📊 Evaluation Metrics

- MAE
- MSE
- RMSE
- R² Score
""")

    with c2:

        st.markdown("""
### 📁 Files Included

- Notebook
- Dataset
- Trained Model
- Encoders
- Graphs
- Streamlit App
- README
- requirements.txt
""")

# ==========================================================
# FOOTER
# ==========================================================

st.write("")
st.write("---")

st.markdown(
"""
<div style="text-align:center;padding:20px;">

<h2 style="color:#0B4F9C;">🚗 AutoValue AI</h2>

<h4>Machine Learning Powered Used Car Price Prediction Dashboard</h4>

<hr>

<b>Developed By</b><br>

Pushkar Bathla

<br><br>

B.Tech Computer Science Engineering

<br>

Lovely Professional University, Punjab

<br><br>

Python • Streamlit • Scikit-Learn • Pandas • NumPy • Matplotlib • Seaborn • Joblib

<br><br>

© 2026 AutoValue AI

</div>
""",
unsafe_allow_html=True
)

