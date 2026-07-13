import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from datetime import datetime

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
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

# header{
# visibility:hidden;
# }

.block-container{
padding-top:1rem;
padding-left:2rem;
padding-right:2rem;
padding-bottom:2rem;
}

.main{
background:#F5F7FB;
}


section[data-testid="stSidebar"] *{
color:white;
}

div[data-testid="metric-container"]{
background:white;
padding:18px;
border-radius:15px;
border:1px solid #E5EAF2;
box-shadow:0 4px 12px rgba(0,0,0,.08);
}

.hero{
padding:35px;
border-radius:18px;
background: linear-gradient(90deg, #062b54, #0f467d);
color:white;
margin-bottom:20px;
box-shadow:0 6px 18px rgba(0,0,0,.15);
}

.card{
# background:white;
padding:20px;
border-radius:15px;
box-shadow:0 4px 12px rgba(0,0,0,.08);
margin-bottom:20px;
}

.big-title{
font-size:42px;
font-weight:700;
margin-bottom:10px;
}

.sub-title{
font-size:20px;
}

div.stButton > button{
width:100%;
height:55px;
background:#0B4F9C;
color:white;
font-size:18px;
font-weight:bold;
border-radius:10px;
border:none;
}

div.stButton > button:hover{
background:#1565C0;
color:white;
}

hr{
margin-top:15px;
margin-bottom:15px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🚗 AutoValue AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(

"Navigation",

[
"🏠 Dashboard",
"🚗 Prediction",
"📊 Analytics",
"📁 Dataset Explorer"
]

)

st.sidebar.markdown("---")

st.sidebar.subheader("📌 Project")

st.sidebar.write("Machine Learning Powered Used Car Price Prediction Dashboard")

st.sidebar.markdown("---")

st.sidebar.subheader("📂 Dataset")

st.sidebar.write("CarDekho Used Car Dataset(Kaggle)")
st.sidebar.write("Source: https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data")

st.sidebar.write("📄 Records : 15,411")

st.sidebar.write("📊 Features Used : 12")

st.sidebar.markdown("---")

st.sidebar.subheader("💻 Programming Language")

st.sidebar.success("Python")

st.sidebar.markdown("---")

st.sidebar.subheader("📚 Libraries")

st.sidebar.markdown("""

✔ Pandas

✔ NumPy

✔ Matplotlib

✔ Seaborn

✔ Scikit-Learn

✔ Joblib

✔ Streamlit

""")

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 Models")

st.sidebar.metric(
"Linear Regression",
"0.8000"
)

st.sidebar.metric(
"Decision Tree ⭐",
"0.8963"
)

st.sidebar.markdown("---")

st.sidebar.subheader("🏆 Best Model")

st.sidebar.success("Decision Tree Regression")

st.sidebar.metric(
"Final R² Score",
"89.63%"
)

st.sidebar.markdown("---")

st.sidebar.subheader("👨‍💻 Developer")

st.sidebar.write("Pushkar Bathla")

st.sidebar.write("B.Tech Computer Science Engineering")

st.sidebar.write("Lovely Professional University, Punjab")

st.sidebar.markdown("---")

st.sidebar.caption("AutoValue AI")
# ==========================================================
# DASHBOARD PAGE
# ==========================================================

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">

    <div class="big-title">
    🚗 AutoValue AI
    </div>

    <div class="sub-title">
    Machine Learning Powered Used Car Price Prediction Dashboard
    </div>

    <br>

    Predict the resale value of used vehicles using Machine Learning,
    Data Analytics and Decision Tree Regression.

    </div>
    """, unsafe_allow_html=True)

    # ======================================================
    # KPI CARDS
    # ======================================================

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric(
            "📄 Dataset Records",
            "15,411"
        )

    with k2:
        st.metric(
            "📊 Features Used",
            "12"
        )

    with k3:
        st.metric(
            "🤖 Models",
            "2"
        )

    with k4:
        st.metric(
            "🏆 Best R²",
            "0.8963"
        )

    st.write("")

    # ======================================================
    # MODEL COMPARISON CARDS
    # ======================================================

    st.subheader("🤖 Model Performance")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("""
        <div class="card">

        <h3>📈 Linear Regression</h3>

        <hr>

        <b>R² Score</b> : 80.00%
        <br><br>

        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="card">

        <h3>🏆 Decision Tree Regression</h3>

        <hr>

        <b>R² Score</b> : 89.63%

        <br><br>


        <span style="color:green;font-size:18px;">
        ✔ Selected Model
        </span>

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # ======================================================
    # MODEL COMPARISON TABLE
    # ======================================================

    st.subheader("📋 Model Comparison")

    comparison = pd.DataFrame({

        "Model":[
            "Linear Regression",
            "Decision Tree Regression"
        ],

        "R² Score":[
            0.8000,
            0.8963
        ],

        "MAE":[
            177718,
            117866
        ],

        "RMSE":[
            387994,
            279412
        ]

    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.success("""

🏆 Final Selected Model : Decision Tree Regression

Reason for Selection

✔ Highest R² Score

✔ Lowest MAE

✔ Lowest RMSE

✔ Better Generalization

✔ Best Overall Prediction Accuracy

""")

    st.write("")
    # ======================================================
    # R² SCORE COMPARISON GRAPH
    # ======================================================

    st.subheader("📈 R² Score Comparison")

    fig, ax = plt.subplots(figsize=(5,4))
    plt.style.use('fivethirtyeight')
    models = ["Linear Regression", "Decision Tree"]
    scores = [0.8000, 0.8963]
    color={'yellow','green'}
    
    bars = ax.bar(models, scores,color=color,alpha=0.5)
    
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² Score")
    ax.set_xlabel("Model")
    ax.set_title("Model Performance Comparison")

    for bar in bars:

        ax.text(

            bar.get_x() + bar.get_width()/2,

            bar.get_height() + 0.02,

            f"{bar.get_height():.3f}",

            ha="center",

            fontsize=10,

            fontweight="bold"

        )

    st.pyplot(fig)

    st.write("---")

    # ======================================================
    # DASHBOARD HIGHLIGHTS
    # ======================================================

    st.subheader("⭐ Key Visualizations")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            "graphs/ActualVsPred(DT).png",
            caption="Feature Importance",
            use_container_width=True
        )

        st.image(
            "graphs/Heatmap.png",
            caption="Decision Tree : Actual vs Predicted",
            use_container_width=True
        )

    with col2:

        st.image(
            "graphs/feature_importance.png",
            caption="Correlation Heatmap",
            use_container_width=True
        )

        st.image(
            "graphs/AvgSP.png",
            caption="Selling Price Distribution",
            use_container_width=True
        )

    st.write("---")

    # ======================================================
    # PROJECT WORKFLOW
    # ======================================================

    st.subheader("⚙ Project Workflow")

    workflow = pd.DataFrame({

        "Step":[

            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8

        ],

        "Process":[

            "Dataset Collection",

            "Data Cleaning",

            "Exploratory Data Analysis",

            "Feature Engineering",

            "Model Training",

            "Model Evaluation",

            "Model Selection",

            "Streamlit Deployment"

        ]

    })

    st.dataframe(

        workflow,

        use_container_width=False,

        hide_index=True

    )

    st.write("---")

    # ======================================================
    # DATASET SUMMARY
    # ======================================================

    st.subheader("📂 Dataset Summary")

    d1, d2, d3, d4 = st.columns(4)

    with d1:
        st.metric("Rows", "15,411")

    with d2:
        st.metric("Columns", "14")

    with d3:
        st.metric("Target", "selling_price")

    with d4:
        st.metric("Missing Values", "0")

    st.write("---")

    # ======================================================
    # PROJECT OVERVIEW
    # ======================================================

    st.subheader("📌 Project Overview")

    st.markdown("""

AutoValue AI is a Machine Learning based web application developed to estimate the selling price of used cars.

The project utilizes the **CarDekho Used Car Dataset** and compares **Linear Regression** with **Decision Tree Regression**.

After evaluating multiple performance metrics, the Decision Tree model was selected due to its superior prediction accuracy and lower error values.

The trained model has been deployed using **Streamlit**, providing users with an interactive interface for real-time car price prediction.

""")

    st.write("---")

    # ======================================================
    # PROJECT OBJECTIVES
    # ======================================================

    st.subheader("🎯 Project Objectives")

    st.success("✔ Predict the selling price of used cars.")

    st.success("✔ Perform Exploratory Data Analysis (EDA).")

    st.success("✔ Compare Linear Regression and Decision Tree Regression.")

    st.success("✔ Select the best-performing Machine Learning model.")

    st.success("✔ Deploy the trained model using Streamlit.")

    st.success("✔ Provide an interactive dashboard for users.")

# ==========================================================
# PREDICTION PAGE
# ==========================================================

elif page == "🚗 Prediction":
    st.title("🚗 Used Car Price Prediction")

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
            "Mileage (km/l)",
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

        st.balloons()

        st.success("Prediction Completed Successfully")

        p1, p2 = st.columns([3,1])

        with p1:

            st.metric(
                "💰 Estimated Selling Price",
                f"₹ {prediction:,.0f}"
            )

        with p2:

            st.metric(
                "Manufacturing Year",
                year
            )

        if prediction < 300000:

            resale = "⭐ Fair Resale Value"

        elif prediction < 700000:

            resale = "⭐⭐⭐⭐ Good Resale Value"

        else:

            resale = "⭐⭐⭐⭐⭐ Excellent Resale Value"

        st.info(resale)

        st.write("---")

        st.subheader("📋 Vehicle Summary")

        s1, s2, s3 = st.columns(3)

        with s1:

            st.info(f"""

**Brand**

{brand}

**Model**

{model_name}

**Fuel**

{fuel_type}

""")

        with s2:

            st.info(f"""

**Transmission**

{transmission_type}

**Seller Type**

{seller_type}

**Vehicle Age**

{vehicle_age} Years

""")

        with s3:

            st.info(f"""

**Mileage**

{mileage} km/l

**Engine**

{engine} cc

**Max Power**

{max_power} bhp

""")

        if "history" not in st.session_state:

            st.session_state.history=[]

        st.session_state.history.append({

            "Brand":brand,
            "Model":model_name,
            "Prediction":round(prediction,2)

        })

        report=pd.DataFrame({

            "Brand":[brand],
            "Model":[model_name],
            "Fuel":[fuel_type],
            "Seller":[seller_type],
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

        csv=report.to_csv(index=False).encode("utf-8")

        st.download_button(

            "📥 Download Prediction Report",

            data=csv,

            file_name="Prediction_Report.csv",

            mime="text/csv"

        )

    st.write("---")

    st.subheader("🕒 Prediction History")

    if "history" in st.session_state and len(st.session_state.history)>0:

        st.dataframe(

            pd.DataFrame(st.session_state.history),

            use_container_width=True,

            hide_index=True

        )

    else:

        st.info("No predictions made yet.")

# ==========================================================
# ANALYTICS PAGE
# ==========================================================

elif page=="📊 Analytics":
    st.title("📊 Analytics Dashboard")

    st.markdown("""
    Analyze the dataset through interactive visualizations generated during
    Exploratory Data Analysis.
    """)

    graph_category = st.selectbox(

        "Select Category",

        [

            "Model Performance",

            "Price Analysis",

            "Brand Analysis",

            "Vehicle Analysis",

            "Distribution Plots"

        ]

    )

    if graph_category == "Model Performance":

        graph = st.selectbox(

            "Visualization",

            [

                "Decision Tree Actual vs Predicted",

                "Linear Regression Actual vs Predicted",

                "Feature Importance"

            ]

        )

        graph_map = {

            "Decision Tree Actual vs Predicted":"ActualVsPred(DT).png",

            "Linear Regression Actual vs Predicted":"ActualVsPred(LR).png",

            "Feature Importance":"feature_importance.png"

        }

    elif graph_category == "Price Analysis":

        graph = st.selectbox(

            "Visualization",

            [

                "Average Selling Price",

                "Fuel Type vs Selling Price",

                "Transmission vs Selling Price",

                "Transmission Box Plot"

            ]

        )

        graph_map = {

            "Average Selling Price":"AvgSP.png",

            "Fuel Type vs Selling Price":"AvgSP_FuelType.png",

            "Transmission vs Selling Price":"TranmissionVsSP.png",

            "Transmission Box Plot":"SpVsTransmissionBox.png"

        }

    elif graph_category == "Brand Analysis":

        graph = st.selectbox(

            "Visualization",

            [

                "Average Vehicle Age by Brand",

                "Most Common Cars"

            ]

        )

        graph_map = {

            "Average Vehicle Age by Brand":"AvgAgebyBrand.png",

            "Most Common Cars":"mostCommonCar.png"

        }

    elif graph_category == "Vehicle Analysis":

        graph = st.selectbox(

            "Visualization",

            [

                "KM Driven vs Selling Price",

                "Max Power vs Selling Price",

                "Manufacturing Year vs Selling Price"

            ]

        )

        graph_map = {

            "KM Driven vs Selling Price":"KmVsSP.png",

            "Max Power vs Selling Price":"MaxPowvsSP.png",

            "Manufacturing Year vs Selling Price":"YearsVsSP.png"

        }

    else:

        graph = st.selectbox(

            "Visualization",

            [

                "Correlation Heatmap",

                "Pair Plot",

                "Histogram"

            ]

        )

        graph_map = {

            "Correlation Heatmap":"Heatmap.png",

            "Pair Plot":"PairPlot.png",

            "Histogram":"HistPlot.png"

        }

    image_path = os.path.join(

        "graphs",

        graph_map[graph]

    )

    if os.path.exists(image_path):

        st.image(

            image_path,

            caption=graph,

            use_container_width=True

        )

    else:

        st.error("Graph not found.")

    st.write("---")

    st.subheader("📌 Graph Description")

    descriptions = {

        "Feature Importance":"Displays the importance of each feature used by the Decision Tree model.",

        "Decision Tree Actual vs Predicted":"Compares actual selling prices with Decision Tree predictions.",

        "Linear Regression Actual vs Predicted":"Compares actual selling prices with Linear Regression predictions.",

        "Correlation Heatmap":"Shows correlation among numerical features.",

        "Average Selling Price":"Displays average selling price across the dataset.",

        "Fuel Type vs Selling Price":"Compares average selling prices for different fuel types.",

        "Transmission vs Selling Price":"Compares automatic and manual vehicles.",

        "Transmission Box Plot":"Shows price distribution across transmission types.",

        "Average Vehicle Age by Brand":"Displays average age of vehicles for each brand.",

        "Most Common Cars":"Most frequently occurring cars in the dataset.",

        "KM Driven vs Selling Price":"Relationship between kilometers driven and selling price.",

        "Max Power vs Selling Price":"Relationship between engine power and selling price.",

        "Manufacturing Year vs Selling Price":"Effect of manufacturing year on selling price.",

        "Pair Plot":"Relationship between multiple numerical features.",

        "Histogram":"Distribution of numerical variables."

    }

    st.info(descriptions.get(graph, ""))

# ==========================================================
# DATASET EXPLORER
# ==========================================================

elif page == "📁 Dataset Explorer":
    st.title("📁 Dataset Explorer")

    try:

        df = pd.read_csv("dataset.csv")

        # ======================================================
        # DATASET OVERVIEW
        # ======================================================

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Rows", len(df))

        with c2:
            st.metric("Columns", len(df.columns))

        with c3:
            st.metric("Missing Values", df.isnull().sum().sum())

        with c4:
            st.metric("Duplicate Rows", df.duplicated().sum())

        st.write("---")

        # ======================================================
        # FILTERS
        # ======================================================

        st.subheader("🔍 Filter Dataset")

        f1, f2, f3 = st.columns(3)

        with f1:

            brand = st.selectbox(

                "Brand",

                ["All"] + sorted(df["brand"].unique().tolist())

            )

        with f2:

            fuel = st.selectbox(

                "Fuel Type",

                ["All"] + sorted(df["fuel_type"].unique().tolist())

            )

        with f3:

            seller = st.selectbox(

                "Seller Type",

                ["All"] + sorted(df["seller_type"].unique().tolist())

            )

        filtered_df = df.copy()

        if brand != "All":

            filtered_df = filtered_df[
                filtered_df["brand"] == brand
            ]

        if fuel != "All":

            filtered_df = filtered_df[
                filtered_df["fuel_type"] == fuel
            ]

        if seller != "All":

            filtered_df = filtered_df[
                filtered_df["seller_type"] == seller
            ]

        st.success(f"Showing {len(filtered_df)} Records")

        st.dataframe(

            filtered_df,

            use_container_width=True,

            height=450

        )

        st.write("---")

        # ======================================================
        # SEARCH
        # ======================================================

        st.subheader("🔎 Search by Model")

        keyword = st.text_input("Enter Model Name")

        if keyword:

            search_df = filtered_df[

                filtered_df["model"].str.contains(

                    keyword,

                    case=False,

                    na=False

                )

            ]

            st.dataframe(

                search_df,

                use_container_width=True

            )

        st.write("---")

        # ======================================================
        # RANDOM SAMPLE
        # ======================================================

        st.subheader("🎲 Random Sample")

        sample_size = st.slider(

            "Number of Records",

            5,

            100,

            10

        )

        st.dataframe(

            filtered_df.sample(

                min(sample_size, len(filtered_df))

            ),

            use_container_width=True

        )

        st.write("---")

        # ======================================================
        # DESCRIPTIVE STATISTICS
        # ======================================================

        st.subheader("📈 Descriptive Statistics")

        st.dataframe(

            filtered_df.describe(),

            use_container_width=True

        )

        st.write("---")

        # ======================================================
        # COLUMN INFORMATION
        # ======================================================

        st.subheader("📋 Dataset Columns")

        info = pd.DataFrame({

            "Column": filtered_df.columns,

            "Data Type": filtered_df.dtypes.astype(str).values

        })

        st.dataframe(

            info,

            use_container_width=True,

            hide_index=True

        )

        st.write("---")

        # ======================================================
        # DOWNLOAD
        # ======================================================

        csv = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(

            "📥 Download Filtered Dataset",

            data=csv,

            file_name="Filtered_Car_Dataset.csv",

            mime="text/csv"

        )

    except Exception as e:

        st.error(e)

# ==========================================================
# FOOTER
# ==========================================================

st.write("")
st.write("---")

st.markdown("""

<div style="text-align:center;">

<h2 style="color:#0B4F9C;">
🚗 AutoValue AI
</h2>

<h4>
Machine Learning Powered Used Car Price Prediction Dashboard
</h4>

<hr>

<b>Developed By</b>


Pushkar Bathla

<br>
<b>Dataset</b>
<br><br>

CarDekho Used Car Dataset<br>
15,411 Records

<br>

Python • Pandas • NumPy • Matplotlib • Seaborn •
Scikit-Learn • Joblib • Streamlit

<br>

© 2026 AutoValue AI

</div>

""", unsafe_allow_html=True)