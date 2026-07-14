# 🚗 AutoValue AI
### Machine Learning Powered Used Car Price Prediction Dashboard

# 🚗 AutoValue AI

🌐 Live Demo:
https://pushkarbathla-autovalue-ai-app-dez2hv.streamlit.app/

💻 GitHub:
https://github.com/PushkarBathla/AutoValue-AI

AutoValue AI is an end-to-end Machine Learning project that predicts the selling price of used cars using historical vehicle data. The project compares multiple regression algorithms and deploys the best-performing model through an interactive Streamlit dashboard.

---

## 📌 Project Overview

The objective of this project is to build an intelligent system capable of estimating the selling price of a used vehicle based on its specifications. The application allows users to enter vehicle details and instantly receive an estimated market price.

The project includes:

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training
- Model Evaluation
- Streamlit Deployment

---

## 🎯 Objectives

- Predict used car selling prices accurately.
- Compare multiple Machine Learning algorithms.
- Analyze important factors affecting selling price.
- Build an interactive dashboard for end users.
- Deploy the model using Streamlit.

---

## 📂 Dataset

**Dataset Name:** CarDekho Used Car Dataset

**Source:** https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data

**Total Records:** 15,411

**Target Variable:** `selling_price`

---

## 📊 Features Used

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

# 📈 Exploratory Data Analysis

The project includes several visualizations to understand the dataset:

- Feature Importance
- Correlation Heatmap
- Pair Plot
- Histogram
- Average Selling Price
- Selling Price vs Transmission
- Selling Price vs Fuel Type
- Selling Price vs KM Driven
- Selling Price vs Manufacturing Year
- Most Common Cars
- Average Vehicle Age by Brand

---

# 🤖 Machine Learning Models

Two regression algorithms were implemented and compared.

| Model | R² Score | MAE | RMSE |
|--------|---------:|---------:|---------:|
| Linear Regression | 0.8000 | 177,718 | 387,994 |
| Decision Tree Regression | **0.8963** | **117,866** | **279,412** |

---

# 🏆 Final Model

**Decision Tree Regression** was selected because it achieved:

- Highest R² Score
- Lowest MAE
- Lowest RMSE
- Better overall prediction accuracy

Final **R² Score:** **0.8963**

---

# 💻 Technologies Used

## Programming Language

- Python

## Libraries

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

---

# 📁 Project Structure

```
CarPricePrediction/
│
├── app.py
├── CarPricePrediction.ipynb
├── dataset.csv
├── requirements.txt
├── README.md
│
├── model/
│   ├── car_price_model.pkl
│   └── encoders.pkl
│
└── graphs/
    ├── feature_importance.png
    ├── Heatmap.png
    ├── PairPlot.png
    ├── ActualVsPred(DT).png
    ├── ActualVsPred(LR).png
    ├── AvgSP.png
    ├── AvgSP_FuelType.png
    ├── AvgAgebyBrand.png
    ├── KmVsSP.png
    ├── MaxPowvsSP.png
    ├── YearsvsSP.png
    ├── TranmissionVsSP.png
    ├── SpVsTransmissionBox.png
    ├── BarTranmissionVsSP.png
    └── mostCommonCar.png
```
# 📁 Application Versions

This repository contains two versions of the Streamlit application:

### app.py
**Final Production Version**

- Complete UI
- Dashboard
- Machine Learning Prediction
- Analytics Dashboard
- Dataset Explorer
- Enhanced styling and user experience

---

### appv1.py
**Basic Prototype**

- Initial implementation of the application
- Core prediction functionality
- Simpler user interface
- Created during the early development phase

> **Note:** `app.py` is the recommended application to run.

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/your-username/AutoValue-AI.git
```

Move into the project folder

```bash
cd AutoValue-AI
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# 🖥 Dashboard Features

- Dashboard Overview
- Used Car Price Prediction
- Analytics Dashboard
- Dataset Explorer
- Prediction History
- CSV Report Download
- Interactive UI

---

# 📌 Future Improvements

- XGBoost Regression
- Random Forest Regression
- Hyperparameter Tuning
- Plotly Interactive Charts
- Cloud Deployment
- Price Trend Forecasting
- Model Explainability (SHAP)

---

# 👨‍💻 Developer

**Pushkar Bathla**

B.Tech Computer Science Engineering

Lovely Professional University, Punjab

---

# 📜 License

This project is developed for educational and learning purposes.

---

## ⭐ If you found this project useful, consider giving it a star on GitHub!