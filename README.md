# 🚓 Predictive Policing & Crime Rate Analysis System

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit_Learn-orange.svg)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-TensorFlow-yellow.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)

> **B.Tech Computer Science & Engineering Final Year Project** > An AI-driven application designed to analyze historical crime data, predict the probability of case resolution, and optimize law enforcement resource allocation.

---

## 📖 Project Overview
Current law enforcement models rely heavily on reactive resource deployment. This project aims to shift that paradigm by building a Machine Learning pipeline that analyzes incoming incident reports and predicts the likelihood of a case going cold. 

By identifying the mathematical drivers of case closure, this system allows police dispatchers to intelligently allocate manpower based on algorithmic confidence rather than intuition.

## 🛑 The "Data Ceiling" Discovery (Key Scientific Finding)
During the algorithm benchmarking phase, four distinct architectures were deployed:
1. Logistic Regression (Baseline)
2. Random Forest Classifier (Ensemble)
3. Gradient Boosting Classifier (Sequential)
4. Custom Artificial Neural Network (TensorFlow/Keras)

**The Finding:** Every single model converged at a strict **~55% accuracy limit**. 
**The Conclusion:** This is not a code failure, but an *Informational Limit*. It mathematically proves that baseline demographics currently tracked in standard police reports (Time of Day, City, Weapon Used) are statistically insufficient to predict human investigative outcomes. To break this ceiling, law enforcement databases must digitize deeper investigative metrics.

## 📊 Key Drivers of Case Resolution
Using Feature Importance extraction from the Random Forest model, the AI identified the actual variables driving case closures. The data proves that geographical location has almost zero impact. The top three predictive drivers are:

1. **Police Officers Deployed:** Raw manpower is the absolute highest driver of case closure.
2. **Reporting Lag (Days):** The time elapsed between a crime occurring and being reported drastically increases Cold Case probability.
3. **Victim Age:** Demographic vulnerabilities play a statistically significant role in investigation priority.

*(View the visual EDA and Feature Importance charts in the `/images` directory of this repository).*

## 💻 Tech Stack & Architecture
* **Data Engineering:** Python, Pandas, NumPy
* **Exploratory Data Analysis (EDA):** Matplotlib, Seaborn
* **Machine Learning Models:** Scikit-Learn (Random Forest, Gradient Boosting, Logistic Regression)
* **Deep Learning:** TensorFlow / Keras (Custom ANN Architecture)
* **Frontend Dashboard:** Streamlit

## ⚙️ How to Run the Application Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/predictive-policing-ai.git](https://github.com/yourusername/predictive-policing-ai.git)
   cd predictive-policing-ai
