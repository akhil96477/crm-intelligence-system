# Machine Learning-Powered CRM Intelligence System

![Streamlit Dashboard](assets/demo.webp)

## Problem Statement
Modern businesses struggle to efficiently allocate sales resources because they cannot accurately predict which leads will convert or how much revenue they will bring. This project simulates a real-world Machine Learning-powered Customer Relationship Management (CRM) Intelligence System that solves this by:
1. **Predicting lead conversion probability** so sales teams can focus on hot leads.
2. **Forecasting expected deal value** to prioritize high-value customers.
3. **Providing actionable insights** using Explainable AI (SHAP) to understand the "why" behind every prediction.

## Dataset Details
This project utilizes a robust **synthetic CRM dataset** comprising 10,000 unique records to train the machine learning models. 
* **Demographics**: Age, Income, Geographic Location.
* **Acquisition**: Lead Source (Organic Search, Paid Ads, Referrals, Social Media, Cold Call).
* **Interactions**: Website Visits, Email Opens, Sales Calls Made.
* **Target Variables**: `Converted` (Binary classification target) and `DealSize` (Regression target for expected revenue).

The generation script intentionally introduces missing values and outliers to simulate real-world messy data and necessitate a rigorous preprocessing pipeline.

## Machine Learning Approach
Our intelligence engine is powered by an ensemble of optimized Scikit-Learn models:
1. **Lead Conversion (Classification)**: A `RandomForestClassifier` determines the probability of a lead converting.
2. **Sales Prediction (Regression)**: A `RandomForestRegressor` estimates the potential Deal Size for leads predicted to convert.
3. **Customer Segmentation (Clustering)**: A `KMeans` algorithm groups the customer base into distinct cohorts based on their historical behavior.
4. **Explainable AI**: We integrate `SHAP` (SHapley Additive exPlanations) to demystify the Random Forest predictions, allowing users to see exactly which features positively or negatively impacted a lead's conversion probability.

### Preprocessing Pipeline
To prevent data leakage, our `scikit-learn` pipeline is strictly fit on the training data. It handles:
* **Missing Value Imputation**: Median for numerical features, mode for categorical.
* **Scaling**: `StandardScaler` for all numerical variables.
* **Encoding**: `OneHotEncoder` for categorical variables.

## Model Performance
Our baseline Random Forest models achieved the following metrics on unseen test data:
* **Lead Conversion Classification**: 
  * Accuracy: ~64%
  * ROC-AUC: ~0.70
* **Customer Segmentation**:
  * Silhouette Score: ~0.13 (4 Clusters)

*(Note: These are baseline metrics on synthetic data. In a production environment, hyperparameter tuning via GridSearchCV is recommended to further optimize these scores).*

## Project Structure
```text
├── app/
│   ├── api.py               # Flask REST API for programmatic predictions
│   ├── app.py               # Premium Streamlit Dashboard UI
│   └── test_predictions.py  # Script to test the Flask API
├── assets/                  # Images and static assets for documentation
├── data/                    # Generated datasets (raw and processed)
├── models/                  # Serialized joblib models and preprocessors
├── notebooks/               # Jupyter notebooks for Exploratory Data Analysis (EDA)
├── create_notebooks.py      # Script to generate Jupyter Notebooks
├── data_generation.py       # Script to generate the synthetic CRM dataset
├── preprocessing.py         # Sklearn data cleaning and preprocessing pipeline
├── train_models.py          # Script to train and save the ML models
└── requirements.txt         # Project dependencies
```

## Setup Instructions

### 1. Environment Setup
Create a virtual environment and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Generate Data and Train Models
If you are starting fresh, you need to generate the data, preprocess it, and train the models:
```bash
python data_generation.py
python preprocessing.py
python train_models.py
```

### 3. Launch the Streamlit Dashboard
To interact with the premium user interface and explore the SHAP visualizer, run the Streamlit app from the root directory:
```bash
python -m streamlit run app/app.py
```

### 4. Launch the REST API
If you want to integrate the CRM engine into other applications, start the Flask API:
```bash
python app/api.py
```
You can test the API by running:
```bash
python app/test_predictions.py
```
