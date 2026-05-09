import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
import joblib
import os

def train_and_evaluate():
    print("Loading preprocessed data...")
    train_df = pd.read_csv('train_processed.csv')
    test_df = pd.read_csv('test_processed.csv')

    # Features and Targets
    # For Classification: Predict 'Converted', drop 'DealSize' (Leakage!)
    X_train_class = train_df.drop(['Converted', 'DealSize'], axis=1)
    y_train_class = train_df['Converted']
    X_test_class = test_df.drop(['Converted', 'DealSize'], axis=1)
    y_test_class = test_df['Converted']

    print("\n--- 1. Lead Conversion Prediction (Classification) ---")
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train_class, y_train_class)
    
    y_pred_class = rf_classifier.predict(X_test_class)
    y_prob_class = rf_classifier.predict_proba(X_test_class)[:, 1]
    
    print("Accuracy:", accuracy_score(y_test_class, y_pred_class))
    print("ROC-AUC:", roc_auc_score(y_test_class, y_prob_class))
    
    # Save Classification Model
    joblib.dump(rf_classifier, 'models/conversion_model.joblib')

    print("\n--- 2. Sales Prediction (Regression) ---")
    # For Regression: Predict 'DealSize' ONLY for converted leads
    train_conv = train_df[train_df['Converted'] == 1]
    test_conv = test_df[test_df['Converted'] == 1]
    
    X_train_reg = train_conv.drop(['Converted', 'DealSize'], axis=1)
    y_train_reg = train_conv['DealSize']
    X_test_reg = test_conv.drop(['Converted', 'DealSize'], axis=1)
    y_test_reg = test_conv['DealSize']
    
    rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_regressor.fit(X_train_reg, y_train_reg)
    
    y_pred_reg = rf_regressor.predict(X_test_reg)
    print("MSE:", mean_squared_error(y_test_reg, y_pred_reg))
    print("R2 Score:", r2_score(y_test_reg, y_pred_reg))
    
    # Save Regression Model
    joblib.dump(rf_regressor, 'models/sales_model.joblib')

    print("\n--- 3. Customer Segmentation (Clustering) ---")
    # For Clustering: Use all features except Target and Leakage columns
    X_cluster = pd.concat([X_train_class, X_test_class])
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_cluster)
    
    # Subsample for silhouette score as it can be slow
    subsample_idx = np.random.choice(X_cluster.shape[0], 2000, replace=False)
    score = silhouette_score(X_cluster.iloc[subsample_idx], cluster_labels[subsample_idx])
    print(f"Silhouette Score (4 clusters): {score}")
    
    # Save Clustering Model
    joblib.dump(kmeans, 'models/segmentation_model.joblib')
    print("\nAll models trained and saved to 'models/' directory.")

if __name__ == "__main__":
    train_and_evaluate()
