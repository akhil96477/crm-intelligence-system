import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

def preprocess_data(input_path='crm_data.csv', output_dir='models'):
    print("Starting data preprocessing...")
    # Load data
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: Could not find {input_path}. Please run data_generation.py first.")
        return

    # Drop CustomerID as it's not a predictive feature
    if 'CustomerID' in df.columns:
        df = df.drop('CustomerID', axis=1)

    # Separate features and target
    X = df.drop('Converted', axis=1)
    y = df['Converted']

    # Define feature groups
    numeric_features = ['Age', 'Income', 'WebsiteVisits', 'EmailOpens', 'CallsMade', 'DealSize']
    categorical_features = ['Location', 'LeadSource']

    # Handle Missing Values and Scaling for Numerical Features
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), # Median robust to outliers
        ('scaler', StandardScaler())
    ])

    # Handle Missing Values and Encoding for Categorical Features
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine transformers into a preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Split data to avoid data leakage
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Fit the preprocessor on the training data ONLY, then transform both
    print("Fitting preprocessor and transforming data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
    feature_names = numeric_features + list(cat_feature_names)

    # Convert back to DataFrame for easier handling later
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    # Create models directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save the preprocessor for deployment
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.joblib'))
    
    # Save the preprocessed data (useful for EDA and Modeling phases)
    # Recombine with target for saving
    train_df = pd.concat([X_train_df, y_train], axis=1)
    test_df = pd.concat([X_test_df, y_test], axis=1)
    
    train_df.to_csv('train_processed.csv', index=False)
    test_df.to_csv('test_processed.csv', index=False)
    
    print("Preprocessing complete!")
    print(f"Preprocessed train shape: {train_df.shape}")
    print(f"Preprocessed test shape: {test_df.shape}")
    print(f"Preprocessor saved to {output_dir}/preprocessor.joblib")

if __name__ == "__main__":
    preprocess_data()
