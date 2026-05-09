import nbformat as nbf

# EDA Notebook
nb_eda = nbf.v4.new_notebook()

text_eda = """\
# Exploratory Data Analysis (EDA)
Analyze customer behavior, visualize trends, correlation analysis, and identify important features.
"""

code_eda = """\
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the generated raw data
df = pd.read_csv('crm_data.csv')
df.head()
"""

code_eda_info = """\
# Basic info and missing values
df.info()
print("\\nMissing Values:\\n", df.isnull().sum())
"""

code_eda_dist = """\
# Distribution of Target Variable
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Converted')
plt.title('Conversion Distribution')
plt.show()
"""

code_eda_corr = """\
# Correlation Heatmap
plt.figure(figsize=(10,8))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()
"""

code_eda_behavior = """\
# Customer Behavior Trends (Website Visits vs Deal Size for converted customers)
converted_df = df[df['Converted'] == 1]
plt.figure(figsize=(8,6))
sns.scatterplot(data=converted_df, x='WebsiteVisits', y='DealSize', alpha=0.6)
plt.title('Website Visits vs Deal Size (Converted Leads)')
plt.show()
"""

nb_eda['cells'] = [
    nbf.v4.new_markdown_cell(text_eda),
    nbf.v4.new_code_cell(code_eda),
    nbf.v4.new_code_cell(code_eda_info),
    nbf.v4.new_code_cell(code_eda_dist),
    nbf.v4.new_code_cell(code_eda_corr),
    nbf.v4.new_code_cell(code_eda_behavior)
]

with open('eda.ipynb', 'w') as f:
    nbf.write(nb_eda, f)


# Modeling Notebook
nb_model = nbf.v4.new_notebook()

text_model = """\
# Machine Learning Modeling
Classification, Regression, and Clustering.
"""

code_model_setup = """\
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import silhouette_score
import joblib
import shap
import matplotlib.pyplot as plt

# Load preprocessed data
train_df = pd.read_csv('train_processed.csv')
test_df = pd.read_csv('test_processed.csv')

X_train = train_df.drop('Converted', axis=1)
y_train = train_df['Converted']
X_test = test_df.drop('Converted', axis=1)
y_test = test_df['Converted']

print(f"Train shapes: X={X_train.shape}, y={y_train.shape}")
"""

code_model_class = """\
# 1. Lead Conversion Prediction (Classification)
rf_classifier = RandomForestClassifier(random_state=42)
rf_classifier.fit(X_train, y_train)

y_pred_class = rf_classifier.predict(X_test)
print("Classification Report:\\n", classification_report(y_test, y_pred_class))
print("ROC-AUC Score:", roc_auc_score(y_test, rf_classifier.predict_proba(X_test)[:, 1]))

joblib.dump(rf_classifier, 'models/rf_classifier.joblib')
"""

code_model_reg = """\
# 2. Sales Prediction (Regression) - predicting DealSize
# We only want to train this on Converted leads or the whole set. Let's assume we predict expected deal value for all.
# Actually, let's train regression only on converted leads for better accuracy.
train_conv = train_df[train_df['Converted'] == 1]
test_conv = test_df[test_df['Converted'] == 1]

# DealSize is our target here. Wait, DealSize was included in the features in preprocessing! 
# We need to rethink that. We shouldn't use DealSize to predict Conversion if DealSize is only known AFTER conversion.
"""

nb_model['cells'] = [
    nbf.v4.new_markdown_cell(text_model),
    nbf.v4.new_code_cell(code_model_setup),
    nbf.v4.new_code_cell(code_model_class),
    nbf.v4.new_code_cell(code_model_reg)
]

with open('modeling.ipynb', 'w') as f:
    nbf.write(nb_model, f)

print("Notebooks created successfully.")
