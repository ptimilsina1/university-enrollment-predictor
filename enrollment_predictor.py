import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer

# Load your dataset (replace with your data source)
# data = pd.read_csv('admissions_data.csv')

# For demonstration, create a synthetic dataset
np.random.seed(42)
n_samples = 1000
data = pd.DataFrame({
    'EFC': np.random.normal(15000, 5000, n_samples),
    'unmet_need': np.random.normal(5000, 2000, n_samples),
    'event_attended': np.random.choice(['Open House', 'Campus Tour', 'Webinar', 'None'], n_samples, p=[0.3, 0.3, 0.2, 0.2]),
    'num_events_attended': np.random.poisson(1.5, n_samples),
    'active_geomarket': np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples, p=[0.5, 0.3, 0.2]),
    'sat_score': np.random.normal(1100, 150, n_samples),
    'hs_gpa': np.random.normal(3.5, 0.5, n_samples),
    'accepted': np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
})

# Convert SAT scores to 1600 scale if needed
data['sat_score'] = np.clip(data['sat_score'], 400, 1600)

# Define features and target
X = data.drop('accepted', axis=1)
y = data['accepted']

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Identify categorical and numerical features
categorical_features = ['event_attended', 'active_geomarket']
numerical_features = ['EFC', 'unmet_need', 'num_events_attended', 'sat_score', 'hs_gpa']

# Create preprocessing pipelines
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 1. Logistic Regression Baseline Model ---
# Create pipeline with preprocessing and logistic regression
logistic_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

# Train the model
logistic_pipeline.fit(X_train, y_train)

# Evaluate the model
y_pred_logistic = logistic_pipeline.predict(X_test)
logistic_accuracy = accuracy_score(y_test, y_pred_logistic)
print(f"Logistic Regression Accuracy: {logistic_accuracy:.4f}")
print(classification_report(y_test, y_pred_logistic))

# --- 2. Gradient Boosting with Hyperparameter Tuning ---
# Create pipeline with preprocessing and gradient boosting
gb_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', GradientBoostingClassifier(random_state=42))
])

# Define hyperparameter grid for tuning
param_grid = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__learning_rate': [0.01, 0.1, 0.2],
    'classifier__max_depth': [3, 5, 7],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2, 4]
}

# Use GridSearchCV for hyperparameter tuning
# For faster results, use RandomizedSearchCV instead
grid_search = GridSearchCV(
    gb_pipeline, 
    param_grid, 
    cv=5, 
    scoring='accuracy',
    n_jobs=-1,  # Use all available cores
    verbose=1
)

# Fit the model with hyperparameter tuning
grid_search.fit(X_train, y_train)

# Get the best model
best_gb = grid_search.best_estimator_

# Evaluate the best model
y_pred_gb = best_gb.predict(X_test)
gb_accuracy = accuracy_score(y_test, y_pred_gb)
print(f"\nGradient Boosting Accuracy: {gb_accuracy:.4f}")
print(f"Best Parameters: {grid_search.best_params_}")
print(classification_report(y_test, y_pred_gb))

# Feature importance analysis (for gradient boosting)
# Extract feature names after preprocessing
feature_names = numerical_features + list(
    best_gb.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)
)

# Get feature importances from the gradient boosting model
importances = best_gb.named_steps['classifier'].feature_importances_

# Create a DataFrame for visualization
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance_df.head(10))