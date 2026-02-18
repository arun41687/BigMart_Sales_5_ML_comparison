# %% [markdown]
# # Big Mart Sales Prediction - Complete Pipeline
# 
# **Objective**: Predict Item_Outlet_Sales using 8,523 training samples and 5,681 test samples
# 
# **Target**: RMSE < 1,100
# 
# **Pipeline**:
# 1. Data Preprocessing (missing values, feature engineering)
# 2. Exploratory Data Analysis (visualizations)
# 3. Model Training (XGBoost with hyperparameter tuning)
# 4. Predictions (submission.csv + train_with_predictions.csv)

# %% [markdown]
# ## Setup: Imports and Configuration

# %%
# Core libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from pathlib import Path
import joblib
import time

# Machine Learning
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

# Settings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)

print("✓ All libraries imported successfully")

# %%
# Create necessary folders
folders = ['models', 'plots', 'results']
for folder in folders:
    Path(folder).mkdir(exist_ok=True)
    print(f"✓ Created/verified folder: {folder}")

# Configuration
RANDOM_STATE = 42
CV_FOLDS = 5
TARGET_RMSE = 1100
CURRENT_YEAR = 2013

print(f"\n✓ Configuration set (Random State: {RANDOM_STATE}, CV Folds: {CV_FOLDS})")

# %% [markdown]
# ---
# ## Phase 1: Data Preprocessing

# %% [markdown]
# ### 1.1 Load Data

# %%
# Load datasets
train = pd.read_csv('train_v9rqX0R.csv')
test = pd.read_csv('test_AbJTz2l.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
print(f"\nTarget variable: Item_Outlet_Sales")
print(f"  Mean: {train['Item_Outlet_Sales'].mean():.2f}")
print(f"  Min: {train['Item_Outlet_Sales'].min():.2f}")
print(f"  Max: {train['Item_Outlet_Sales'].max():.2f}")

# Display sample
train.head()

# %% [markdown]
# ### 1.2 Handle Missing Values

# %%
# Check missing values
def get_missing_summary(df):
    missing = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum().values,
        'Missing_Percent': (df.isnull().sum().values / len(df) * 100).round(2)
    })
    return missing[missing['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)

print("Missing values in Train:")
print(get_missing_summary(train))
print("\nMissing values in Test:")
print(get_missing_summary(test))

# %%
# Combine train and test for consistent preprocessing
train['source'] = 'train'
test['source'] = 'test'
data = pd.concat([train, test], ignore_index=True)

print(f"Combined data shape: {data.shape}")

# 1. Impute Item_Weight (mean by Item_Identifier)
item_weight_mean = data.groupby('Item_Identifier')['Item_Weight'].transform('mean')
data['Item_Weight'].fillna(item_weight_mean, inplace=True)
data['Item_Weight'].fillna(data['Item_Weight'].mean(), inplace=True)

# 2. Impute Outlet_Size (mode by Outlet_Type)
outlet_size_mode = data.groupby('Outlet_Type')['Outlet_Size'].apply(
    lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Medium'
)
data['Outlet_Size'] = data.apply(
    lambda row: outlet_size_mode[row['Outlet_Type']] if pd.isnull(row['Outlet_Size']) else row['Outlet_Size'],
    axis=1
)

# 3. Fix Item_Visibility (replace 0 with mean by Item_Type)
data['Item_Visibility'] = data['Item_Visibility'].replace(0, np.nan)
visibility_mean = data.groupby('Item_Type')['Item_Visibility'].transform('mean')
data['Item_Visibility'].fillna(visibility_mean, inplace=True)
data['Item_Visibility'].fillna(data['Item_Visibility'].mean(), inplace=True)

# 4. Standardize Item_Fat_Content
fat_content_map = {'LF': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular', 'regular': 'Regular'}
data['Item_Fat_Content'] = data['Item_Fat_Content'].replace(fat_content_map)
data.loc[data['Item_Identifier'].str.startswith('NC'), 'Item_Fat_Content'] = 'Non-Edible'

print("\n✓ Missing values handled")
print(f"✓ Remaining missing values: {data.isnull().sum().sum()}")

# %% [markdown]
# ### 1.3 Feature Engineering

# %%
# 1. Outlet_Age
data['Outlet_Age'] = CURRENT_YEAR - data['Outlet_Establishment_Year']

# 2. Item_MRP_Category
data['Item_MRP_Category'] = pd.cut(data['Item_MRP'], bins=[0, 100, 200, 1000], labels=['Low', 'Medium', 'High'])

# 3. Item_Visibility_MeanRatio
visibility_mean_by_type = data.groupby('Item_Type')['Item_Visibility'].transform('mean')
data['Item_Visibility_MeanRatio'] = data['Item_Visibility'] / visibility_mean_by_type

# 4. Price_per_Visibility
data['Price_per_Visibility'] = data['Item_MRP'] / (data['Item_Visibility'] + 1e-6)

# 5. Item_Type_Combined (group low-frequency categories)
data['Item_Type_Combined'] = data['Item_Identifier'].str[:2]
data['Item_Type_Combined'] = data['Item_Type_Combined'].replace({'FD': 'Food', 'NC': 'Non-Consumable', 'DR': 'Drinks'})

# 6. Outlet_Avg_Sales (Target Encoding - only for training data)
train_data = data[data['source'] == 'train'].copy()
outlet_sales_mean = train_data.groupby('Outlet_Identifier')['Item_Outlet_Sales'].mean()
outlet_sales_std = train_data.groupby('Outlet_Identifier')['Item_Outlet_Sales'].std()
data['Outlet_Avg_Sales'] = data['Outlet_Identifier'].map(outlet_sales_mean)
data['Outlet_Std_Sales'] = data['Outlet_Identifier'].map(outlet_sales_std)

print("✓ Feature engineering complete")
print(f"\nNew features created:")
print("  1. Outlet_Age")
print("  2. Item_MRP_Category")
print("  3. Item_Visibility_MeanRatio")
print("  4. Price_per_Visibility")
print("  5. Item_Type_Combined")
print("  6. Outlet_Avg_Sales (target encoding)")
print("  7. Outlet_Std_Sales")
print(f"\nTotal features: {data.shape[1]}")

# %% [markdown]
# ### 1.4 Split Back to Train and Test

# %%
# Split back
train = data[data['source'] == 'train'].drop('source', axis=1).reset_index(drop=True)
test = data[data['source'] == 'test'].drop('source', axis=1).reset_index(drop=True)

# Separate features and target
X_train = train.drop('Item_Outlet_Sales', axis=1)
y_train = train['Item_Outlet_Sales']
X_test = test.drop('Item_Outlet_Sales', axis=1)

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")

# Save preprocessed data
X_train.to_csv('processed_X_train.csv', index=False)
y_train.to_frame().to_csv('processed_y_train.csv', index=False)
X_test.to_csv('processed_X_test.csv', index=False)

print("\n✓ Preprocessed data saved")

# %% [markdown]
# ---
# ## Phase 2: Exploratory Data Analysis

# %% [markdown]
# ### 2.1 Target Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(y_train, bins=50, edgecolor='black', alpha=0.7)
axes[0].set_title('Distribution of Item_Outlet_Sales', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Sales')
axes[0].set_ylabel('Frequency')
axes[0].axvline(y_train.mean(), color='red', linestyle='--', label=f'Mean: {y_train.mean():.2f}')
axes[0].legend()

# Box plot
axes[1].boxplot(y_train, vert=True)
axes[1].set_title('Box Plot of Item_Outlet_Sales', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Sales')

plt.tight_layout()
plt.savefig('plots/01_target_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Mean: {y_train.mean():.2f}")
print(f"Median: {y_train.median():.2f}")
print(f"Std: {y_train.std():.2f}")
print(f"Skewness: {y_train.skew():.2f}")

# %% [markdown]
# ### 2.2 Correlation Analysis

# %%
# Select numerical features
numerical_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
corr_data = train[numerical_features + ['Item_Outlet_Sales']].corr()

# Plot correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('plots/02_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Top correlations with target
target_corr = corr_data['Item_Outlet_Sales'].sort_values(ascending=False)
print("\nTop 5 correlations with Item_Outlet_Sales:")
print(target_corr.head(6))  # Excluding itself

# %% [markdown]
# ### 2.3 Sales by Outlet Type

# %%
plt.figure(figsize=(12, 6))
outlet_sales = train.groupby('Outlet_Type')['Item_Outlet_Sales'].mean().sort_values(ascending=False)
outlet_sales.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Average Sales by Outlet Type', fontsize=14, fontweight='bold')
plt.xlabel('Outlet Type')
plt.ylabel('Average Sales')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plots/03_sales_by_outlet_type.png', dpi=300, bbox_inches='tight')
plt.show()

print(outlet_sales)

# %% [markdown]
# ### 2.4 Item MRP vs Sales

# %%
plt.figure(figsize=(10, 6))
plt.scatter(train['Item_MRP'], train['Item_Outlet_Sales'], alpha=0.3, s=10)
plt.title('Item MRP vs Sales', fontsize=14, fontweight='bold')
plt.xlabel('Item MRP')
plt.ylabel('Item Outlet Sales')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('plots/04_mrp_vs_sales.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Correlation: {train['Item_MRP'].corr(train['Item_Outlet_Sales']):.3f}")

# %% [markdown]
# ---
# ## Phase 3: Model Training

# %% [markdown]
# ### 3.1 Prepare Features for XGBoost

# %%
# XGBoost uses label encoding for categorical features
X_train_processed = X_train.copy()
X_test_processed = X_test.copy()

# Exclude high cardinality and redundant features
exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                'Outlet_Establishment_Year', 'Item_MRP_Category']

# Drop Outlet_Median_Sales if exists
if 'Outlet_Median_Sales' in X_train_processed.columns:
    exclude_cols.append('Outlet_Median_Sales')

X_train_processed = X_train_processed.drop(columns=[col for col in exclude_cols if col in X_train_processed.columns])
X_test_processed = X_test_processed.drop(columns=[col for col in exclude_cols if col in X_test_processed.columns])

# Label encode categorical features
label_encoders = {}
cat_cols = X_train_processed.select_dtypes(include=['object', 'category']).columns.tolist()

for col in cat_cols:
    le = LabelEncoder()
    X_train_processed[col] = le.fit_transform(X_train_processed[col].astype(str))
    X_test_processed[col] = le.transform(X_test_processed[col].astype(str))
    label_encoders[col] = le

print(f"Features prepared: {X_train_processed.shape[1]}")
print(f"Feature names: {list(X_train_processed.columns)}")

# Save label encoders
joblib.dump(label_encoders, 'models/label_encoders_tree.pkl')
print("\n✓ Label encoders saved")

# %% [markdown]
# ### 3.2 XGBoost Hyperparameter Tuning

# %%
print("="*70)
print("TRAINING XGBOOST WITH HYPERPARAMETER TUNING")
print("="*70)

start_time = time.time()

# Define hyperparameter search space
param_grid = {
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7, 9],
    'n_estimators': [100, 300, 500],
    'min_child_weight': [1, 3, 5],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'gamma': [0, 0.1, 0.2]
}

# Base model
xgb_model = xgb.XGBRegressor(
    random_state=RANDOM_STATE,
    n_jobs=-1,
    objective='reg:squarederror'
)

# Randomized search
search = RandomizedSearchCV(
    xgb_model,
    param_grid,
    n_iter=30,
    cv=CV_FOLDS,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbose=1
)

print("\nStarting hyperparameter search...")
print(f"Search space: {np.prod([len(v) for v in param_grid.values()]):,} combinations")
print(f"Sampling: 30 iterations × {CV_FOLDS} folds = 150 model fits\n")

search.fit(X_train_processed, y_train)

# Best model
best_xgb = search.best_estimator_

print("\n" + "="*70)
print("BEST HYPERPARAMETERS FOUND")
print("="*70)
for param, value in search.best_params_.items():
    print(f"{param:20s}: {value}")

# %% [markdown]
# ### 3.3 Cross-Validation and Model Evaluation

# %%
# Cross-validation
cv_scores = cross_val_score(
    best_xgb,
    X_train_processed,
    y_train,
    cv=CV_FOLDS,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1
)

cv_rmse = -cv_scores.mean()
cv_std = cv_scores.std()

# Training performance
y_train_pred = best_xgb.predict(X_train_processed)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

elapsed_time = time.time() - start_time

print("\n" + "="*70)
print("MODEL PERFORMANCE")
print("="*70)
print(f"\nCross-Validation ({CV_FOLDS}-Fold):")
print(f"  RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
print(f"\nTraining Set:")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  MAE:  {train_mae:.2f}")
print(f"  R²:   {train_r2:.4f}")
print(f"\nTraining Time: {elapsed_time:.2f}s")
print(f"\nTarget RMSE: < {TARGET_RMSE}")
print(f"Status: {'✅ TARGET ACHIEVED!' if cv_rmse < TARGET_RMSE else '❌ Target not met'}")

# Save model
joblib.dump(best_xgb, 'models/xgboost.pkl')
print("\n✓ Model saved: models/xgboost.pkl")

# %% [markdown]
# ### 3.4 Feature Importance

# %%
# Feature importance
feature_importance = pd.DataFrame({
    'feature': X_train_processed.columns,
    'importance': best_xgb.feature_importances_
}).sort_values('importance', ascending=False)

# Plot top 10 features
plt.figure(figsize=(10, 6))
top_features = feature_importance.head(10)
plt.barh(range(len(top_features)), top_features['importance'].values, color='steelblue')
plt.yticks(range(len(top_features)), top_features['feature'].values)
plt.xlabel('Importance', fontsize=12)
plt.title('Top 10 Feature Importances (XGBoost)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('plots/05_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10).to_string(index=False))

# Save feature importance
feature_importance.to_csv('results/feature_importance.csv', index=False)
print("\n✓ Feature importance saved")

# %% [markdown]
# ---
# ## Phase 4: Predictions

# %% [markdown]
# ### 4.1 Generate Test Predictions (submission.csv)

# %%
print("="*70)
print("GENERATING TEST PREDICTIONS")
print("="*70)

# Generate predictions
test_predictions = best_xgb.predict(X_test_processed)
test_predictions = np.maximum(test_predictions, 0)  # Ensure non-negative

print(f"\nTest predictions generated: {len(test_predictions)}")
print(f"\nPrediction statistics:")
print(f"  Mean:   {test_predictions.mean():.2f}")
print(f"  Median: {np.median(test_predictions):.2f}")
print(f"  Std:    {test_predictions.std():.2f}")
print(f"  Min:    {test_predictions.min():.2f}")
print(f"  Max:    {test_predictions.max():.2f}")

# Create submission file
submission = pd.DataFrame({
    'Item_Identifier': test['Item_Identifier'],
    'Outlet_Identifier': test['Outlet_Identifier'],
    'Item_Outlet_Sales': test_predictions
})

submission.to_csv('submission.csv', index=False)

print("\n✓ submission.csv created")
print(f"  Shape: {submission.shape}")
print(f"  Columns: {list(submission.columns)}")
print("\nFirst 5 predictions:")
print(submission.head())

# %% [markdown]
# ### 4.2 Generate Training Predictions (train_with_predictions.csv)

# %%
print("="*70)
print("GENERATING TRAINING PREDICTIONS WITH ERROR ANALYSIS")
print("="*70)

# Load original training data
train_original = pd.read_csv('train_v9rqX0R.csv')

# Get predictions on training data (already computed)
train_predictions = y_train_pred

# Create comprehensive training predictions CSV
train_with_predictions = train_original.copy()
train_with_predictions['Item_Outlet_Sales_pred'] = train_predictions
train_with_predictions['Residual'] = train_with_predictions['Item_Outlet_Sales'] - train_predictions
train_with_predictions['Absolute_Error'] = np.abs(train_with_predictions['Residual'])
train_with_predictions['Percentage_Error'] = (
    train_with_predictions['Absolute_Error'] / train_with_predictions['Item_Outlet_Sales']
) * 100

# Save
train_with_predictions.to_csv('train_with_predictions.csv', index=False)

print(f"\n✓ train_with_predictions.csv created")
print(f"  Shape: {train_with_predictions.shape}")
print(f"  Columns ({len(train_with_predictions.columns)}): {list(train_with_predictions.columns)}")

print("\nPerformance metrics:")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  MAE:  {train_mae:.2f}")
print(f"  R²:   {train_r2:.4f}")

# Best and worst predictions
best_pred = train_with_predictions.nsmallest(5, 'Absolute_Error')
worst_pred = train_with_predictions.nlargest(5, 'Absolute_Error')

print("\nBest 5 predictions (lowest error):")
print(best_pred[['Item_Identifier', 'Outlet_Identifier', 'Item_Outlet_Sales', 
                 'Item_Outlet_Sales_pred', 'Absolute_Error']].to_string(index=False))

print("\nWorst 5 predictions (highest error):")
print(worst_pred[['Item_Identifier', 'Outlet_Identifier', 'Item_Outlet_Sales', 
                  'Item_Outlet_Sales_pred', 'Absolute_Error']].to_string(index=False))

# %% [markdown]
# ### 4.3 Visualize Predictions

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Actual vs Predicted scatter
axes[0].scatter(y_train, train_predictions, alpha=0.3, s=10)
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 
             'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Sales', fontsize=12)
axes[0].set_ylabel('Predicted Sales', fontsize=12)
axes[0].set_title('Actual vs Predicted Sales (Training Set)', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Residual distribution
residuals = train_with_predictions['Residual']
axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
axes[1].set_xlabel('Residual (Actual - Predicted)', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Residual Distribution', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('plots/06_prediction_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nResidual statistics:")
print(f"  Mean: {residuals.mean():.2f}")
print(f"  Std:  {residuals.std():.2f}")
print(f"  Min:  {residuals.min():.2f}")
print(f"  Max:  {residuals.max():.2f}")

# %% [markdown]
# ---
# ## Summary: Pipeline Complete! ✅

# %%
print("="*70)
print("PIPELINE EXECUTION COMPLETE")
print("="*70)

print("\n📁 FOLDERS CREATED:")
print("  ✓ models/   - Trained XGBoost model and label encoders")
print("  ✓ plots/    - Visualizations (6 plots)")
print("  ✓ results/  - Feature importance CSV")

print("\n📄 FILES GENERATED:")
print(f"  ✓ submission.csv              - {len(submission):,} test predictions")
print(f"  ✓ train_with_predictions.csv  - {len(train_with_predictions):,} training predictions with error analysis")
print("  ✓ processed_X_train.csv       - Preprocessed training features")
print("  ✓ processed_y_train.csv       - Training target")
print("  ✓ processed_X_test.csv        - Preprocessed test features")

print("\n🤖 MODEL PERFORMANCE:")
print(f"  Best Model:     XGBoost")
print(f"  CV RMSE:        {cv_rmse:.2f} (+/- {cv_std:.2f})")
print(f"  Training RMSE:  {train_rmse:.2f}")
print(f"  Training R²:    {train_r2:.4f}")
print(f"  Target RMSE:    < {TARGET_RMSE}")
print(f"  Status:         {'✅ TARGET ACHIEVED!' if cv_rmse < TARGET_RMSE else '❌ Target not met'}")

print("\n🎯 KEY FEATURES:")
for i, row in feature_importance.head(5).iterrows():
    print(f"  {row['feature']:25s}: {row['importance']:.4f}")

print("\n" + "="*70)
print("Ready for submission! 🚀")
print("="*70)


