# Sales Prediction Model - Project Plan

## Problem Statement
Predict sales of 1559 products across 10 stores based on 2013 sales data using product and store attributes.

**Objective:** Build a predictive model to forecast `Item_Outlet_Sales` for test data (5681 records) and identify key factors driving sales.

---

## ✅ Project Configuration

| Decision Area | Choice | Rationale |
|--------------|--------|-----------|
| **Priority** | **ACCURACY** | Focus on ensemble methods for best RMSE performance |
| **Deployment** | **Batch Processing** | One-time submission; process all 5,681 test records at once |
| **Evaluation Metric** | **RMSE** | Official metric; penalizes large prediction errors |
| **Model Strategy** | **Unified Model** | Single model with Outlet_Identifier as feature (not grouped) |
| **Primary Models** | **XGBoost, LightGBM, Random Forest** | Best accuracy for tabular data |
| **Target RMSE** | **< 1100** | Competitive performance benchmark |

---

## Dataset Overview
- **Training Set:** 8,523 records with 12 features (including target variable)
- **Test Set:** 5,681 records with 11 features (excluding target variable)
- **Target Variable:** `Item_Outlet_Sales` (continuous variable - regression problem)

### Features
**Product Attributes:**
- `Item_Identifier`: Unique product ID
- `Item_Weight`: Product weight
- `Item_Fat_Content`: Fat content category
- `Item_Visibility`: Display area allocated to product (0-1 scale)
- `Item_Type`: Product category
- `Item_MRP`: Maximum Retail Price

**Outlet Attributes:**
- `Outlet_Identifier`: Unique store ID
- `Outlet_Establishment_Year`: Store establishment year
- `Outlet_Size`: Store size category
- `Outlet_Location_Type`: Store location tier
- `Outlet_Type`: Store format type

---

## 1. DATA CLEANUP & PREPROCESSING

### 1.1 Missing Values Treatment

| Feature | Strategy | Rationale |
|---------|----------|-----------|
| **Item_Weight** | Impute with **mean/median by Item_Identifier** | Same product should have same weight across outlets |
| **Outlet_Size** | Impute using **mode by Outlet_Type** or create "Unknown" category | Store size correlates with store type |

**Implementation Approach:**
- Count missing values per feature
- For Item_Weight: Group by Item_Identifier, fill with mean weight
- For Outlet_Size: Group by Outlet_Type, fill with mode, or use KNN imputation
- Verify no critical information loss

### 1.2 Data Standardization

**Issue:** Inconsistent categorical values in `Item_Fat_Content`
- Observed values: "Low Fat", "low fat", "LF", "Regular", "reg", "regular"

**Solution:**
```
Mapping:
- 'LF', 'low fat', 'Low Fat' → 'Low Fat'
- 'reg', 'regular', 'Regular' → 'Regular'
```

**Additional Cleanup:**
- Check for duplicate records
- Validate data types for all columns
- Handle non-food items (NC* items don't have fat content)

### 1.3 Zero Visibility Treatment

**Issue:** Item_Visibility = 0 (products not visible)

**Solution:** Replace 0 with **mean visibility by Item_Type** (product category average)

---

## 2. EXPLORATORY DATA ANALYSIS (EDA)

### 2.1 Target Variable Analysis
- Distribution of `Item_Outlet_Sales` (check for skewness)
- Outlier detection using box plots
- Log transformation if right-skewed

### 2.2 Univariate Analysis

**Numerical Features:**
- Item_Weight, Item_Visibility, Item_MRP: Distribution plots, summary statistics
- Outlet_Establishment_Year: Convert to store age

**Categorical Features:**
- Item_Fat_Content: Count plot
- Item_Type: Frequency distribution (16 categories)
- Outlet_Size, Outlet_Location_Type, Outlet_Type: Value counts

### 2.3 Bivariate Analysis

**High Priority Relationships:**
1. **Item_MRP vs Sales:** Scatter plot (expected: positive correlation)
2. **Outlet_Type vs Sales:** Box plot (store format impact)
3. **Item_Type vs Sales:** Box plot (product category performance)
4. **Outlet_Size vs Sales:** Box plot (larger stores → higher sales?)
5. **Outlet_Location_Type vs Sales:** Compare Tier 1/2/3 performance
6. **Item_Visibility vs Sales:** Scatter plot with trend line

### 2.4 Correlation Analysis
- Create correlation heatmap for numerical variables
- Identify multicollinearity issues (VIF > 5)
- Feature importance preliminary assessment

### 2.5 Store & Product Analysis
- Sales by Outlet_Identifier (find best/worst performing stores)
- Sales by Item_Type (identify bestseller categories)
- Establishment year trends (older vs newer stores)

---

## 3. FEATURE ENGINEERING

### 3.1 New Feature Creation

| New Feature | Formula | Purpose |
|-------------|---------|---------|
| **Outlet_Age** | 2013 - Outlet_Establishment_Year | Store maturity impact |
| **Item_MRP_Category** | Binning: Low (<100), Medium (100-200), High (>200) | Price segments |
| **Item_Visibility_MeanRatio** | Item_Visibility / Mean_Visibility_by_Item_Type | Relative visibility |
| **Outlet_Item_Count** | Count of items per outlet | Store product diversity |
| **Item_Generic_Category** | Group Item_Type into Food/Drink/Non-Consumable | Broader categories |
| **Price_per_Weight** | Item_MRP / Item_Weight | Value metric |

### 3.2 Categorical Encoding

**Label Encoding:** For tree-based models
- Outlet_Size, Outlet_Location_Type, Item_Fat_Content

**One-Hot Encoding:** For linear models
- Item_Type (16 categories)
- Outlet_Type (4 categories)
- Outlet_Identifier (10 stores)

**Target Encoding:** Consider for high-cardinality
- Item_Identifier (1559 products) - mean sales per product

### 3.3 Feature Scaling

**Normalization (Min-Max):** For distance-based models
- Item_Weight, Item_Visibility, Item_MRP, Outlet_Age

**Standardization (Z-score):** For models requiring normal distribution
- All numerical features for linear regression

### 3.4 Feature Selection
- Remove low variance features
- Correlation-based selection (remove redundant features with r > 0.9)
- Recursive Feature Elimination (RFE) with cross-validation

---

## 4. MACHINE LEARNING MODELING

### 4.1 Train-Validation Split
- **Strategy:** 80-20 split or 5-Fold Cross-Validation
- **Metric:** RMSE (Root Mean Squared Error) as primary metric
- **Secondary Metrics:** MAE (Mean Absolute Error), R² Score

### 4.2 Baseline Model
**Simple Linear Regression** with key features (Item_MRP, Outlet_Type, Item_Type)
- Establishes performance benchmark
- Expected RMSE: ~1200-1400

### 4.3 Model Comparison (Easy-Medium Complexity)

| Model | Pros | Cons | Expected Performance |
|-------|------|------|---------------------|
| **1. Linear Regression** | Fast, interpretable | Assumes linearity | Baseline |
| **2. Ridge Regression** | Handles multicollinearity | May underfit | Similar to LR |
| **3. Random Forest** | Handles non-linearity, robust | Less interpretable | **Best Expected** |
| **4. Gradient Boosting (XGBoost/LightGBM)** | High accuracy, handles missing values | Requires tuning | **Best Expected** |
| **5. Decision Tree** | Interpretable | Prone to overfitting | Moderate |

### 4.4 Hyperparameter Tuning (Accuracy-Optimized)

**XGBoost (Primary Focus):**
```python
param_grid = {
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 5, 7, 9],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2]
}
```

**LightGBM (Alternative Primary):**
```python
param_grid = {
    'learning_rate': [0.01, 0.05, 0.1],
    'num_leaves': [31, 50, 70, 100],
    'n_estimators': [100, 200, 300, 500],
    'min_child_samples': [20, 30, 50],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}
```

**Random Forest (Backup):**
```python
param_grid = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [10, 15, 20, 25, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', 0.5]
}
```

**Tuning Method:** 
- **RandomizedSearchCV** with **20-30 iterations** (balanced speed/accuracy)
- **5-Fold Cross-Validation** for robust performance estimate
- **Early stopping** for boosting models (patience=50 rounds)
- **Scoring:** neg_root_mean_squared_error (RMSE minimization)

### 4.5 Model Evaluation
- Cross-validation scores across all models
- Learning curves (detect overfitting/underfitting)
- Residual analysis for best model
- Feature importance plot

### 4.6 Final Model Selection
- Select model with **lowest CV RMSE**
- Retrain on full training data
- Predict on test set

---

## 5. DELIVERABLES

1. **Cleaned Dataset:** Processed train/test CSVs
2. **EDA Report:** Jupyter notebook with visualizations
3. **Model Comparison:** Performance metrics table
4. **Predictions:** `submission.csv` with Item_Identifier, Outlet_Identifier, Item_Outlet_Sales
5. **Feature Importance:** Top 10 features driving sales

---

## 6. ASSUMPTIONS

1. **Missing Values:** Assumed missing completely at random (MCAR), no systematic bias
2. **Data Quality:** 2013 data remains relevant; no major market changes
3. **Store Operations:** All stores operational during prediction period
4. **Product Availability:** Items in test set available at specified outlets
5. **External Factors:** Ignoring seasonality, promotions, competition (not in dataset)
6. **Outliers:** Legitimate high sales, not data errors (retain unless extreme)
7. **Fat Content:** Non-consumable items (NC prefix) treated separately or fat content ignored
8. **Computational Resources:** Standard laptop sufficient (no deep learning required)
9. **Evaluation Metric:** RMSE preferred (penalizes large errors more than MAE)
10. **Approximations:** Using mean/median for imputation acceptable for EASY-MEDIUM level

---

## 7. SUCCESS METRICS

| Metric | Target |
|--------|--------|
| **RMSE** | < 1100 (competitive) |
| **R² Score** | > 0.60 (explains 60%+ variance) |
| **MAE** | < 800 |

---

## 8. IMPLEMENTATION TIMELINE (Estimated)

1. **Data Cleanup:** 1-2 hours
2. **EDA:** 2-3 hours
3. **Feature Engineering:** 1-2 hours
4. **Modeling & Tuning:** 2-3 hours
5. **Documentation:** 1 hour

**Total:** 7-11 hours

---

## 9. PROJECT DECISIONS & APPROACH

### ✅ Confirmed Decisions:
1. **Priority:** ✅ **ACCURACY** - Focus on ensemble methods (XGBoost, Random Forest, Gradient Boosting)
2. **Deployment:** ✅ **BATCH PROCESSING** - Generate all predictions at once for submission
3. **Evaluation Metric:** ✅ **RMSE** (Root Mean Squared Error) - Official metric
4. **Model Strategy:** ✅ **UNIFIED MODEL** - Single model with Outlet_Identifier as feature (not grouped by outlet)

### Optimized Approach Based on Accuracy Priority:

**Primary Focus Models (Highest Accuracy Expected):**
1. **XGBoost** - Best expected performance, handles missing values natively
2. **LightGBM** - Fast training, comparable accuracy to XGBoost
3. **Random Forest** - Strong baseline, robust ensemble

**Secondary Models (Baseline & Comparison):**
4. **Gradient Boosting (sklearn)** - Traditional boosting benchmark
5. **Ridge Regression** - Linear baseline with regularization
6. **Decision Tree** - Simple interpretable baseline

**Model Selection Priority:**
- Primary: XGBoost/LightGBM (optimize hyperparameters heavily)
- Fallback: Random Forest if boosting overfits
- Baseline: Ridge Regression for comparison

### Implementation Strategy:
1. **Data Preprocessing:** Handle missing values, standardize categoricals, engineer features
2. **EDA:** Identify key patterns, correlations, and outliers
3. **Feature Engineering:** Create outlet target encoding, interaction features, and aggregations
4. **Baseline Model:** Quick Linear Regression to establish benchmark RMSE
5. **Ensemble Models:** Train Random Forest, XGBoost, LightGBM with cross-validation
6. **Hyperparameter Tuning:** Focus on XGBoost/LightGBM (RandomizedSearchCV, 20-30 iterations)
7. **Model Selection:** Choose model with lowest CV RMSE
8. **Final Prediction:** Retrain best model on full training data, predict test set
9. **Submission:** Generate submission.csv with predictions

### Target Performance:
- **Goal:** RMSE < 1100 (competitive level)
- **Baseline Expected:** ~1300-1400 (Linear Regression)
- **Target Expected:** ~1000-1100 (XGBoost/LightGBM with tuning)

---

## 10. TOOLS & LIBRARIES

**Python Libraries:**
- **Data Handling:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Modeling:** scikit-learn, xgboost, lightgbm
- **Evaluation:** sklearn.metrics

**Environment:** Jupyter Notebook or Python scripts

---

*This plan provides a structured approach to solving the sales prediction problem at an EASY-MEDIUM complexity level, balancing thoroughness with practical approximations.*
