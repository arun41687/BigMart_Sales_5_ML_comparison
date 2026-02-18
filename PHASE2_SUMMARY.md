# Phase 2: Exploratory Data Analysis - COMPLETED ✅

## Summary of Accomplishments

### Files Created

| File | Purpose | Lines |
|------|---------|-------|
| **2_exploratory_analysis.py** | Comprehensive EDA pipeline with 7 visualization types | 490 |

### Visualizations Generated (7 plots)

| Plot | Filename | Insights Provided |
|------|----------|-------------------|
| **1. Target Variable** | 01_target_variable_analysis.png | Distribution, outliers, normality check |
| **2. Numerical Features** | 02_numerical_features_distribution.png | All 11 numerical features distributions |
| **3. Categorical Features** | 03_categorical_features_distribution.png | 7 categorical features value counts |
| **4. Correlation Heatmap** | 04_correlation_heatmap.png | Feature correlations and multicollinearity |
| **5. Sales by Categories** | 05_sales_by_categories.png | Sales patterns across categorical features |
| **6. Top Features vs Sales** | 06_top_features_vs_sales.png | Scatter plots of top 5 correlated features |
| **7. Outlier Detection** | 07_outlier_detection.png | IQR method outlier analysis |

---

## Key Insights Discovered

### 1. Target Variable (Item_Outlet_Sales) 📊

**Statistics:**
- Mean: 2,181.29
- Median: 1,966.11
- Std Dev: 1,706.50
- Range: 33.29 - 13,086.96
- **Skewness: 1.18** (right-skewed)
- **Kurtosis: 1.66**

**Recommendation:** 
- ⚠️ Right-skewed distribution → Consider **log transformation** for linear models
- Target variable has significant outliers (high-value sales)

---

### 2. Top Features by Correlation with Sales 🎯

| Rank | Feature | Correlation | Impact |
|------|---------|-------------|--------|
| 1️⃣ | **Item_MRP** | 0.568 | Strong positive - Higher prices = Higher sales |
| 2️⃣ | **Outlet_Avg_Sales** | 0.491 | Moderate - Outlet performance matters |
| 3️⃣ | **Outlet_Median_Sales** | 0.489 | Moderate - Consistent outlet effect |
| 4 | Outlet_Std_Sales | 0.302 | Weak - Sales variability |
| 5 | Item_Visibility | 0.140 | Weak - Display area impact |

**Key Finding:** 
- **Item_MRP** is the strongest predictor (r=0.568)
- **Outlet-level features** (avg, median sales) are highly predictive
- Original features like Item_Weight have minimal correlation

---

### 3. Outlet Performance Analysis 🏪

| Rank | Outlet | Type | Avg Sales | Performance |
|------|--------|------|-----------|-------------|
| 🥇 | OUT027 | Supermarket Type3 | 3,694 | Best |
| 2 | OUT049 | Supermarket Type1 | 2,348 | Good |
| 3 | OUT046 | Supermarket Type1 | 2,344 | Good |
| ... | ... | ... | ... | ... |
| 🥉 | OUT010 | Grocery Store | 339 | Worst |

**Observations:**
- **Supermarket Type3** significantly outperforms others
- **Grocery Stores** (OUT010, OUT019) have lowest sales
- Performance gap: 3,694 vs 339 (10.9x difference)

---

### 4. Best Selling Product Categories 🛒

| Category | Average Sales | Count |
|----------|---------------|-------|
| **Starchy Foods** | 2,374 | 148 |
| **Seafood** | 2,309 | 64 |
| **Fruits and Vegetables** | 2,280 | 1,232 |
| Snack Foods | 2,157 | 1,200 |
| Frozen Foods | 2,088 | 856 |

**Insight:** Category matters less than outlet and price (MRP)

---

### 5. Item MRP Impact 💰

**Price Categories Distribution:**
- **Low** (<100): 2,439 items
- **Medium** (100-200): 4,644 items (largest segment)
- **High** (>200): 1,440 items

**Correlation:** 0.568 (Strong)
- Higher priced items generate significantly higher sales
- Clear linear relationship observed in scatter plots

---

### 6. Fat Content Analysis 🍔

| Fat Content | Count | Avg Sales |
|-------------|-------|-----------|
| Low Fat | 3,918 (46%) | 2,255 |
| Regular | 3,006 (35%) | 2,126 |
| Non-Edible | 1,599 (19%) | 2,092 |

**Finding:** Minimal sales difference across fat content types

---

### 7. Outlet Size Impact 📏

| Size | Count | Avg Sales |
|------|-------|-----------|
| Small | 4,798 (56%) | 2,191 |
| Medium | 2,793 (33%) | 2,318 |
| High | 932 (11%) | 1,815 |

**Surprise:** High-size outlets have **lower** average sales
- Likely confounded with outlet type

---

### 8. Location Tier Analysis 🗺️

| Tier | Count | Avg Sales |
|------|-------|-----------|
| Tier 1 | 2,388 | 2,312 |
| Tier 2 | 2,785 | 2,324 |
| Tier 3 | 3,350 | 2,016 |

**Pattern:** Tier 1 & 2 (urban) outperform Tier 3

---

### 9. Multicollinearity Check ⚠️

**High Correlations Detected:**
- Outlet_Avg_Sales ↔ Outlet_Median_Sales: **0.98** (extremely high)
- Outlet_Median_Sales ↔ Outlet_Std_Sales: 0.72

**Recommendation:**
- Keep **Outlet_Avg_Sales**, drop Outlet_Median_Sales (redundant)
- Monitor VIF scores during modeling

---

### 10. Outlier Analysis 🔍

**Features with Most Outliers (>5%):**
- **Price_per_Visibility**: 9.4% outliers
- **Item_Visibility**: 7.7% outliers  
- **Item_Outlet_Sales**: 6.2% outliers
- **Outlet_Age**: 5.6% outliers

**Decision:** Retain outliers (likely legitimate high sales)

---

## Data Quality Assessment ✅

| Metric | Status | Details |
|--------|--------|---------|
| Missing Values | ✅ Clean | 0 missing after preprocessing |
| Outliers | ⚠️ Present | 6-9% in some features (acceptable) |
| Skewness | ⚠️ Moderate | Target: 1.18 (right-skewed) |
| Correlations | ✅ Good | Strong predictors identified |
| Feature Count | ✅ Sufficient | 19 features available |

---

## Modeling Recommendations 🎯

### 1. Feature Selection Priority

**Must Include:**
- ✅ Item_MRP (strongest predictor)
- ✅ Outlet_Avg_Sales (outlet performance)
- ✅ Outlet_Type (store format)
- ✅ Outlet_Age (store maturity)
- ✅ Item_Type (product category)

**Consider Dropping:**
- ❌ Outlet_Median_Sales (redundant with Avg_Sales, r=0.98)
- ❌ Item_Weight (weak correlation)
- ❌ Outlet_Establishment_Year (use Outlet_Age instead)

### 2. Preprocessing for Models

**Linear Models (Ridge):**
```python
# Apply log transformation to target
y_train_log = np.log1p(y_train)

# Scale numerical features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_numerical)

# One-hot encode categoricals
X_encoded = pd.get_dummies(X_categorical, drop_first=True)
```

**Tree Models (RF, XGBoost, LightGBM):**
```python
# No scaling needed
# Label encode categoricals
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
X['Outlet_Type'] = le.fit_transform(X['Outlet_Type'])
```

### 3. Expected Model Performance

**Based on EDA findings:**
- **Baseline (Ridge):** RMSE ~1,400-1,500
- **Random Forest:** RMSE ~1,200-1,300
- **XGBoost (Optimized):** RMSE **< 1,100** ⭐ (target)

**Why XGBoost will perform well:**
- Handles non-linear relationships (Item_MRP × Outlet_Type interactions)
- Robust to outliers
- Captures outlet-specific patterns
- Native handling of categorical features

---

## Feature Importance Predictions 🔮

**Expected Top 5 in Final Model:**
1. Item_MRP (confirmed by correlation)
2. Outlet_Avg_Sales (strong predictor)
3. Outlet_Type (major performance differences)
4. Item_Type (category effects)
5. Outlet_Age (maturity impact)

---

## Next Steps for Phase 3 (Modeling) 🚀

### Prepare Two Feature Sets:

**Set A (Linear Models):**
```python
features = [
    'Item_MRP', 'Outlet_Avg_Sales', 'Outlet_Age', 
    'Item_Visibility', 'Item_Weight', 'Price_per_Visibility'
]
# + One-hot encoded categoricals
# + Standard scaling
```

**Set B (Tree Models):**
```python
features = [
    'Item_MRP', 'Outlet_Avg_Sales', 'Outlet_Age',
    'Item_Visibility', 'Item_Visibility_MeanRatio',
    'Outlet_Type', 'Item_Type', 'Item_Fat_Content',
    'Outlet_Size', 'Outlet_Location_Type', 'Item_MRP_Category'
]
# + Label encoding
# + No scaling
```

---

## Visualization Files 📊

All plots saved to: `plots/`

### How to View:
```bash
# Open plots folder
cd plots

# View insights
type eda_insights.txt
```

### Plot Descriptions:

1. **01_target_variable_analysis.png**
   - Histogram with mean/median lines
   - Box plot for outlier detection
   - Q-Q plot for normality check

2. **02_numerical_features_distribution.png**
   - 11 histograms showing all numerical features
   - Includes mean and std dev annotations

3. **03_categorical_features_distribution.png**
   - Bar charts for 7 categorical features
   - Value counts displayed on bars

4. **04_correlation_heatmap.png**
   - Color-coded correlation matrix
   - Identifies multicollinearity issues

5. **05_sales_by_categories.png**
   - Box plots showing sales distribution by category
   - Red stars indicate means

6. **06_top_features_vs_sales.png**
   - Scatter plots with trend lines
   - Top 5 correlated features

7. **07_outlier_detection.png**
   - Outlier percentages by feature
   - IQR method results

---

## Statistics Summary

### Target Variable
- Mean: 2,181.29 | Median: 1,966.11
- Skewness: 1.18 (right-skewed)
- Outliers: 527 (6.2%)

### Numerical Features (11 total)
- Item_Weight, Item_Visibility, Item_MRP
- Outlet_Establishment_Year, Outlet_Age
- Item_Visibility_MeanRatio, Price_per_Visibility
- Outlet_Avg_Sales, Outlet_Median_Sales, Outlet_Std_Sales

### Categorical Features (7 total)
- Item_Fat_Content (3 values)
- Item_Type (16 values)
- Outlet_Size (3 values)  
- Outlet_Location_Type (3 values)
- Outlet_Type (4 values)
- Item_MRP_Category (3 values)
- Item_Type_Combined (3 values)

---

## Code Structure

```
ML/
├── 2_exploratory_analysis.py    ← EDA script
├── plots/                        ← 7 visualizations + insights
│   ├── 01_target_variable_analysis.png
│   ├── 02_numerical_features_distribution.png
│   ├── 03_categorical_features_distribution.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_sales_by_categories.png
│   ├── 06_top_features_vs_sales.png
│   ├── 07_outlier_detection.png
│   └── eda_insights.txt
└── processed_*.csv               ← Ready for modeling
```

---

## How to Use

### Run EDA:
```bash
python 2_exploratory_analysis.py
```

### View Results:
```python
import matplotlib.pyplot as plt
from matplotlib.image import imread

# View any plot
img = imread('plots/04_correlation_heatmap.png')
plt.figure(figsize=(14, 12))
plt.imshow(img)
plt.axis('off')
plt.show()
```

---

**Status:** ✅ Phase 2 COMPLETE - Ready for Phase 3 (Model Training)

**Key Takeaways:**
- ✅ Target is right-skewed (needs log transform for linear models)
- ✅ Item_MRP is strongest predictor (r=0.568)
- ✅ Outlet-level features critical (Avg_Sales, Type)
- ✅ Drop Outlet_Median_Sales (redundant, r=0.98 with Avg)
- ✅ XGBoost expected to achieve RMSE < 1,100
