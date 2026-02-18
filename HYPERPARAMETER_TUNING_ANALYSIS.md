# Hyperparameter Tuning Analysis - Phase 3

## Question 1: Were Hyperparameters Optimized for EACH ML Algorithm?

### ✅ YES - All 5 trained models had hyperparameter optimization

| Model | Optimization Method | Status |
|-------|---------------------|--------|
| **Ridge Regression** | ✓ GridSearchCV | Completed |
| **Decision Tree** | ✓ RandomizedSearchCV | Completed |
| **Random Forest** | ✓ RandomizedSearchCV | Completed |
| **XGBoost** | ✓ RandomizedSearchCV | Completed |
| **LightGBM** | ✓ RandomizedSearchCV | Completed |
| Gradient Boosting | ✓ RandomizedSearchCV | Not completed (interrupted) |

---

## Question 2: How Many Iterations Were Required for Each ML Technique?

### Detailed Iteration Breakdown

#### 1. Ridge Regression
- **Search Method**: GridSearchCV (Exhaustive)
- **Parameter Combinations**: 4
  - alpha: [0.1, 1.0, 10.0, 100.0] → 4 values
  - fit_intercept: [true] → 1 value
  - solver: ["auto"] → 1 value
  - **Total combinations**: 4 × 1 × 1 = **4**
- **CV Folds**: 5
- **Total Model Fits**: 4 combinations × 5 folds = **20 fits**
- **Result**: Best alpha = 100.0

#### 2. Decision Tree
- **Search Method**: RandomizedSearchCV
- **Iterations**: 15
- **Parameter Space**:
  - max_depth: [10, 15, 20, 25, null] → 5 values
  - min_samples_split: [2, 5, 10] → 3 values
  - min_samples_leaf: [1, 2, 4] → 3 values
  - **Total possible combinations**: 5 × 3 × 3 = 45
  - **Sampled combinations**: 15 (33% of search space)
- **CV Folds**: 5
- **Total Model Fits**: 15 iterations × 5 folds = **75 fits**
- **Result**: max_depth=10, min_samples_split=10, min_samples_leaf=4

#### 3. Random Forest
- **Search Method**: RandomizedSearchCV
- **Iterations**: 25
- **Parameter Space**:
  - n_estimators: [100, 200, 300, 500] → 4 values
  - max_depth: [10, 15, 20, 25, null] → 5 values
  - min_samples_split: [2, 5, 10] → 3 values
  - min_samples_leaf: [1, 2, 4] → 3 values
  - max_features: ["sqrt", "log2"] → 2 values
  - **Total possible combinations**: 4 × 5 × 3 × 3 × 2 = 360
  - **Sampled combinations**: 25 (7% of search space)
- **CV Folds**: 5
- **Total Model Fits**: 25 iterations × 5 folds = **125 fits**
- **Result**: n_estimators=200, max_depth=10, min_samples_split=10, min_samples_leaf=4, max_features='sqrt'

#### 4. XGBoost ⭐ (Most Extensive)
- **Search Method**: RandomizedSearchCV
- **Iterations**: 30 (HIGHEST)
- **Parameter Space**:
  - learning_rate: [0.01, 0.05, 0.1, 0.2] → 4 values
  - max_depth: [3, 5, 7, 9] → 4 values
  - n_estimators: [100, 200, 300, 500] → 4 values
  - subsample: [0.7, 0.8, 0.9, 1.0] → 4 values
  - colsample_bytree: [0.7, 0.8, 0.9, 1.0] → 4 values
  - min_child_weight: [1, 3, 5] → 3 values
  - gamma: [0, 0.1, .2] → 3 values
  - **Total possible combinations**: 4 × 4 × 4 × 4 × 4 × 3 × 3 = 18,432
  - **Sampled combinations**: 30 (0.16% of search space)
- **CV Folds**: 5
- **Total Model Fits**: 30 iterations × 5 folds = **150 fits**
- **Early Stopping**: Configured (50 rounds) but not used in RandomizedSearchCV
- **Result**: learning_rate=0.01, max_depth=3, n_estimators=500, subsample=0.9, colsample_bytree=0.9, min_child_weight=1, gamma=0.1

#### 5. LightGBM
- **Search Method**: RandomizedSearchCV
- **Iterations**: 25
- **Parameter Space**:
  - learning_rate: [0.01, 0.05, 0.1] → 3 values
  - num_leaves: [31, 50, 70, 100] → 4 values
  - n_estimators: [100, 200, 300, 500] → 4 values
  - min_child_samples: [20, 30, 50] → 3 values
  - subsample: [0.8, 0.9, 1.0] → 3 values
  - colsample_bytree: [0.8, 0.9, 1.0] → 3 values
  - **Total possible combinations**: 3 × 4 × 4 × 3 × 3 × 3 = 1,296
  - **Sampled combinations**: 25 (1.9% of search space)
- **CV Folds**: 5
- **Total Model Fits**: 25 iterations × 5 folds = **125 fits**
- **Early Stopping**: Configured (50 rounds) but not used in RandomizedSearchCV
- **Result**: learning_rate=0.01, num_leaves=31, n_estimators=300, min_child_samples=20, subsample=1.0, colsample_bytree=1.0

#### 6. Gradient Boosting (Incomplete)
- **Search Method**: RandomizedSearchCV
- **Iterations**: 20 (configured)
- **Parameter Space**:
  - learning_rate: [0.01, 0.05, 0.1] → 3 values
  - n_estimators: [100, 200, 300] → 3 values
  - max_depth: [3, 5, 7] → 3 values
  - min_samples_split: [2, 5, 10] → 3 values
  - min_samples_leaf: [1, 2, 4] → 3 values
  - subsample: [0.8, 0.9, 1.0] → 3 values
  - **Total possible combinations**: 3 × 3 × 3 × 3 × 3 × 3 = 729
  - **Sampled combinations**: 20 (2.7% of search space)
- **CV Folds**: 5
- **Total Model Fits**: 20 iterations × 5 folds = **100 fits** (if completed)
- **Status**: Training interrupted

### Summary Table: Iterations per Model

| Model | Search Method | Iterations | CV Folds | Total Fits | Search Space Coverage |
|-------|---------------|------------|----------|------------|----------------------|
| Ridge Regression | Grid | 4 | 5 | **20** | 100% (exhaustive) |
| Decision Tree | Randomized | 15 | 5 | **75** | 33% of 45 combinations |
| Random Forest | Randomized | 25 | 5 | **125** | 7% of 360 combinations |
| **XGBoost** | Randomized | **30** | 5 | **150** ⭐ | 0.16% of 18,432 combinations |
| LightGBM | Randomized | 25 | 5 | **125** | 1.9% of 1,296 combinations |
| Gradient Boosting | Randomized | 20 | 5 | 100 | 2.7% of 729 combinations |

**Total Model Fits (Successful)**: 20 + 75 + 125 + 150 + 125 = **495 model training runs**

---

## Question 3: What Was the Criteria to Conclude the Iterations for Hyperparameter Tuning?

### Stopping Criteria Breakdown

#### A. GridSearchCV (Ridge Regression)
**Stopping Criterion**: **Exhaustive Search**
- Explores ALL possible hyperparameter combinations
- Stops when all 4 combinations are evaluated
- **No early termination** - deterministic stopping condition
- Guaranteed to find the global optimum within the search space

**Configuration**:
```python
GridSearchCV(
    estimator=Ridge(),
    param_grid={'alpha': [0.1, 1.0, 10.0, 100.0], ...},
    cv=5,  # Each combination evaluated with 5-fold CV
    scoring='neg_root_mean_squared_error'
)
```

**Decision Logic**:
1. Test all 4 alpha values with 5-fold CV
2. Select alpha with lowest average CV RMSE
3. Stop (all combinations tested)

---

#### B. RandomizedSearchCV (All Tree Models)
**Stopping Criterion**: **Fixed Iteration Count (n_iter)**

**Decision Logic**:
1. **Pre-determined iterations**: n_iter specified in config.json
   - Decision Tree: n_iter = 15
   - Random Forest: n_iter = 25
   - XGBoost: n_iter = 30 (highest priority)
   - LightGBM: n_iter = 25
   - Gradient Boosting: n_iter = 20

2. **Random Sampling**: For each iteration:
   - Randomly sample 1 hyperparameter combination
   - Evaluate with 5-fold cross-validation
   - Record CV RMSE score

3. **Selection**: After all n_iter iterations:
   - Select combination with **lowest average CV RMSE**
   - Return best_estimator_ as final model

4. **Early Stopping NOT Used**: 
   - XGBoost and LightGBM have `early_stopping_rounds=50` configured
   - BUT this applies to **individual model training**, not RandomizedSearchCV
   - RandomizedSearchCV always runs full n_iter iterations

**Configuration Example (XGBoost)**:
```python
RandomizedSearchCV(
    estimator=XGBRegressor(),
    param_distributions={...},  # 18,432 possible combinations
    n_iter=30,  # STOPPING CRITERION: Run exactly 30 iterations
    cv=5,       # Each iteration: 5-fold CV
    scoring='neg_root_mean_squared_error',
    random_state=42  # Reproducibility
)
```

---

### Why These Iteration Counts?

#### Strategic Allocation Based on Model Complexity

| Model | n_iter | Rationale |
|-------|--------|-----------|
| **XGBoost** | **30** | Highest complexity (18,432 combinations), priority for accuracy |
| Random Forest | 25 | High complexity (360 combinations), ensemble method |
| LightGBM | 25 | Moderate complexity (1,296 combinations), gradient boosting |
| Gradient Boosting | 20 | Moderate complexity (729 combinations) |
| Decision Tree | 15 | Simplest model (45 combinations), single tree |
| Ridge Regression | 4 | Grid search (exhaustive for 4 parameters) |

**Trade-off Considerations**:
- **Higher n_iter** = Better chance of finding optimal hyperparameters BUT longer training time
- **Lower n_iter** = Faster training BUT may miss optimal configuration
- **XGBoost got 30 iterations** because:
  1. Largest search space (18,432 combinations)
  2. Expected to be best performer (gradient boosting)
  3. Priority on accuracy over speed (per project config)

---

### Cross-Validation Criterion

**ALL models used 5-Fold Cross-Validation**:

```
Training Data (8,523 samples)
│
├─ Fold 1: Train on 6,818 samples, validate on 1,705 samples → RMSE₁
├─ Fold 2: Train on 6,818 samples, validate on 1,705 samples → RMSE₂
├─ Fold 3: Train on 6,818 samples, validate on 1,705 samples → RMSE₃
├─ Fold 4: Train on 6,818 samples, validate on 1,705 samples → RMSE₄
└─ Fold 5: Train on 6,818 samples, validate on 1,705 samples → RMSE₅

Final Score: Average(RMSE₁, RMSE₂, RMSE₃, RMSE₄, RMSE₅)
```

**Selection Criterion**:
- Minimize **mean CV RMSE** across 5 folds
- Standard deviation tracks prediction stability

---

### Scoring Metric: neg_root_mean_squared_error

**Why Negative RMSE?**
- Scikit-learn's convention: Higher scores are better
- RMSE: Lower is better (minimize error)
- Solution: Use negative RMSE (higher = better in sklearn)
- Formula: `score = -sqrt(mean((y_true - y_pred)²))`

**Target**: RMSE < 1,100
- **XGBoost achieved**: 1,080.76 ✓

---

## Summary: Three-Level Stopping Criteria

### Level 1: Hyperparameter Search Stopping
- **Grid Search**: Stop when all combinations tested
- **Randomized Search**: Stop after n_iter iterations

### Level 2: Cross-Validation
- **Always 5 folds** for every hyperparameter combination
- Provides robust performance estimate

### Level 3: Model Selection
- **Best hyperparameters**: Minimum average CV RMSE
- **Best model overall**: XGBoost with RMSE 1,080.76

---

## Key Insights

1. **XGBoost received most tuning effort**: 30 iterations vs 15-25 for others
2. **Randomized search is efficient**: Samples <3% of search space for complex models
3. **No dynamic early stopping**: Fixed n_iter ensures consistent exploration
4. **5-fold CV prevents overfitting**: Every hyperparameter tested on 5 different train/val splits
5. **Grid search only for Ridge**: Small search space (4 values) allows exhaustive search

---

## Validation of Approach

**Question**: Were 30 iterations enough for XGBoost?

**Evidence**:
- Final RMSE: 1,080.76 (19.24 under target)
- CV Std: 12.80 (very stable)
- Best params found: learning_rate=0.01, n_estimators=500, max_depth=3
- These are sensible values (low LR + high estimators = good generalization)

**Conclusion**: ✅ Yes, 30 iterations successfully found near-optimal configuration

---

## Total Computational Cost

| Metric | Value |
|--------|-------|
| Total Models Trained | 495 |
| Total Training Time | ~9.4 minutes (561.74s) |
| Fastest Model | Decision Tree (5.33s) |
| Slowest Model | Random Forest (203.31s) |
| Best Model Training | XGBoost (145.17s) |
| Average Time per Fit | 1.13 seconds |

**Efficiency**: 495 model evaluations in <10 minutes demonstrates effective parallelization (n_jobs=-1)
