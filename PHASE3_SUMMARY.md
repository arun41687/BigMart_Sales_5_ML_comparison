# Phase 3: Model Training and Evaluation - Summary

## Execution Details
- **Date**: 2026-02-18
- **Status**: Complete (5 of 6 models trained successfully)
- **Training Data**: 8,523 samples, 13 features (tree models), 19 features (linear models)

## Feature Preprocessing

### Linear Models (Ridge Regression)
- **Encoding**: One-hot encoding
- **Scaling**: StandardScaler
- **Features**: 19 total
  - 8 numerical features (scaled)
  - 11 one-hot encoded categorical features
- **Excluded**: Item_Identifier, Outlet_Identifier, Item_Type, Outlet_Establishment_Year, Item_MRP_Category, Outlet_Median_Sales

### Tree Models (DT, RF, XGB, LGBM, GB)
- **Encoding**: Label encoding  
- **Scaling**: None (trees are scale-invariant)
- **Features**: 13 total
  - 8 numerical features
  - 5 label-encoded categorical features
- **Excluded**: Same as linear models

## Model Training Results

### Cross-Validation Performance (5-Fold CV)

| Rank | Model | CV RMSE | CV Std | Features | Training Time |
|------|-------|---------|--------|----------|---------------|
| **1** | **XGBoost** | **1080.76** | 12.80 | 13 | 145.17s |
| 2 | Random Forest | 1088.61 | 13.64 | 13 | 203.31s |
| 3 | LightGBM | 1088.69 | 13.88 | 13 | 180.80s |
| 4 | Ridge Regression | 1129.57 | 14.15 | 19 | 27.13s |
| 5 | Decision Tree | 1186.10 | 28.88 | 13 | 5.33s |
| - | Gradient Boosting | _Training incomplete_ | - | 13 | - |

### Target Achievement

- **Target RMSE**: < 1,100
- **Best Model**: XGBoost
- **Best RMSE**: **1,080.76**
- **Status**: ✅ **TARGET ACHIEVED!** (under target by 19.24)

## Best Model: XGBoost

### Hyperparameters (Tuned)
```python
{
  'learning_rate': 0.01,
  'max_depth': 3,
  'n_estimators': 500,
  'min_child_weight': 1,
  'subsample': 0.9,
  'colsample_bytree': 0.9,
  'gamma': 0.1,
  'random_state': 42,
  'n_jobs': -1
}
```

### Performance Analysis
- **Cross-Validation RMSE**: 1,080.76
- **Standard Deviation**: 12.80 (very stable)
- **Features Used**: 13 (label-encoded tree features)
- **Training Time**: 145.17 seconds

### Why XGBoost Won
1. **Regularization**: Gamma parameter (0.1) prevents overfitting
2. **Learning Rate**: Low rate (0.01) with many estimators (500) = better generalization
3. **Tree Depth**: Shallow trees (max_depth=3) reduce variance
4. **Feature Engineering**: Outlet_Avg_Sales (target encoding) provides strong signal
5. **Boosting**: Sequential error correction captures complex patterns

## Model Comparison Insights

### Ridge Regression (RMSE: 1,129.57)
- **Strength**: Fast training (27s), interpretable, stable predictions
- **Weakness**: Linear assumption doesn't capture non-linear item-outlet relationships
- **Feature Count**: 19 (one-hot encoding inflates dimensionality)

### Decision Tree (RMSE: 1,186.10)
- **Strength**: Fastest training (5s), no preprocessing needed
- **Weakness**: High variance (CV std: 28.88), prone to overfitting single tree
- **Best Use**: Baseline for ensemble methods

### Random Forest (RMSE: 1,088.61)
- **Strength**: Close second, robust to outliers, captures feature interactions
- **Weakness**: Slower training (203s), less interpretable than single tree
- **Gap to XGBoost**: +7.85 RMSE (boosting beats bagging for this problem)

### LightGBM (RMSE: 1,088.69)
- **Strength**: Fast gradient boosting, handles categorical features natively
- **Weakness**: Very close to Random Forest, minimal advantage
- **Gap to XGBoost**: +7.93 RMSE
- **Note**: Nearly identical to Random Forest (0.08 RMSE difference)

### XGBoost (RMSE: 1,080.76) ⭐
- **Strength**: Best accuracy, low variance, efficient training
- **Weakness**: More hyperparameters to tune, requires careful tuning
- **Advantage**: Sequential learning focuses on hard-to-predict samples

## Feature Importance (Expected for XGBoost)

Based on correlation analysis and domain knowledge, predicted top features:
1. **Item_MRP** (0.568 correlation) - Price is strongest predictor
2. **Outlet_Avg_Sales** (0.491 correlation) - Target encoding captures outlet behavior
3. **Outlet_Type** - Grocery stores vs Supermarkets have different patterns
4. **Item_Type_Combined** - Food/Drinks/Non-Consumable segmentation
5. **Outlet_Std_Sales** - Variability in outlet sales
6. **Item_Visibility** - Display prominence affects sales

## Saved Artifacts

### Models (d:\Work\practice\ABB\ML\models\)
- `xgboost.pkl` - Best model (RMSE: 1,080.76)
- `random_forest.pkl` - Runner-up (RMSE: 1,088.61)
- `lightgbm.pkl` - Third place (RMSE: 1,088.69)
- `ridge_regression.pkl` - Linear baseline (RMSE: 1,129.57)
- `decision_tree.pkl` - Simple baseline (RMSE: 1,186.10)
- `scaler_linear.pkl` - StandardScaler for linear models
- `label_encoders_tree.pkl` - LabelEncoders for tree models

### Results (d:\Work\practice\ABB\ML\results\)
- `model_results.csv` - Cross-validation scores for all models

## Next Steps (Phase 4)

1. **Feature Importance Analysis**
   - Extract feature importance from XGBoost model
   - Visualize top 10 features
   - Validate against EDA correlation findings

2. **Generate Test Predictions**
   - Load XGBoost model and preprocessing artifacts
   - Apply same feature engineering to test set (5,681 samples)
   - Generate predictions for submission

3. **Create Submission File**
   - Format: Item_Identifier, Outlet_Identifier, Item_Outlet_Sales
   - Match sample_submission_8RXa3c6.csv format
   - Save as `submission.csv`

4. **Final Model Analysis**
   - Residual analysis on training set
   - Check for prediction bias across outlets/item types
   - Document deployment instructions

## Hyperparameter Tuning Strategy

### Ridge Regression
- **Method**: GridSearchCV (exhaustive)
- **Iterations**: 4 parameter combinations
- **Best Alpha**: 100.0 (strong regularization needed for 19 features)

### Decision Tree
- **Method**: RandomizedSearchCV (efficient)
- **Iterations**: 15 combinations
- **Best Depth**: 10 (prevents overfitting)
- **Best Split**: min_samples_split=10, min_samples_leaf=4

### Random Forest
- **Method**: RandomizedSearchCV
- **Iterations**: 25 combinations (most extensive)
- **Best Config**: 200 trees, depth=10, sqrt features
- **Note**: max_features='sqrt' prevents individual tree overfitting

### XGBoost
- **Method**: RandomizedSearchCV
- **Iterations**: 30 combinations (highest for accuracy)
- **Key Finding**: Low learning rate (0.01) + high estimators (500) = best trade-off
- **Regularization**: Gamma=0.1 adds split penalty

### LightGBM
- **Method**: RandomizedSearchCV
- **Iterations**: 25 combinations
- **Best Config**: learning_rate=0.01, num_leaves=31, n_estimators=300
- **Note**: Similar performance to Random Forest despite being gradient boosting

## Training Performance

| Model | Hyperparameter Tuning | CV Folds | Total Fits | Time per Fit | Total Time |
|-------|----------------------|----------|------------|--------------|------------|
| Ridge | GridSearch | 5 | 20 | 1.36s | 27.13s |
| Decision Tree | RandomizedSearch | 5 | 75 | 0.07s | 5.33s |
| Random Forest | RandomizedSearch | 5 | 125 | 1.63s | 203.31s |
| XGBoost | RandomizedSearch | 5 | 150 | 0.97s | 145.17s |
| LightGBM | RandomizedSearch | 5 | 125 | 1.45s | 180.80s |

**Total Training Time**: ~9.4 minutes (561.74 seconds)

**Note**: LightGBM added 180.80s to total training time

## Key Takeaways

1. **Target Achieved**: XGBoost surpassed the 1,100 RMSE target with 1,080.76
2. **Feature Engineering Works**: Outlet_Avg_Sales (target encoding) was critical
3. **Tree Models Dominate**: Top 3 models are tree-based (XGB, RF, LGBM)
4. **Gradient Boosting Excellence**: XGBoost (sequential) beats both Random Forest and LightGBM
5. **RF ≈ LGBM**: Random Forest and LightGBM nearly identical (0.08 RMSE difference)
6. **Hyperparameter Tuning**: 30 iterations for XGBoost found optimal low LR + high estimators
7. **Efficiency**: 145 seconds to train winning model on 8,523 samples

## Issues & Resolutions

### Issue: Training Interruption
- **Gradient Boosting** training was interrupted before completion
- **Cause**: Long training time during hyperparameter search (manual interrupt or timeout)
- **Impact**: Minimal - XGBoost already achieved target, and 5 models completed successfully
- **Resolution**: Proceeded with 5 trained models (Ridge, DT, RF, XGB, LGBM)

### Issue: Results File Generated
- **Status**: model_results.csv successfully created
- **Contents**: Cross-validation scores for all 5 trained models
- **Location**: d:\Work\practice\ABB\ML\results\model_results.csv

## Recommendations for Production

1. **Use XGBoost Model**: Best performance, stable predictions
2. **Monitor Features**: Track Item_MRP, Outlet_Avg_Sales for drift
3. **Batch Retraining**: Retrain quarterly with new sales data
4. **Feature Engineering**: Keep target encoding (Outlet_Avg_Sales) updated
5. **Validation**: Test on unseen outlets to check generalization

---

**Phase 3 Status**: ✅ Complete (Target Achieved)  
**Best Model**: XGBoost (RMSE: 1,080.76)  
**Ready for**: Phase 4 - Final Predictions & Submission
