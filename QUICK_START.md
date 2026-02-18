# 🚀 Quick Start Guide - Sales Prediction Pipeline

## Prerequisites
```bash
# Python 3.12 required
# Virtual environment recommended
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Dependencies
```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
scipy>=1.10.0
xgboost>=1.7.0
lightgbm>=3.3.0
joblib>=1.2.0
```

---

## Execution Sequence

### Option 1: Run All Phases Sequentially
```bash
# Phase 1: Data Preprocessing (~15s)
python 1_data_preprocessing.py

# Phase 2: Exploratory Data Analysis (~30s)
python 2_exploratory_analysis.py

# Phase 3: Model Training (~10 minutes)
python 3_model_training.py

# Phase 4: Generate Predictions (~20s)
python 4_generate_predictions.py
```

**Total Time**: ~11 minutes

---

### Option 2: Run Only Prediction (If Models Already Trained)
```bash
# Assumes models/ directory exists with trained models
python 4_generate_predictions.py
```

**Output**: `submission.csv` (ready for submission)

---

## Project Structure

```
ML/
├── Data (Input)
│   ├── train_v9rqX0R.csv          # 8,523 training samples
│   ├── test_AbJTz2l.csv           # 5,681 test samples
│   └── sample_submission_8RXa3c6.csv
│
├── Scripts (Execution Order)
│   ├── utils.py                    # Helper functions
│   ├── 1_data_preprocessing.py     # Phase 1
│   ├── 2_exploratory_analysis.py   # Phase 2
│   ├── 3_model_training.py         # Phase 3
│   └── 4_generate_predictions.py   # Phase 4
│
├── Configuration
│   ├── config.json                 # Centralized hyperparameters
│   └── requirements.txt
│
├── Output (Generated)
│   ├── submission.csv ⭐           # FINAL OUTPUT
│   ├── processed_*.csv             # Processed data
│   ├── models/*.pkl                # Trained models
│   ├── results/*.csv               # Model results
│   └── plots/*.png                 # Visualizations
│
└── Documentation
    ├── README.md
    ├── PHASE1-4_SUMMARY.md
    ├── PROJECT_COMPLETE.md
    └── HYPERPARAMETER_TUNING_ANALYSIS.md
```

---

## Phase-by-Phase Breakdown

### Phase 1: Data Preprocessing
**Script**: `1_data_preprocessing.py`  
**Duration**: ~15 seconds

**Input**:
- `train_v9rqX0R.csv`
- `test_AbJTz2l.csv`

**Processing**:
1. Handle missing values (Item_Weight, Outlet_Size)
2. Fix Item_Visibility zeros
3. Standardize Item_Fat_Content
4. Create 8 new features:
   - Outlet_Age
   - Item_MRP_Category
   - Item_Type_Combined
   - Item_Visibility_MeanRatio
   - Price_per_Visibility
   - Outlet_Avg_Sales
   - Outlet_Median_Sales
   - Outlet_Std_Sales

**Output**:
- `processed_train.csv` (8,523 × 20)
- `processed_X_train.csv` (8,523 × 18)
- `processed_y_train.csv` (8,523 × 1)
- `processed_X_test.csv` (5,681 × 19)

---

### Phase 2: Exploratory Data Analysis
**Script**: `2_exploratory_analysis.py`  
**Duration**: ~30 seconds

**Processing**:
1. Target variable analysis (distribution, skewness)
2. Numerical features analysis
3. Categorical features analysis
4. Correlation heatmap
5. Sales by outlet type
6. Sales by item type
7. Outlier detection

**Output**:
- 7 PNG plots in `plots/`
- `plots/eda_insights.txt`

**Key Findings**:
- Item_MRP: 0.568 correlation (strongest)
- Outlet_Avg_Sales: 0.491 correlation
- Target right-skewed (1.18)
- Outlet_Median_Sales multicollinear (0.98)

---

### Phase 3: Model Training
**Script**: `3_model_training.py`  
**Duration**: ~10 minutes

**Models Trained** (with hyperparameter tuning):
1. Ridge Regression (20 fits, GridSearchCV)
2. Decision Tree (75 fits, 15 iterations)
3. Random Forest (125 fits, 25 iterations)
4. **XGBoost** (150 fits, 30 iterations) ⭐ **BEST**
5. LightGBM (125 fits, 25 iterations)

**Total**: 495 model fits

**Output**:
- `models/xgboost.pkl` (best model)
- `models/random_forest.pkl`
- `models/lightgbm.pkl`
- `models/ridge_regression.pkl`
- `models/decision_tree.pkl`
- `models/label_encoders_tree.pkl`
- `models/scaler_linear.pkl`
- `results/model_results.csv`
- `plots/08_model_comparison.png`

**Best Result**: XGBoost RMSE 1,080.76 < 1,100 target ✅

---

### Phase 4: Generate Predictions
**Script**: `4_generate_predictions.py`  
**Duration**: ~20 seconds

**Processing**:
1. Load best model (XGBoost)
2. Load preprocessing artifacts
3. Prepare test features (label encoding)
4. Generate predictions (5,681 samples)
5. Create submission file
6. Analyze feature importance
7. Visualize prediction distribution

**Output**:
- `submission.csv` ⭐ **FINAL OUTPUT**
- `results/feature_importance.csv`
- `plots/09_feature_importance.png`
- `plots/10_prediction_analysis.png`

---

## Configuration File (config.json)

### Key Sections

```json
{
  "data": {
    "train_file": "train_v9rqX0R.csv",
    "test_file": "test_AbJTz2l.csv",
    "output_submission": "submission.csv",
    "random_state": 42,
    "cv_folds": 5
  },
  
  "models": {
    "xgboost": {
      "enabled": true,
      "params": {
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7, 9],
        "n_estimators": [100, 200, 300, 500],
        ...
      },
      "tuning": {
        "method": "randomized",
        "n_iter": 30,
        "cv": 5
      }
    },
    ...
  },
  
  "evaluation": {
    "primary_metric": "neg_root_mean_squared_error",
    "target_rmse": 1100
  }
}
```

**Modification**:
- Edit `n_iter` to change hyperparameter search iterations
- Edit `params` ranges to modify search space
- Edit `target_rmse` to change target metric

---

## Troubleshooting

### Issue: ModuleNotFoundError
```bash
# Solution: Install missing package
pip install <package_name>

# Or reinstall all
pip install -r requirements.txt
```

### Issue: FileNotFoundError (train_v9rqX0R.csv)
```bash
# Solution: Ensure CSV files are in project root
ls *.csv  # Should show train_v9rqX0R.csv, test_AbJTz2l.csv
```

### Issue: Memory Error
```bash
# Solution: Reduce n_jobs in config.json
# Change "n_jobs": [-1] to "n_jobs": [1]
```

### Issue: Model Training Takes Too Long
```bash
# Solution 1: Reduce iterations in config.json
# xgboost: "n_iter": 30 → "n_iter": 10
# random_forest: "n_iter": 25 → "n_iter": 10

# Solution 2: Disable slow models
# Set "enabled": false for random_forest, lightgbm
```

---

## Validation Checklist

Before submission, verify:

- [ ] `submission.csv` exists
- [ ] File has 5,682 lines (1 header + 5,681 data)
- [ ] Columns: Item_Identifier, Outlet_Identifier, Item_Outlet_Sales
- [ ] No missing values in predictions
- [ ] All predictions are positive numbers
- [ ] File format matches `sample_submission_8RXa3c6.csv`

**Validation Command**:
```bash
# Check file structure
python -c "import pandas as pd; df = pd.read_csv('submission.csv'); print(f'Shape: {df.shape}'); print(f'Columns: {list(df.columns)}'); print(f'Missing: {df.isnull().sum().sum()}'); print(f'Min: {df[\"Item_Outlet_Sales\"].min():.2f}'); print(f'Max: {df[\"Item_Outlet_Sales\"].max():.2f}')"
```

Expected output:
```
Shape: (5681, 3)
Columns: ['Item_Identifier', 'Outlet_Identifier', 'Item_Outlet_Sales']
Missing: 0
Min: 24.03
Max: 6386.65
```

---

## Expected Results

### Model Performance
| Model | RMSE | Status |
|-------|------|--------|
| XGBoost | 1,080.76 | ✅ Best |
| Random Forest | 1,088.61 | ✅ |
| LightGBM | 1,088.69 | ✅ |
| Ridge | 1,129.57 | ✅ |
| Decision Tree | 1,186.10 | ✅ |

### Submission File
- **Rows**: 5,681
- **Columns**: 3 (Item_Identifier, Outlet_Identifier, Item_Outlet_Sales)
- **Mean Prediction**: ~2,180.91
- **Format**: CSV

---

## Quick Commands

```bash
# Full pipeline
python 1_data_preprocessing.py && python 2_exploratory_analysis.py && python 3_model_training.py && python 4_generate_predictions.py

# Visualize results after training
python visualize_model_results.py

# Compile results if training interrupted
python compile_results.py

# Check submission format
head -5 submission.csv
tail -5 submission.csv
wc -l submission.csv  # Should be 5682
```

---

## Performance Optimization

### Speed Up Training
1. **Reduce iterations**: Edit `n_iter` in config.json
2. **Use fewer folds**: Change `cv_folds` from 5 to 3
3. **Disable models**: Set `"enabled": false` for slow models
4. **Reduce parameter space**: Remove parameter values from ranges

### Improve Accuracy
1. **Increase iterations**: xgboost `n_iter` from 30 to 50
2. **Expand parameter space**: Add more values to search
3. **Ensemble models**: Combine XGBoost + Random Forest
4. **Feature engineering**: Create interaction features

---

## File Sizes

| File | Size | Type |
|------|------|------|
| train_v9rqX0R.csv | ~350 KB | Input |
| test_AbJTz2l.csv | ~235 KB | Input |
| submission.csv | ~135 KB | **Output** |
| xgboost.pkl | ~500 KB | Model |
| All plots (10) | ~5 MB | Visualization |

**Total Disk Space**: ~10 MB (including all artifacts)

---

## Success Indicators

✅ **Phase 1 Success**:
- No missing values in processed data
- 8 new features created
- Files: processed_train.csv, processed_X_train.csv, processed_y_train.csv

✅ **Phase 2 Success**:
- 7 plots generated in plots/ directory
- eda_insights.txt created
- Item_MRP correlation ≈ 0.568

✅ **Phase 3 Success**:
- 5 model PKL files in models/ directory
- model_results.csv shows all models
- Best RMSE < 1,100 (target)

✅ **Phase 4 Success**:
- submission.csv created with 5,681 predictions
- Feature importance analyzed
- Prediction mean ≈ 2,180 (matches training)

---

## Next Steps After Submission

1. **Submit to Competition**: Upload `submission.csv`
2. **Check Leaderboard**: Compare public score to CV RMSE (1,080.76)
3. **Iterate**: If score differs significantly, investigate overfitting
4. **Deploy to Production**: Use 4_generate_predictions.py as batch pipeline
5. **Monitor Performance**: Track prediction drift over time

---

## Support & Documentation

- **Full Documentation**: See `PROJECT_COMPLETE.md`
- **Preprocessing Details**: See `PREPROCESSING.md`
- **Hyperparameter Tuning**: See `HYPERPARAMETER_TUNING_ANALYSIS.md`
- **Phase Summaries**: See `PHASE1-4_SUMMARY.md`

---

**Ready to execute!** 🚀

Start with: `python 1_data_preprocessing.py`
