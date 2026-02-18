"""
Compile results from trained models and create summary
"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import cross_val_score
from utils import load_config
import warnings
warnings.filterwarnings('ignore')

def compile_results():
    """Compile and save results from all trained models"""
    
    config = load_config()
    
    # Load data
    X_train = pd.read_csv('processed_X_train.csv')
    y_train = pd.read_csv('processed_y_train.csv').values.ravel()
    
    # Drop redundant features
    drop_cols = ['Outlet_Median_Sales']
    X_train = X_train.drop(columns=[col for col in drop_cols if col in X_train.columns])
    
    # Load preprocessing artifacts
    scaler = joblib.load('models/scaler_linear.pkl')
    label_encoders = joblib.load('models/label_encoders_tree.pkl')
    
    # Prepare features
    from sklearn.preprocessing import LabelEncoder
    
    # Linear features
    X_train_linear = X_train.copy()
    exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                   'Outlet_Establishment_Year', 'Item_MRP_Category']
    X_train_linear = X_train_linear.drop(columns=[col for col in exclude_cols if col in X_train_linear.columns])
    cat_cols_linear = X_train_linear.select_dtypes(include=['object']).columns.tolist()
    num_cols = X_train_linear.select_dtypes(include=['int64', 'float64']).columns.tolist()
    X_train_linear = pd.get_dummies(X_train_linear, columns=cat_cols_linear, drop_first=True)
    X_train_linear[num_cols] = scaler.transform(X_train_linear[num_cols])
    
    # Tree features
    X_train_tree = X_train.copy()
    X_train_tree = X_train_tree.drop(columns=[col for col in exclude_cols if col in X_train_tree.columns])
    cat_cols_tree = X_train_tree.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols_tree:
        X_train_tree[col] = label_encoders[col].transform(X_train_tree[col].astype(str))
    
    # Evaluate models
    results = []
    
    models_info = [
        ('Ridge Regression', 'models/ridge_regression.pkl', X_train_linear),
        ('Decision Tree', 'models/decision_tree.pkl', X_train_tree),
        ('Random Forest', 'models/random_forest.pkl', X_train_tree),
        ('XGBoost', 'models/xgboost.pkl', X_train_tree),
        ('LightGBM', 'models/lightgbm.pkl', X_train_tree),
    ]
    
    # Check for gradient boosting
    if Path('models/gradient_boosting.pkl').exists():
        models_info.append(('Gradient Boosting', 'models/gradient_boosting.pkl', X_train_tree))
    
    for model_name, model_path, X_features in models_info:
        print(f"Evaluating {model_name}...")
        
        try:
            model = joblib.load(model_path)
            
            # Cross-validation
            cv_scores = cross_val_score(
                model,
                X_features,
                y_train,
                cv=config['data']['cv_folds'],
                scoring=config['evaluation']['primary_metric'],
                n_jobs=-1
            )
            
            cv_rmse = -cv_scores.mean()
            cv_std = cv_scores.std()
            
            results.append({
                'model': model_name,
                'cv_rmse': cv_rmse,
                'cv_std': cv_std,
                'n_features': X_features.shape[1]
            })
            
            print(f"  CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
            
        except Exception as e:
            print(f"  Error: {e}")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('cv_rmse')
    
    results_path = Path(config['output']['results_dir']) / config['output']['results_csv']
    results_df.to_csv(results_path, index=False)
    
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    print(results_df.to_string(index=False))
    print("\n")
    
    # Find best model
    best_idx = results_df['cv_rmse'].idxmin()
    best_model_name = results_df.loc[best_idx, 'model']
    best_rmse = results_df.loc[best_idx, 'cv_rmse']
    
    print(f"Best Model: {best_model_name}")
    print(f"Best CV RMSE: {best_rmse:.2f}")
    print(f"Target RMSE: {config['evaluation']['target_rmse']}")
    
    if best_rmse < config['evaluation']['target_rmse']:
        print("✓ TARGET ACHIEVED!\n")
    else:
        print(f"⚠ Target not met (diff: {best_rmse - config['evaluation']['target_rmse']:.2f})\n")
    
    return results_df

if __name__ == "__main__":
    compile_results()
