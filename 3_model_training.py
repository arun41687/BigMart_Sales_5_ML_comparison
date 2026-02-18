"""
Phase 3: Model Training and Evaluation
======================================
Implements 6 ML models with hyperparameter tuning:
1. Ridge Regression (with one-hot encoding)
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM
6. Gradient Boosting

Author: ML Pipeline
Date: 2026-02-18
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
from datetime import datetime

# Scikit-learn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# XGBoost and LightGBM
import xgboost as xgb
import lightgbm as lgb

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Local imports
from utils import load_config


class ModelTrainer:
    """Handles model training, tuning, and evaluation"""
    
    def __init__(self, config_path='config.json'):
        """Initialize trainer with configuration"""
        self.config = load_config(config_path)
        self.results = []
        self.best_model = None
        self.best_score = float('inf')
        
        # Create output directories
        Path(self.config['output']['models_dir']).mkdir(exist_ok=True)
        Path(self.config['output']['results_dir']).mkdir(exist_ok=True)
        
    def load_processed_data(self):
        """Load preprocessed training data"""
        print("Loading processed data...")
        
        X_train = pd.read_csv('processed_X_train.csv')
        y_train = pd.read_csv('processed_y_train.csv')
        X_test = pd.read_csv('processed_X_test.csv')
        
        # Drop redundant features identified during EDA
        drop_cols = ['Outlet_Median_Sales']
        X_train = X_train.drop(columns=[col for col in drop_cols if col in X_train.columns])
        X_test = X_test.drop(columns=[col for col in drop_cols if col in X_test.columns])
        
        # Flatten y_train if it's a DataFrame
        if isinstance(y_train, pd.DataFrame):
            y_train = y_train.values.ravel()
        
        print(f"Training Data: {X_train.shape}")
        print(f"Target Shape: {y_train.shape}")
        print(f"Test Data: {X_test.shape}\n")
        
        return X_train, y_train, X_test
    
    def prepare_linear_features(self, X_train, X_test):
        """
        Prepare features for LINEAR models (Ridge Regression):
        - Exclude high cardinality features
        - One-hot encode categorical features
        - Scale numerical features
        """
        print("Preparing features for LINEAR models...")
        
        # Make copies
        X_train_linear = X_train.copy()
        X_test_linear = X_test.copy()
        
        # Exclude high cardinality features
        exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                       'Outlet_Establishment_Year', 'Item_MRP_Category']
        X_train_linear = X_train_linear.drop(columns=[col for col in exclude_cols if col in X_train_linear.columns])
        X_test_linear = X_test_linear.drop(columns=[col for col in exclude_cols if col in X_test_linear.columns])
        
        # Identify categorical and numerical columns
        cat_cols = X_train_linear.select_dtypes(include=['object']).columns.tolist()
        num_cols = X_train_linear.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        print(f"  Categorical features: {len(cat_cols)} - {cat_cols}")
        print(f"  Numerical features: {len(num_cols)}")
        
        # One-hot encode categorical features
        if cat_cols:
            X_train_linear = pd.get_dummies(X_train_linear, columns=cat_cols, drop_first=True)
            X_test_linear = pd.get_dummies(X_test_linear, columns=cat_cols, drop_first=True)
            
            # Align columns (in case test set has different categories)
            X_train_linear, X_test_linear = X_train_linear.align(X_test_linear, join='left', axis=1, fill_value=0)
        
        # Scale numerical features
        scaler = StandardScaler()
        X_train_linear[num_cols] = scaler.fit_transform(X_train_linear[num_cols])
        X_test_linear[num_cols] = scaler.transform(X_test_linear[num_cols])
        
        # Save scaler
        joblib.dump(scaler, Path(self.config['output']['models_dir']) / 'scaler_linear.pkl')
        
        print(f"  Final feature count: {X_train_linear.shape[1]} (after one-hot encoding)\n")
        
        return X_train_linear, X_test_linear, scaler
    
    def prepare_tree_features(self, X_train, X_test):
        """
        Prepare features for TREE models (DT, RF, XGB, LGBM, GB):
        - Exclude high cardinality features  
        - Label encode categorical features
        - No scaling (trees are scale-invariant)
        """
        print("Preparing features for TREE models...")
        
        # Make copies
        X_train_tree = X_train.copy()
        X_test_tree = X_test.copy()
        
        # Exclude high cardinality features
        exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                       'Outlet_Establishment_Year', 'Item_MRP_Category']
        X_train_tree = X_train_tree.drop(columns=[col for col in exclude_cols if col in X_train_tree.columns])
        X_test_tree = X_test_tree.drop(columns=[col for col in exclude_cols if col in X_test_tree.columns])
        
        # Identify categorical columns
        cat_cols = X_train_tree.select_dtypes(include=['object']).columns.tolist()
        num_cols = X_train_tree.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        print(f"  Categorical features: {len(cat_cols)} - {cat_cols}")
        print(f"  Numerical features: {len(num_cols)}")
        
        # Label encode categorical features
        label_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            X_train_tree[col] = le.fit_transform(X_train_tree[col].astype(str))
            X_test_tree[col] = le.transform(X_test_tree[col].astype(str))
            label_encoders[col] = le
        
        # Save label encoders
        joblib.dump(label_encoders, Path(self.config['output']['models_dir']) / 'label_encoders_tree.pkl')
        
        print(f"  Final feature count: {X_train_tree.shape[1]} (label encoded)\n")
        
        return X_train_tree, X_test_tree, label_encoders
    
    def train_ridge_regression(self, X_train, y_train):
        """Train Ridge Regression with hyperparameter tuning"""
        print("="*70)
        print("TRAINING: Ridge Regression")
        print("="*70)
        
        start_time = time.time()
        
        model_config = self.config['models']['ridge_regression']
        params = model_config['params']
        tuning = model_config['tuning']
        
        # Base model
        ridge = Ridge(random_state=self.config['data']['random_state'])
        
        # Hyperparameter tuning
        if tuning['method'] == 'grid':
            search = GridSearchCV(
                ridge,
                params,
                cv=tuning['cv'],
                scoring=self.config['evaluation']['primary_metric'],
                n_jobs=-1,
                verbose=1
            )
        else:
            search = RandomizedSearchCV(
                ridge,
                params,
                n_iter=tuning['n_iter'],
                cv=tuning['cv'],
                scoring=self.config['evaluation']['primary_metric'],
                n_jobs=-1,
                random_state=self.config['data']['random_state'],
                verbose=1
            )
        
        search.fit(X_train, y_train)
        
        # Best model
        best_model = search.best_estimator_
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=self.config['data']['cv_folds'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1
        )
        
        # Convert negative RMSE to positive
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        elapsed_time = time.time() - start_time
        
        # Store results
        result = {
            'model': 'Ridge Regression',
            'best_params': search.best_params_,
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'training_time': elapsed_time,
            'n_features': X_train.shape[1]
        }
        
        print(f"\nBest Parameters: {search.best_params_}")
        print(f"CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
        print(f"Training Time: {elapsed_time:.2f}s")
        print(f"Features Used: {X_train.shape[1]}\n")
        
        # Save model if it's the best so far
        if cv_rmse < self.best_score:
            self.best_score = cv_rmse
            self.best_model = {
                'name': 'Ridge Regression',
                'model': best_model,
                'scaler': None,  # Will be set externally
                'feature_type': 'linear'
            }
        
        self.results.append(result)
        
        # Save model
        joblib.dump(best_model, Path(self.config['output']['models_dir']) / 'ridge_regression.pkl')
        
        return best_model, result
    
    def train_decision_tree(self, X_train, y_train):
        """Train Decision Tree with hyperparameter tuning"""
        print("="*70)
        print("TRAINING: Decision Tree Regressor")
        print("="*70)
        
        start_time = time.time()
        
        model_config = self.config['models']['decision_tree']
        params = model_config['params']
        tuning = model_config['tuning']
        
        # Base model
        dt = DecisionTreeRegressor(random_state=self.config['data']['random_state'])
        
        # Hyperparameter tuning
        search = RandomizedSearchCV(
            dt,
            params,
            n_iter=tuning['n_iter'],
            cv=tuning['cv'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1,
            random_state=self.config['data']['random_state'],
            verbose=1
        )
        
        search.fit(X_train, y_train)
        
        # Best model
        best_model = search.best_estimator_
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=self.config['data']['cv_folds'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1
        )
        
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        elapsed_time = time.time() - start_time
        
        # Store results
        result = {
            'model': 'Decision Tree',
            'best_params': search.best_params_,
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'training_time': elapsed_time,
            'n_features': X_train.shape[1]
        }
        
        print(f"\nBest Parameters: {search.best_params_}")
        print(f"CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
        print(f"Training Time: {elapsed_time:.2f}s")
        print(f"Features Used: {X_train.shape[1]}\n")
        
        # Save model if it's the best so far
        if cv_rmse < self.best_score:
            self.best_score = cv_rmse
            self.best_model = {
                'name': 'Decision Tree',
                'model': best_model,
                'scaler': None,
                'feature_type': 'tree'
            }
        
        self.results.append(result)
        
        # Save model
        joblib.dump(best_model, Path(self.config['output']['models_dir']) / 'decision_tree.pkl')
        
        return best_model, result
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest with hyperparameter tuning"""
        print("="*70)
        print("TRAINING: Random Forest Regressor")
        print("="*70)
        
        start_time = time.time()
        
        model_config = self.config['models']['random_forest']
        params = model_config['params']
        tuning = model_config['tuning']
        
        # Base model
        rf = RandomForestRegressor(random_state=self.config['data']['random_state'], n_jobs=-1)
        
        # Hyperparameter tuning
        search = RandomizedSearchCV(
            rf,
            params,
            n_iter=tuning['n_iter'],
            cv=tuning['cv'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1,
            random_state=self.config['data']['random_state'],
            verbose=1
        )
        
        search.fit(X_train, y_train)
        
        # Best model
        best_model = search.best_estimator_
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=self.config['data']['cv_folds'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1
        )
        
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        elapsed_time = time.time() - start_time
        
        # Store results
        result = {
            'model': 'Random Forest',
            'best_params': search.best_params_,
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'training_time': elapsed_time,
            'n_features': X_train.shape[1]
        }
        
        print(f"\nBest Parameters: {search.best_params_}")
        print(f"CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
        print(f"Training Time: {elapsed_time:.2f}s")
        print(f"Features Used: {X_train.shape[1]}\n")
        
        # Save model if it's the best so far
        if cv_rmse < self.best_score:
            self.best_score = cv_rmse
            self.best_model = {
                'name': 'Random Forest',
                'model': best_model,
                'scaler': None,
                'feature_type': 'tree'
            }
        
        self.results.append(result)
        
        # Save model
        joblib.dump(best_model, Path(self.config['output']['models_dir']) / 'random_forest.pkl')
        
        return best_model, result
    
    def train_xgboost(self, X_train, y_train):
        """Train XGBoost with hyperparameter tuning"""
        print("="*70)
        print("TRAINING: XGBoost Regressor")
        print("="*70)
        
        start_time = time.time()
        
        model_config = self.config['models']['xgboost']
        params = model_config['params']
        tuning = model_config['tuning']
        
        # Base model
        xgb_model = xgb.XGBRegressor(
            random_state=self.config['data']['random_state'],
            n_jobs=-1,
            objective='reg:squarederror'
        )
        
        # Hyperparameter tuning
        search = RandomizedSearchCV(
            xgb_model,
            params,
            n_iter=tuning['n_iter'],
            cv=tuning['cv'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1,
            random_state=self.config['data']['random_state'],
            verbose=1
        )
        
        search.fit(X_train, y_train)
        
        # Best model
        best_model = search.best_estimator_
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=self.config['data']['cv_folds'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1
        )
        
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        elapsed_time = time.time() - start_time
        
        # Store results
        result = {
            'model': 'XGBoost',
            'best_params': search.best_params_,
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'training_time': elapsed_time,
            'n_features': X_train.shape[1]
        }
        
        print(f"\nBest Parameters: {search.best_params_}")
        print(f"CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
        print(f"Training Time: {elapsed_time:.2f}s")
        print(f"Features Used: {X_train.shape[1]}\n")
        
        # Save model if it's the best so far
        if cv_rmse < self.best_score:
            self.best_score = cv_rmse
            self.best_model = {
                'name': 'XGBoost',
                'model': best_model,
                'scaler': None,
                'feature_type': 'tree'
            }
        
        self.results.append(result)
        
        # Save model
        joblib.dump(best_model, Path(self.config['output']['models_dir']) / 'xgboost.pkl')
        
        return best_model, result
    
    def train_lightgbm(self, X_train, y_train):
        """Train LightGBM with hyperparameter tuning"""
        print("="*70)
        print("TRAINING: LightGBM Regressor")
        print("="*70)
        
        start_time = time.time()
        
        model_config = self.config['models']['lightgbm']
        params = model_config['params']
        tuning = model_config['tuning']
        
        # Base model
        lgbm_model = lgb.LGBMRegressor(
            random_state=self.config['data']['random_state'],
            n_jobs=-1,
            verbose=-1
        )
        
        # Hyperparameter tuning
        search = RandomizedSearchCV(
            lgbm_model,
            params,
            n_iter=tuning['n_iter'],
            cv=tuning['cv'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1,
            random_state=self.config['data']['random_state'],
            verbose=1
        )
        
        search.fit(X_train, y_train)
        
        # Best model
        best_model = search.best_estimator_
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=self.config['data']['cv_folds'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1
        )
        
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        elapsed_time = time.time() - start_time
        
        # Store results
        result = {
            'model': 'LightGBM',
            'best_params': search.best_params_,
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'training_time': elapsed_time,
            'n_features': X_train.shape[1]
        }
        
        print(f"\nBest Parameters: {search.best_params_}")
        print(f"CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
        print(f"Training Time: {elapsed_time:.2f}s")
        print(f"Features Used: {X_train.shape[1]}\n")
        
        # Save model if it's the best so far
        if cv_rmse < self.best_score:
            self.best_score = cv_rmse
            self.best_model = {
                'name': 'LightGBM',
                'model': best_model,
                'scaler': None,
                'feature_type': 'tree'
            }
        
        self.results.append(result)
        
        # Save model
        joblib.dump(best_model, Path(self.config['output']['models_dir']) / 'lightgbm.pkl')
        
        return best_model, result
    
    def train_gradient_boosting(self, X_train, y_train):
        """Train Gradient Boosting with hyperparameter tuning"""
        print("="*70)
        print("TRAINING: Gradient Boosting Regressor")
        print("="*70)
        
        start_time = time.time()
        
        model_config = self.config['models']['gradient_boosting']
        params = model_config['params']
        tuning = model_config['tuning']
        
        # Base model
        gb = GradientBoostingRegressor(random_state=self.config['data']['random_state'])
        
        # Hyperparameter tuning
        search = RandomizedSearchCV(
            gb,
            params,
            n_iter=tuning['n_iter'],
            cv=tuning['cv'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1,
            random_state=self.config['data']['random_state'],
            verbose=1
        )
        
        search.fit(X_train, y_train)
        
        # Best model
        best_model = search.best_estimator_
        
        # Cross-validation scores
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=self.config['data']['cv_folds'],
            scoring=self.config['evaluation']['primary_metric'],
            n_jobs=-1
        )
        
        cv_rmse = -cv_scores.mean()
        cv_std = cv_scores.std()
        
        elapsed_time = time.time() - start_time
        
        # Store results
        result = {
            'model': 'Gradient Boosting',
            'best_params': search.best_params_,
            'cv_rmse': cv_rmse,
            'cv_std': cv_std,
            'training_time': elapsed_time,
            'n_features': X_train.shape[1]
        }
        
        print(f"\nBest Parameters: {search.best_params_}")
        print(f"CV RMSE: {cv_rmse:.2f} (+/- {cv_std:.2f})")
        print(f"Training Time: {elapsed_time:.2f}s")
        print(f"Features Used: {X_train.shape[1]}\n")
        
        # Save model if it's the best so far
        if cv_rmse < self.best_score:
            self.best_score = cv_rmse
            self.best_model = {
                'name': 'Gradient Boosting',
                'model': best_model,
                'scaler': None,
                'feature_type': 'tree'
            }
        
        self.results.append(result)
        
        # Save model
        joblib.dump(best_model, Path(self.config['output']['models_dir']) / 'gradient_boosting.pkl')
        
        return best_model, result
    
    def save_results(self):
        """Save training results to CSV"""
        results_df = pd.DataFrame(self.results)
        results_df = results_df.sort_values('cv_rmse')
        
        results_path = Path(self.config['output']['results_dir']) / self.config['output']['results_csv']
        results_df.to_csv(results_path, index=False)
        
        print("\n" + "="*70)
        print("MODEL COMPARISON")
        print("="*70)
        print(results_df[['model', 'cv_rmse', 'cv_std', 'training_time']].to_string(index=False))
        print("\n")
        
        return results_df
    
    def save_best_model(self):
        """Save the best model with metadata"""
        if self.best_model:
            print(f"Best Model: {self.best_model['name']} (RMSE: {self.best_score:.2f})")
            
            best_model_path = Path(self.config['output']['models_dir']) / 'best_model.pkl'
            joblib.dump(self.best_model, best_model_path)
            
            # Save metadata
            metadata = {
                'model_name': self.best_model['name'],
                'cv_rmse': float(self.best_score),
                'feature_type': self.best_model['feature_type'],
                'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'target_metric': self.config['evaluation']['primary_metric']
            }
            
            metadata_path = Path(self.config['output']['results_dir']) / 'best_model_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            print(f"Best model saved to: {best_model_path}\n")


def main():
    """Main training pipeline"""
    print("\n" + "="*70)
    print("PHASE 3: MODEL TRAINING AND EVALUATION")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Load processed data
    X_train, y_train, X_test = trainer.load_processed_data()
    
    # Prepare features for linear models (Ridge)
    X_train_linear, X_test_linear, scaler = trainer.prepare_linear_features(X_train, X_test)
    
    # Prepare features for tree models
    X_train_tree, X_test_tree, label_encoders = trainer.prepare_tree_features(X_train, X_test)
    
    # Train models
    print("\n" + "="*70)
    print("STARTING MODEL TRAINING")
    print("="*70 + "\n")
    
    # 1. Ridge Regression (linear features)
    if trainer.config['models']['ridge_regression']['enabled']:
        trainer.train_ridge_regression(X_train_linear, y_train)
        trainer.best_model['scaler'] = scaler  # Attach scaler
    
    # 2. Decision Tree (tree features)
    if trainer.config['models']['decision_tree']['enabled']:
        trainer.train_decision_tree(X_train_tree, y_train)
    
    # 3. Random Forest (tree features)
    if trainer.config['models']['random_forest']['enabled']:
        trainer.train_random_forest(X_train_tree, y_train)
    
    # 4. XGBoost (tree features)
    if trainer.config['models']['xgboost']['enabled']:
        trainer.train_xgboost(X_train_tree, y_train)
    
    # 5. LightGBM (tree features)
    if trainer.config['models']['lightgbm']['enabled']:
        trainer.train_lightgbm(X_train_tree, y_train)
    
    # 6. Gradient Boosting (tree features)
    if trainer.config['models']['gradient_boosting']['enabled']:
        trainer.train_gradient_boosting(X_train_tree, y_train)
    
    # Save results
    results_df = trainer.save_results()
    
    # Save best model
    trainer.save_best_model()
    
    # Summary
    print("="*70)
    print("PHASE 3 COMPLETE")
    print("="*70)
    print(f"Total Models Trained: {len(trainer.results)}")
    print(f"Best Model: {trainer.best_model['name']}")
    print(f"Best CV RMSE: {trainer.best_score:.2f}")
    print(f"Target RMSE: {trainer.config['evaluation']['target_rmse']}")
    
    if trainer.best_score < trainer.config['evaluation']['target_rmse']:
        print("✓ TARGET ACHIEVED!")
    else:
        print(f"⚠ Target not met (diff: {trainer.best_score - trainer.config['evaluation']['target_rmse']:.2f})")
    
    print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
