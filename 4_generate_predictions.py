"""
Phase 4: Generate Final Predictions and Submission
==================================================
Uses the best trained model (XGBoost) to generate predictions on test set
and creates submission file.

Author: ML Pipeline
Date: 2026-02-18
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Local imports
from utils import load_config


class PredictionGenerator:
    """Handles prediction generation and submission file creation"""
    
    def __init__(self, config_path='config.json'):
        """Initialize generator with configuration"""
        self.config = load_config(config_path)
        self.best_model_info = None
        self.predictions = None
        
    def load_best_model(self):
        """Load the best trained model and metadata"""
        print("="*70)
        print("LOADING BEST MODEL")
        print("="*70)
        
        # Load best model metadata
        metadata_path = Path(self.config['output']['results_dir']) / 'best_model_metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"Best Model: {metadata['model_name']}")
            print(f"CV RMSE: {metadata['cv_rmse']:.2f}")
            print(f"Training Date: {metadata['training_date']}\n")
        else:
            # Use results CSV to determine best model
            results_df = pd.read_csv(Path(self.config['output']['results_dir']) / self.config['output']['results_csv'])
            best_model_name = results_df.loc[results_df['cv_rmse'].idxmin(), 'model']
            print(f"Best Model: {best_model_name}")
            print(f"CV RMSE: {results_df['cv_rmse'].min():.2f}\n")
            metadata = {'model_name': best_model_name}
        
        # Determine model file and feature type
        model_mapping = {
            'XGBoost': ('xgboost.pkl', 'tree'),
            'Random Forest': ('random_forest.pkl', 'tree'),
            'LightGBM': ('lightgbm.pkl', 'tree'),
            'Decision Tree': ('decision_tree.pkl', 'tree'),
            'Ridge Regression': ('ridge_regression.pkl', 'linear'),
            'Gradient Boosting': ('gradient_boosting.pkl', 'tree')
        }
        
        model_file, feature_type = model_mapping.get(metadata['model_name'], ('xgboost.pkl', 'tree'))
        model_path = Path(self.config['output']['models_dir']) / model_file
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load model
        model = joblib.load(model_path)
        print(f"✓ Loaded model from: {model_path}")
        
        # Load preprocessing artifacts
        if feature_type == 'tree':
            encoders_path = Path(self.config['output']['models_dir']) / 'label_encoders_tree.pkl'
            preprocessor = joblib.load(encoders_path)
            print(f"✓ Loaded label encoders: {encoders_path}")
        else:
            scaler_path = Path(self.config['output']['models_dir']) / 'scaler_linear.pkl'
            preprocessor = joblib.load(scaler_path)
            print(f"✓ Loaded scaler: {scaler_path}")
        
        self.best_model_info = {
            'name': metadata['model_name'],
            'model': model,
            'preprocessor': preprocessor,
            'feature_type': feature_type
        }
        
        print("="*70 + "\n")
        return self.best_model_info
    
    def prepare_test_features(self, X_test):
        """Prepare test features based on model type"""
        print("="*70)
        print("PREPARING TEST FEATURES")
        print("="*70)
        
        feature_type = self.best_model_info['feature_type']
        preprocessor = self.best_model_info['preprocessor']
        
        # Make copy
        X_test_processed = X_test.copy()
        
        # Exclude high cardinality features and target/redundant columns
        exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                       'Outlet_Establishment_Year', 'Item_MRP_Category',
                       'Item_Outlet_Sales', 'Outlet_Median_Sales']  # Drop target and redundant feature
        X_test_processed = X_test_processed.drop(columns=[col for col in exclude_cols if col in X_test_processed.columns])
        
        if feature_type == 'tree':
            print("Feature Type: TREE (Label Encoded)")
            
            # Identify categorical columns
            cat_cols = X_test_processed.select_dtypes(include=['object']).columns.tolist()
            
            # Label encode
            for col in cat_cols:
                if col in preprocessor:
                    X_test_processed[col] = preprocessor[col].transform(X_test_processed[col].astype(str))
            
            print(f"Features: {X_test_processed.shape[1]} (label encoded)")
        
        else:  # linear
            print("Feature Type: LINEAR (One-Hot Encoded + Scaled)")
            
            # Identify categorical and numerical columns
            cat_cols = X_test_processed.select_dtypes(include=['object']).columns.tolist()
            num_cols = X_test_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            # One-hot encode
            if cat_cols:
                X_test_processed = pd.get_dummies(X_test_processed, columns=cat_cols, drop_first=True)
            
            # Scale numerical features
            X_test_processed[num_cols] = preprocessor.transform(X_test_processed[num_cols])
            
            print(f"Features: {X_test_processed.shape[1]} (one-hot encoded + scaled)")
        
        print("="*70 + "\n")
        return X_test_processed
    
    def generate_predictions(self, X_test_processed):
        """Generate predictions using best model"""
        print("="*70)
        print("GENERATING PREDICTIONS")
        print("="*70)
        
        model = self.best_model_info['model']
        model_name = self.best_model_info['name']
        
        print(f"Model: {model_name}")
        print(f"Test Samples: {X_test_processed.shape[0]}")
        print(f"Features: {X_test_processed.shape[1]}")
        
        # Generate predictions
        predictions = model.predict(X_test_processed)
        
        # Ensure no negative predictions
        predictions = np.maximum(predictions, 0)
        
        print(f"\nPrediction Statistics:")
        print(f"  Mean: {predictions.mean():.2f}")
        print(f"  Median: {np.median(predictions):.2f}")
        print(f"  Std: {predictions.std():.2f}")
        print(f"  Min: {predictions.min():.2f}")
        print(f"  Max: {predictions.max():.2f}")
        
        self.predictions = predictions
        print("="*70 + "\n")
        return predictions
    
    def create_submission_file(self, test_df, predictions):
        """Create submission file in required format"""
        print("="*70)
        print("CREATING SUBMISSION FILE")
        print("="*70)
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'Item_Identifier': test_df['Item_Identifier'],
            'Outlet_Identifier': test_df['Outlet_Identifier'],
            'Item_Outlet_Sales': predictions
        })
        
        # Save submission file
        submission_path = Path(self.config['data']['output_submission'])
        submission.to_csv(submission_path, index=False)
        
        print(f"✓ Submission file created: {submission_path}")
        print(f"  Shape: {submission.shape}")
        print(f"  Columns: {list(submission.columns)}")
        print(f"\nFirst 5 predictions:")
        print(submission.head().to_string(index=False))
        print("="*70 + "\n")
        
        return submission
    
    def analyze_feature_importance(self, X_train_processed, feature_names):
        """Analyze and visualize feature importance for tree models"""
        print("="*70)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*70)
        
        model = self.best_model_info['model']
        model_name = self.best_model_info['name']
        
        # Check if model has feature_importances_
        if not hasattr(model, 'feature_importances_'):
            print(f"Model {model_name} does not have feature_importances_ attribute")
            print("Skipping feature importance analysis\n")
            return None
        
        # Get feature importances
        importances = model.feature_importances_
        
        # Create dataframe
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print(f"Model: {model_name}")
        print(f"\nTop 10 Most Important Features:")
        print(feature_importance_df.head(10).to_string(index=False))
        
        # Save to CSV
        importance_path = Path(self.config['output']['results_dir']) / 'feature_importance.csv'
        feature_importance_df.to_csv(importance_path, index=False)
        print(f"\n✓ Feature importance saved: {importance_path}")
        
        # Visualize top features
        self._visualize_feature_importance(feature_importance_df)
        
        print("="*70 + "\n")
        return feature_importance_df
    
    def _visualize_feature_importance(self, feature_importance_df, top_n=15):
        """Create feature importance visualization"""
        plt.figure(figsize=(10, 8))
        
        top_features = feature_importance_df.head(top_n)
        
        # Horizontal bar chart
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
        plt.barh(range(len(top_features)), top_features['importance'], color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Feature', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_n} Feature Importances - {self.best_model_info["name"]}', 
                 fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plot_path = Path(self.config['output']['plots_dir']) / '09_feature_importance.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Feature importance plot saved: {plot_path}")
    
    def analyze_predictions(self, predictions, train_target=None):
        """Analyze prediction distribution and compare with training data"""
        print("="*70)
        print("PREDICTION ANALYSIS")
        print("="*70)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Prediction distribution
        axes[0, 0].hist(predictions, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(predictions.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {predictions.mean():.2f}')
        axes[0, 0].axvline(np.median(predictions), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(predictions):.2f}')
        axes[0, 0].set_xlabel('Predicted Sales', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Distribution of Predictions', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Plot 2: Box plot
        axes[0, 1].boxplot(predictions, vert=True, patch_artist=True,
                          boxprops=dict(facecolor='lightblue', alpha=0.7),
                          medianprops=dict(color='red', linewidth=2))
        axes[0, 1].set_ylabel('Predicted Sales', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Prediction Box Plot', fontsize=12, fontweight='bold')
        axes[0, 1].grid(alpha=0.3)
        
        # Plot 3: Comparison with training data (if available)
        if train_target is not None:
            axes[1, 0].hist(train_target, bins=50, alpha=0.5, label='Training Sales', color='orange', edgecolor='black')
            axes[1, 0].hist(predictions, bins=50, alpha=0.5, label='Test Predictions', color='blue', edgecolor='black')
            axes[1, 0].set_xlabel('Sales Value', fontsize=11, fontweight='bold')
            axes[1, 0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
            axes[1, 0].set_title('Training vs Test Distribution', fontsize=12, fontweight='bold')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)
            
            # Plot 4: Q-Q plot comparison
            from scipy import stats
            stats.probplot(predictions, dist="norm", plot=axes[1, 1])
            axes[1, 1].set_title('Q-Q Plot of Predictions', fontsize=12, fontweight='bold')
            axes[1, 1].grid(alpha=0.3)
        else:
            # Plot 4: Cumulative distribution
            sorted_preds = np.sort(predictions)
            cumulative = np.arange(1, len(sorted_preds) + 1) / len(sorted_preds)
            axes[1, 0].plot(sorted_preds, cumulative, linewidth=2, color='blue')
            axes[1, 0].set_xlabel('Predicted Sales', fontsize=11, fontweight='bold')
            axes[1, 0].set_ylabel('Cumulative Probability', fontsize=11, fontweight='bold')
            axes[1, 0].set_title('Cumulative Distribution of Predictions', fontsize=12, fontweight='bold')
            axes[1, 0].grid(alpha=0.3)
            
            # Plot 4: Log-scale histogram
            axes[1, 1].hist(predictions, bins=50, color='purple', edgecolor='black', alpha=0.7)
            axes[1, 1].set_xlabel('Predicted Sales', fontsize=11, fontweight='bold')
            axes[1, 1].set_ylabel('Frequency (log scale)', fontsize=11, fontweight='bold')
            axes[1, 1].set_title('Prediction Distribution (Log Scale)', fontsize=12, fontweight='bold')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = Path(self.config['output']['plots_dir']) / '10_prediction_analysis.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Prediction analysis plot saved: {plot_path}")
        print("="*70 + "\n")


def main():
    """Main prediction pipeline"""
    print("\n" + "="*70)
    print("PHASE 4: GENERATE PREDICTIONS AND SUBMISSION")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Initialize generator
    generator = PredictionGenerator()
    
    # Load best model
    best_model_info = generator.load_best_model()
    
    # Load test data
    print("="*70)
    print("LOADING TEST DATA")
    print("="*70)
    X_test = pd.read_csv('processed_X_test.csv')
    test_df = pd.read_csv('processed_test.csv')
    print(f"Test Data Shape: {X_test.shape}")
    print(f"Test Samples: {X_test.shape[0]}")
    print(f"Features: {X_test.shape[1]}")
    print("="*70 + "\n")
    
    # Load training target for comparison
    y_train = pd.read_csv('processed_y_train.csv').values.ravel()
    
    # Prepare test features
    X_test_processed = generator.prepare_test_features(X_test)
    
    # Generate predictions
    predictions = generator.generate_predictions(X_test_processed)
    
    # Create submission file
    submission = generator.create_submission_file(test_df, predictions)
    
    # Feature importance analysis (for tree models)
    if best_model_info['feature_type'] == 'tree':
        feature_names = X_test_processed.columns.tolist()
        
        # Load training data for feature importance
        X_train = pd.read_csv('processed_X_train.csv')
        drop_cols = ['Outlet_Median_Sales']
        X_train = X_train.drop(columns=[col for col in drop_cols if col in X_train.columns])
        exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                       'Outlet_Establishment_Year', 'Item_MRP_Category']
        X_train = X_train.drop(columns=[col for col in exclude_cols if col in X_train.columns])
        
        # Label encode
        cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
        for col in cat_cols:
            if col in best_model_info['preprocessor']:
                X_train[col] = best_model_info['preprocessor'][col].transform(X_train[col].astype(str))
        
        generator.analyze_feature_importance(X_train, feature_names)
    
    # Analyze predictions
    generator.analyze_predictions(predictions, y_train)
    
    # Final summary
    print("="*70)
    print("PHASE 4 COMPLETE")
    print("="*70)
    print(f"Best Model: {best_model_info['name']}")
    print(f"Test Samples: {len(predictions)}")
    print(f"Submission File: {generator.config['data']['output_submission']}")
    print(f"\nPrediction Summary:")
    print(f"  Mean Sales: {predictions.mean():.2f}")
    print(f"  Median Sales: {np.median(predictions):.2f}")
    print(f"  Min Sales: {predictions.min():.2f}")
    print(f"  Max Sales: {predictions.max():.2f}")
    print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    print("✓ Ready for submission!")


if __name__ == "__main__":
    main()
