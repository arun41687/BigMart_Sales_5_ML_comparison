"""
Generate Training Data with XGBoost Predictions
===============================================
Creates a CSV with original training data plus predicted values
from the best XGBoost model for analysis and validation.

Output: train_with_predictions.csv
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from utils import load_config

def generate_training_predictions():
    """Generate predictions on training data using XGBoost model"""
    
    print("="*70)
    print("GENERATING TRAINING DATA WITH PREDICTIONS")
    print("="*70)
    
    # Load configuration
    config = load_config()
    
    # 1. Load original training data (to preserve all columns)
    print("\n1. Loading original training data...")
    train_original = pd.read_csv('train_v9rqX0R.csv')
    print(f"   Shape: {train_original.shape}")
    print(f"   Columns: {list(train_original.columns)}")
    
    # 2. Load processed features (for prediction)
    print("\n2. Loading processed training features...")
    X_train = pd.read_csv('processed_X_train.csv')
    y_train = pd.read_csv('processed_y_train.csv').values.ravel()
    print(f"   Features shape: {X_train.shape}")
    print(f"   Target shape: {y_train.shape}")
    
    # 3. Load XGBoost model and preprocessing artifacts
    print("\n3. Loading XGBoost model...")
    xgboost_model = joblib.load('models/xgboost.pkl')
    label_encoders = joblib.load('models/label_encoders_tree.pkl')
    print("   ✓ Model loaded")
    print("   ✓ Label encoders loaded")
    
    # 4. Prepare features (same as training)
    print("\n4. Preparing features for prediction...")
    X_train_processed = X_train.copy()
    
    # Drop redundant columns
    drop_cols = ['Outlet_Median_Sales']
    X_train_processed = X_train_processed.drop(columns=[col for col in drop_cols if col in X_train_processed.columns])
    
    # Exclude high cardinality features
    exclude_cols = ['Item_Identifier', 'Outlet_Identifier', 'Item_Type', 
                   'Outlet_Establishment_Year', 'Item_MRP_Category']
    X_train_processed = X_train_processed.drop(columns=[col for col in exclude_cols if col in X_train_processed.columns])
    
    # Label encode categorical features
    cat_cols = X_train_processed.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        if col in label_encoders:
            X_train_processed[col] = label_encoders[col].transform(X_train_processed[col].astype(str))
    
    print(f"   Final features: {X_train_processed.shape[1]}")
    print(f"   Feature names: {list(X_train_processed.columns)}")
    
    # 5. Generate predictions
    print("\n5. Generating predictions with XGBoost...")
    predictions = xgboost_model.predict(X_train_processed)
    predictions = np.maximum(predictions, 0)  # Ensure no negative predictions
    
    print(f"   Predictions generated: {len(predictions)}")
    print(f"   Prediction statistics:")
    print(f"     Mean: {predictions.mean():.2f}")
    print(f"     Median: {np.median(predictions):.2f}")
    print(f"     Std: {predictions.std():.2f}")
    print(f"     Min: {predictions.min():.2f}")
    print(f"     Max: {predictions.max():.2f}")
    
    # 6. Add predictions to original training data
    print("\n6. Creating final dataset...")
    train_with_predictions = train_original.copy()
    train_with_predictions['Item_Outlet_Sales_pred'] = predictions
    
    # Calculate residuals
    train_with_predictions['Residual'] = train_with_predictions['Item_Outlet_Sales'] - train_with_predictions['Item_Outlet_Sales_pred']
    train_with_predictions['Absolute_Error'] = np.abs(train_with_predictions['Residual'])
    train_with_predictions['Percentage_Error'] = (train_with_predictions['Absolute_Error'] / train_with_predictions['Item_Outlet_Sales']) * 100
    
    print(f"   Final shape: {train_with_predictions.shape}")
    print(f"   Columns: {list(train_with_predictions.columns)}")
    
    # 7. Calculate and display metrics
    print("\n7. Model Performance on Training Data:")
    rmse = np.sqrt(np.mean(train_with_predictions['Residual']**2))
    mae = train_with_predictions['Absolute_Error'].mean()
    mape = train_with_predictions['Percentage_Error'].mean()
    r2 = 1 - (np.sum(train_with_predictions['Residual']**2) / np.sum((train_with_predictions['Item_Outlet_Sales'] - train_with_predictions['Item_Outlet_Sales'].mean())**2))
    
    print(f"   RMSE: {rmse:.2f}")
    print(f"   MAE: {mae:.2f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   R²: {r2:.4f}")
    
    # 8. Save to CSV
    output_file = 'train_with_predictions.csv'
    train_with_predictions.to_csv(output_file, index=False)
    print(f"\n✓ CSV saved: {output_file}")
    print(f"  Rows: {len(train_with_predictions):,}")
    print(f"  Columns: {len(train_with_predictions.columns)}")
    
    # 9. Display sample rows
    print("\n9. Sample Rows (first 5):")
    print(train_with_predictions[['Item_Identifier', 'Outlet_Identifier', 
                                   'Item_Outlet_Sales', 'Item_Outlet_Sales_pred', 
                                   'Residual', 'Absolute_Error']].head().to_string(index=False))
    
    # 10. Identify best and worst predictions
    print("\n10. Best Predictions (lowest absolute error):")
    best_5 = train_with_predictions.nsmallest(5, 'Absolute_Error')[['Item_Identifier', 'Outlet_Identifier', 
                                                                     'Item_Outlet_Sales', 'Item_Outlet_Sales_pred', 
                                                                     'Absolute_Error']]
    print(best_5.to_string(index=False))
    
    print("\n11. Worst Predictions (highest absolute error):")
    worst_5 = train_with_predictions.nlargest(5, 'Absolute_Error')[['Item_Identifier', 'Outlet_Identifier', 
                                                                      'Item_Outlet_Sales', 'Item_Outlet_Sales_pred', 
                                                                      'Absolute_Error']]
    print(worst_5.to_string(index=False))
    
    print("\n" + "="*70)
    print("COMPLETE")
    print("="*70)
    print(f"Output file: {output_file}")
    print(f"Ready for analysis and validation!")
    print("="*70 + "\n")
    
    return train_with_predictions


if __name__ == "__main__":
    train_with_predictions = generate_training_predictions()
