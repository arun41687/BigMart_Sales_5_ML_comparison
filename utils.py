"""
Utility functions for Sales Prediction Model
Contains helper functions for data loading, preprocessing, and evaluation
"""

import json
import os
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_config(config_path='config.json'):
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def load_data(config):
    """Load train and test datasets"""
    print("Loading datasets...")
    train = pd.read_csv(config['data']['train_file'])
    test = pd.read_csv(config['data']['test_file'])
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    return train, test


def get_missing_value_summary(df):
    """Get summary of missing values in dataframe"""
    missing = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum().values,
        'Missing_Percent': (df.isnull().sum().values / len(df) * 100).round(2)
    })
    missing = missing[missing['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
    return missing


def standardize_fat_content(df, mapping):
    """Standardize Item_Fat_Content values"""
    df['Item_Fat_Content'] = df['Item_Fat_Content'].map(mapping)
    
    # Handle non-consumable items (NC prefix) - set to 'Non-Edible'
    mask = df['Item_Identifier'].str.startswith('NC')
    df.loc[mask, 'Item_Fat_Content'] = 'Non-Edible'
    
    return df


def impute_item_weight(df, strategy='mean', group_by='Item_Identifier'):
    """Impute missing Item_Weight values"""
    if strategy == 'mean_by_group':
        # Calculate mean weight for each item
        item_weight_mean = df.groupby(group_by)['Item_Weight'].transform('mean')
        df['Item_Weight'].fillna(item_weight_mean, inplace=True)
        
        # If still missing (new items), use overall mean
        df['Item_Weight'].fillna(df['Item_Weight'].mean(), inplace=True)
    
    return df


def impute_outlet_size(df, strategy='mode', group_by='Outlet_Type'):
    """Impute missing Outlet_Size values"""
    if strategy == 'mode_by_group':
        # Fill missing Outlet_Size based on Outlet_Type mode
        outlet_size_mode = df.groupby(group_by)['Outlet_Size'].apply(
            lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Medium'
        )
        df['Outlet_Size'] = df.apply(
            lambda row: outlet_size_mode[row[group_by]] if pd.isnull(row['Outlet_Size']) else row['Outlet_Size'],
            axis=1
        )
    
    return df


def fix_item_visibility(df, group_by='Item_Type'):
    """Replace zero visibility with mean by Item_Type"""
    # Replace 0 with NaN
    df['Item_Visibility'] = df['Item_Visibility'].replace(0, np.nan)
    
    # Impute with mean by Item_Type
    visibility_mean = df.groupby(group_by)['Item_Visibility'].transform('mean')
    df['Item_Visibility'].fillna(visibility_mean, inplace=True)
    
    # If still NaN, use overall mean
    df['Item_Visibility'].fillna(df['Item_Visibility'].mean(), inplace=True)
    
    return df


def create_outlet_age(df, current_year=2013):
    """Create Outlet_Age feature from Outlet_Establishment_Year"""
    df['Outlet_Age'] = current_year - df['Outlet_Establishment_Year']
    return df


def create_mrp_category(df, bins, labels):
    """Create Item_MRP_Category from Item_MRP"""
    df['Item_MRP_Category'] = pd.cut(df['Item_MRP'], bins=bins, labels=labels)
    return df


def create_item_type_combined(df):
    """Create combined Item_Type categories"""
    # Group similar item types
    food_categories = ['Dairy', 'Soft Drinks', 'Meat', 'Fruits and Vegetables', 
                       'Household', 'Baking Goods', 'Snack Foods', 'Frozen Foods',
                       'Breakfast', 'Health and Hygiene', 'Seafood', 'Breads']
    drink_categories = ['Hard Drinks', 'Soft Drinks']
    
    df['Item_Type_Combined'] = df['Item_Type'].apply(
        lambda x: 'Food' if x in food_categories and x not in drink_categories 
        else ('Drinks' if x in drink_categories else 'Non-Consumable')
    )
    return df


def create_visibility_mean_ratio(df):
    """Create visibility ratio compared to item type average"""
    # Calculate mean visibility by Item_Type
    visibility_mean = df.groupby('Item_Type')['Item_Visibility'].transform('mean')
    df['Item_Visibility_MeanRatio'] = df['Item_Visibility'] / visibility_mean
    return df


def create_price_per_visibility(df):
    """Create Price per Visibility feature"""
    df['Price_per_Visibility'] = df['Item_MRP'] / (df['Item_Visibility'] + 1e-6)  # Add small value to avoid division by zero
    return df


def create_outlet_target_encoding(train_df, test_df, target_col='Item_Outlet_Sales'):
    """
    Create outlet-level aggregated features (target encoding)
    Note: Only use training data to avoid data leakage
    """
    # Calculate outlet statistics from training data
    outlet_stats = train_df.groupby('Outlet_Identifier').agg({
        target_col: ['mean', 'median', 'std']
    }).reset_index()
    outlet_stats.columns = ['Outlet_Identifier', 'Outlet_Avg_Sales', 'Outlet_Median_Sales', 'Outlet_Std_Sales']
    
    # Merge with both train and test
    train_df = train_df.merge(outlet_stats, on='Outlet_Identifier', how='left')
    test_df = test_df.merge(outlet_stats, on='Outlet_Identifier', how='left')
    
    return train_df, test_df


def separate_features_target(df, target_col='Item_Outlet_Sales'):
    """Separate features and target variable"""
    if target_col in df.columns:
        X = df.drop([target_col], axis=1)
        y = df[target_col]
        return X, y
    else:
        return df, None


def get_categorical_numerical_columns(df):
    """Identify categorical and numerical columns"""
    # Exclude ID columns
    exclude_cols = ['Item_Identifier', 'Outlet_Identifier']
    
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_cols = [col for col in categorical_cols if col not in exclude_cols]
    
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    numerical_cols = [col for col in numerical_cols if col not in exclude_cols]
    
    return categorical_cols, numerical_cols


def create_output_directories(config):
    """Create output directories if they don't exist"""
    directories = [
        config['output']['models_dir'],
        config['output']['results_dir'],
        config['output']['plots_dir']
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print(f"Output directories created/verified: {', '.join(directories)}")


def save_processed_data(train, test, prefix='processed'):
    """Save processed data to CSV"""
    train.to_csv(f'{prefix}_train.csv', index=False)
    test.to_csv(f'{prefix}_test.csv', index=False)
    print(f"Processed data saved: {prefix}_train.csv, {prefix}_test.csv")


def print_preprocessing_summary(train_before, train_after, test_before, test_after):
    """Print summary of preprocessing changes"""
    print("\n" + "="*60)
    print("PREPROCESSING SUMMARY")
    print("="*60)
    
    print("\nShape Changes:")
    print(f"  Train: {train_before.shape} → {train_after.shape}")
    print(f"  Test:  {test_before.shape} → {test_after.shape}")
    
    print("\nMissing Values After Preprocessing:")
    train_missing = train_after.isnull().sum().sum()
    test_missing = test_after.isnull().sum().sum()
    print(f"  Train: {train_missing} missing values")
    print(f"  Test:  {test_missing} missing values")
    
    print("\nNew Features Created:")
    new_features = set(train_after.columns) - set(train_before.columns)
    if new_features:
        for feature in sorted(new_features):
            print(f"  - {feature}")
    else:
        print("  No new features created")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    # Test utility functions
    config = load_config()
    print("Config loaded successfully!")
    print(f"Models enabled: {[k for k, v in config['models'].items() if v['enabled']]}")
