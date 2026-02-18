"""
Phase 1: Data Preprocessing
============================
This script performs comprehensive data cleaning and feature engineering:
1. Load raw data
2. Handle missing values
3. Standardize categorical values
4. Create engineered features
5. Save processed data for modeling

Usage:
    python 1_data_preprocessing.py
"""

import pandas as pd
import numpy as np
from utils import (
    load_config,
    load_data,
    get_missing_value_summary,
    standardize_fat_content,
    impute_item_weight,
    impute_outlet_size,
    fix_item_visibility,
    create_outlet_age,
    create_mrp_category,
    create_item_type_combined,
    create_visibility_mean_ratio,
    create_price_per_visibility,
    create_outlet_target_encoding,
    create_output_directories,
    save_processed_data,
    print_preprocessing_summary
)


def main():
    """Main preprocessing pipeline"""
    
    print("="*70)
    print("PHASE 1: DATA PREPROCESSING")
    print("="*70)
    
    # Load configuration
    config = load_config()
    
    # Create output directories
    create_output_directories(config)
    
    # Load data
    train, test = load_data(config)
    
    # Save original shapes for summary
    train_original = train.copy()
    test_original = test.copy()
    
    # ========================================================================
    # STEP 1: MISSING VALUE ANALYSIS
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 1: MISSING VALUE ANALYSIS")
    print("-"*70)
    
    print("\nTrain Data Missing Values:")
    train_missing = get_missing_value_summary(train)
    if len(train_missing) > 0:
        print(train_missing.to_string(index=False))
    else:
        print("No missing values found!")
    
    print("\nTest Data Missing Values:")
    test_missing = get_missing_value_summary(test)
    if len(test_missing) > 0:
        print(test_missing.to_string(index=False))
    else:
        print("No missing values found!")
    
    # ========================================================================
    # STEP 2: STANDARDIZE CATEGORICAL VALUES
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 2: STANDARDIZE CATEGORICAL VALUES")
    print("-"*70)
    
    print("\nOriginal Item_Fat_Content values (Train):")
    print(train['Item_Fat_Content'].value_counts())
    
    # Standardize Item_Fat_Content
    fat_content_mapping = config['preprocessing']['fat_content_mapping']
    train = standardize_fat_content(train, fat_content_mapping)
    test = standardize_fat_content(test, fat_content_mapping)
    
    print("\nStandardized Item_Fat_Content values (Train):")
    print(train['Item_Fat_Content'].value_counts())
    
    # ========================================================================
    # STEP 3: HANDLE MISSING VALUES
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 3: HANDLE MISSING VALUES")
    print("-"*70)
    
    # Impute Item_Weight
    print("\nImputing Item_Weight (mean by Item_Identifier)...")
    train_missing_weight_before = train['Item_Weight'].isnull().sum()
    test_missing_weight_before = test['Item_Weight'].isnull().sum()
    
    # Combine train and test for consistent imputation
    combined = pd.concat([train, test], ignore_index=True)
    combined = impute_item_weight(combined, strategy='mean_by_group', group_by='Item_Identifier')
    
    # Split back
    train = combined[:len(train)].copy()
    test = combined[len(train):].reset_index(drop=True).copy()
    
    print(f"  Train: {train_missing_weight_before} → {train['Item_Weight'].isnull().sum()} missing")
    print(f"  Test:  {test_missing_weight_before} → {test['Item_Weight'].isnull().sum()} missing")
    
    # Impute Outlet_Size
    print("\nImputing Outlet_Size (mode by Outlet_Type)...")
    train_missing_size_before = train['Outlet_Size'].isnull().sum()
    test_missing_size_before = test['Outlet_Size'].isnull().sum()
    
    # Combine for consistent imputation
    combined = pd.concat([train, test], ignore_index=True)
    combined = impute_outlet_size(combined, strategy='mode_by_group', group_by='Outlet_Type')
    
    # Split back
    train = combined[:len(train)].copy()
    test = combined[len(train):].reset_index(drop=True).copy()
    
    print(f"  Train: {train_missing_size_before} → {train['Outlet_Size'].isnull().sum()} missing")
    print(f"  Test:  {test_missing_size_before} → {test['Outlet_Size'].isnull().sum()} missing")
    
    # ========================================================================
    # STEP 4: FIX ITEM VISIBILITY (ZEROS)
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 4: FIX ITEM VISIBILITY (REPLACE ZEROS)")
    print("-"*70)
    
    train_zero_visibility = (train['Item_Visibility'] == 0).sum()
    test_zero_visibility = (test['Item_Visibility'] == 0).sum()
    
    print(f"\nZero visibility items:")
    print(f"  Train: {train_zero_visibility} items ({train_zero_visibility/len(train)*100:.2f}%)")
    print(f"  Test:  {test_zero_visibility} items ({test_zero_visibility/len(test)*100:.2f}%)")
    
    # Combine for consistent mean calculation
    combined = pd.concat([train, test], ignore_index=True)
    combined = fix_item_visibility(combined, group_by='Item_Type')
    
    # Split back
    train = combined[:len(train)].copy()
    test = combined[len(train):].reset_index(drop=True).copy()
    
    print("\nAfter fixing:")
    print(f"  Train: {(train['Item_Visibility'] == 0).sum()} zero visibility items")
    print(f"  Test:  {(test['Item_Visibility'] == 0).sum()} zero visibility items")
    
    # ========================================================================
    # STEP 5: FEATURE ENGINEERING
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 5: FEATURE ENGINEERING")
    print("-"*70)
    
    features_created = []
    
    # 5.1: Outlet Age
    if 'Outlet_Age' in config['feature_engineering']['create_features']:
        print("\n✓ Creating Outlet_Age...")
        current_year = config['feature_engineering']['outlet_age_year']
        train = create_outlet_age(train, current_year)
        test = create_outlet_age(test, current_year)
        features_created.append('Outlet_Age')
    
    # 5.2: Item MRP Category
    if 'Item_MRP_Category' in config['feature_engineering']['create_features']:
        print("✓ Creating Item_MRP_Category...")
        bins = config['feature_engineering']['mrp_bins']
        labels = config['feature_engineering']['mrp_labels']
        train = create_mrp_category(train, bins, labels)
        test = create_mrp_category(test, bins, labels)
        features_created.append('Item_MRP_Category')
    
    # 5.3: Item Type Combined
    if 'Item_Type_Combined' in config['feature_engineering']['create_features']:
        print("✓ Creating Item_Type_Combined...")
        train = create_item_type_combined(train)
        test = create_item_type_combined(test)
        features_created.append('Item_Type_Combined')
    
    # 5.4: Item Visibility Mean Ratio
    if 'Item_Visibility_MeanRatio' in config['feature_engineering']['create_features']:
        print("✓ Creating Item_Visibility_MeanRatio...")
        # Combine for consistent calculation
        combined = pd.concat([train, test], ignore_index=True)
        combined = create_visibility_mean_ratio(combined)
        train = combined[:len(train_original)].copy()
        test = combined[len(train_original):].reset_index(drop=True).copy()
        features_created.append('Item_Visibility_MeanRatio')
    
    # 5.5: Price per Visibility
    if 'Price_per_Visibility' in config['feature_engineering']['create_features']:
        print("✓ Creating Price_per_Visibility...")
        train = create_price_per_visibility(train)
        test = create_price_per_visibility(test)
        features_created.append('Price_per_Visibility')
    
    # 5.6: Outlet Target Encoding (mean sales by outlet)
    if 'Outlet_Avg_Sales' in config['feature_engineering']['create_features']:
        print("✓ Creating Outlet_Avg_Sales (target encoding)...")
        train, test = create_outlet_target_encoding(train, test, target_col='Item_Outlet_Sales')
        features_created.append('Outlet_Avg_Sales')
    
    print(f"\nTotal new features created: {len(features_created)}")
    
    # ========================================================================
    # STEP 6: FINAL DATA QUALITY CHECKS
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 6: FINAL DATA QUALITY CHECKS")
    print("-"*70)
    
    print("\nFinal Missing Values:")
    print(f"  Train: {train.isnull().sum().sum()} total missing values")
    print(f"  Test:  {test.isnull().sum().sum()} total missing values")
    
    print("\nData Types:")
    print("\nTrain dtypes:")
    print(train.dtypes.value_counts())
    
    print("\nNumerical columns statistics (Train):")
    print(train.describe().T)
    
    # ========================================================================
    # STEP 7: SAVE PROCESSED DATA
    # ========================================================================
    print("\n" + "-"*70)
    print("STEP 7: SAVE PROCESSED DATA")
    print("-"*70)
    
    # Save processed data
    save_processed_data(train, test, prefix='processed')
    
    # Also save a version without target for easier model training
    X_train = train.drop(['Item_Outlet_Sales'], axis=1)
    y_train = train['Item_Outlet_Sales']
    
    X_train.to_csv('processed_X_train.csv', index=False)
    y_train.to_csv('processed_y_train.csv', index=False, header=True)
    test.to_csv('processed_X_test.csv', index=False)
    
    print("Additional files saved:")
    print("  - processed_X_train.csv (features only)")
    print("  - processed_y_train.csv (target only)")
    print("  - processed_X_test.csv (test features)")
    
    # ========================================================================
    # STEP 8: SUMMARY
    # ========================================================================
    print_preprocessing_summary(train_original, train, test_original, test)
    
    print("✅ Phase 1: Data Preprocessing COMPLETED!")
    print("="*70)


if __name__ == "__main__":
    main()
