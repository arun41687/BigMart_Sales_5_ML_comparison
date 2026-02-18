"""
Phase 2: Exploratory Data Analysis (EDA)
=========================================
This script performs comprehensive exploratory analysis on the processed data:
1. Target variable analysis
2. Numerical features distribution
3. Categorical features analysis
4. Correlation analysis
5. Feature relationships with target
6. Outlier detection
7. Key insights summary

Usage:
    python 2_exploratory_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from utils import load_config

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def create_plots_directory(config):
    """Create plots directory structure"""
    plots_dir = Path(config['output']['plots_dir'])
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def analyze_target_variable(train, plots_dir):
    """Analyze target variable distribution"""
    print("\n" + "="*70)
    print("TARGET VARIABLE ANALYSIS: Item_Outlet_Sales")
    print("="*70)
    
    target = train['Item_Outlet_Sales']
    
    # Statistics
    print("\nDescriptive Statistics:")
    print(f"  Mean:     {target.mean():.2f}")
    print(f"  Median:   {target.median():.2f}")
    print(f"  Std Dev:  {target.std():.2f}")
    print(f"  Min:      {target.min():.2f}")
    print(f"  Max:      {target.max():.2f}")
    print(f"  Skewness: {target.skew():.2f}")
    print(f"  Kurtosis: {target.kurtosis():.2f}")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Histogram
    axes[0].hist(target, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(target.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {target.mean():.0f}')
    axes[0].axvline(target.median(), color='green', linestyle='--', linewidth=2, label=f'Median: {target.median():.0f}')
    axes[0].set_xlabel('Item_Outlet_Sales')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Item_Outlet_Sales')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot(target, vert=True)
    axes[1].set_ylabel('Item_Outlet_Sales')
    axes[1].set_title('Box Plot - Outlier Detection')
    axes[1].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(target, dist="norm", plot=axes[2])
    axes[2].set_title('Q-Q Plot - Normality Check')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / '01_target_variable_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {plots_dir / '01_target_variable_analysis.png'}")
    
    # Check for skewness
    if abs(target.skew()) > 1:
        print(f"\n⚠️  High skewness detected ({target.skew():.2f})")
        print("   Consider log transformation for linear models")


def analyze_numerical_features(train, plots_dir):
    """Analyze numerical features distribution"""
    print("\n" + "="*70)
    print("NUMERICAL FEATURES ANALYSIS")
    print("="*70)
    
    numerical_cols = train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    numerical_cols = [col for col in numerical_cols if col != 'Item_Outlet_Sales']
    
    print(f"\nTotal numerical features: {len(numerical_cols)}")
    print(f"Features: {', '.join(numerical_cols)}")
    
    # Distribution plots
    n_cols = 4
    n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
    
    for idx, col in enumerate(numerical_cols):
        if idx < len(axes):
            train[col].hist(bins=30, ax=axes[idx], edgecolor='black', alpha=0.7, color='steelblue')
            axes[idx].set_title(f'{col}\nMean: {train[col].mean():.2f}, Std: {train[col].std():.2f}')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(len(numerical_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(plots_dir / '02_numerical_features_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {plots_dir / '02_numerical_features_distribution.png'}")


def analyze_categorical_features(train, plots_dir):
    """Analyze categorical features"""
    print("\n" + "="*70)
    print("CATEGORICAL FEATURES ANALYSIS")
    print("="*70)
    
    categorical_cols = train.select_dtypes(include=['object', 'category']).columns.tolist()
    categorical_cols = [col for col in categorical_cols if col not in ['Item_Identifier', 'Outlet_Identifier']]
    
    print(f"\nTotal categorical features: {len(categorical_cols)}")
    
    for col in categorical_cols:
        print(f"\n{col}:")
        value_counts = train[col].value_counts()
        print(value_counts.to_string())
    
    # Visualization
    n_cols = 3
    n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 5))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
    
    for idx, col in enumerate(categorical_cols):
        if idx < len(axes):
            value_counts = train[col].value_counts()
            value_counts.plot(kind='bar', ax=axes[idx], color='steelblue', alpha=0.7)
            axes[idx].set_title(f'{col} Distribution\n({len(value_counts)} categories)')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Count')
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for container in axes[idx].containers:
                axes[idx].bar_label(container, fmt='%d', padding=3, fontsize=8)
    
    # Hide unused subplots
    for idx in range(len(categorical_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(plots_dir / '03_categorical_features_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {plots_dir / '03_categorical_features_distribution.png'}")


def analyze_correlations(train, plots_dir):
    """Analyze correlations between numerical features"""
    print("\n" + "="*70)
    print("CORRELATION ANALYSIS")
    print("="*70)
    
    numerical_cols = train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    corr_matrix = train[numerical_cols].corr()
    
    # Find high correlations with target
    target_corr = corr_matrix['Item_Outlet_Sales'].sort_values(ascending=False)
    print("\nCorrelation with Item_Outlet_Sales:")
    print(target_corr.to_string())
    
    # Heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Correlation Heatmap - Numerical Features', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(plots_dir / '04_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {plots_dir / '04_correlation_heatmap.png'}")
    
    # Identify highly correlated features (potential multicollinearity)
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.7:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    if high_corr_pairs:
        print("\n⚠️  High correlations detected (|r| > 0.7):")
        for feat1, feat2, corr_val in high_corr_pairs:
            print(f"   {feat1} <-> {feat2}: {corr_val:.3f}")


def analyze_sales_by_categories(train, plots_dir):
    """Analyze sales by categorical features"""
    print("\n" + "="*70)
    print("SALES ANALYSIS BY CATEGORIES")
    print("="*70)
    
    categorical_cols = ['Outlet_Type', 'Outlet_Size', 'Outlet_Location_Type', 
                        'Item_Fat_Content', 'Item_Type_Combined', 'Item_MRP_Category']
    
    # Filter to existing columns
    categorical_cols = [col for col in categorical_cols if col in train.columns]
    
    n_cols = 2
    n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 5))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
    
    for idx, col in enumerate(categorical_cols):
        if idx < len(axes):
            # Box plot
            train.boxplot(column='Item_Outlet_Sales', by=col, ax=axes[idx])
            axes[idx].set_title(f'Sales by {col}')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Item_Outlet_Sales')
            axes[idx].tick_params(axis='x', rotation=45)
            plt.sca(axes[idx])
            plt.xticks(rotation=45, ha='right')
            
            # Add mean values
            means = train.groupby(col)['Item_Outlet_Sales'].mean().values
            positions = range(1, len(means) + 1)
            axes[idx].plot(positions, means, 'r*', markersize=15, label='Mean')
            axes[idx].legend()
    
    # Hide unused subplots
    for idx in range(len(categorical_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('')  # Remove automatic title
    plt.tight_layout()
    plt.savefig(plots_dir / '05_sales_by_categories.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {plots_dir / '05_sales_by_categories.png'}")
    
    # Print statistics
    print("\nMean Sales by Category:")
    for col in categorical_cols:
        print(f"\n{col}:")
        stats = train.groupby(col)['Item_Outlet_Sales'].agg(['mean', 'median', 'count']).round(2)
        print(stats.to_string())


def analyze_top_features(train, plots_dir):
    """Analyze relationship between top numerical features and sales"""
    print("\n" + "="*70)
    print("TOP FEATURES vs SALES")
    print("="*70)
    
    # Select top numerical features by correlation
    numerical_cols = train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    numerical_cols = [col for col in numerical_cols if col != 'Item_Outlet_Sales']
    
    correlations = train[numerical_cols + ['Item_Outlet_Sales']].corr()['Item_Outlet_Sales'].abs().sort_values(ascending=False)
    top_features = correlations[1:6].index.tolist()  # Top 5 features
    
    print(f"\nTop 5 features by correlation with sales:")
    for feat in top_features:
        corr_val = train[[feat, 'Item_Outlet_Sales']].corr().iloc[0, 1]
        print(f"  {feat}: {corr_val:.3f}")
    
    # Scatter plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, feat in enumerate(top_features):
        if idx < len(axes):
            axes[idx].scatter(train[feat], train['Item_Outlet_Sales'], alpha=0.3, s=10, color='steelblue')
            axes[idx].set_xlabel(feat)
            axes[idx].set_ylabel('Item_Outlet_Sales')
            axes[idx].set_title(f'{feat} vs Sales\nCorrelation: {train[[feat, "Item_Outlet_Sales"]].corr().iloc[0, 1]:.3f}')
            axes[idx].grid(True, alpha=0.3)
            
            # Add trend line
            z = np.polyfit(train[feat].fillna(train[feat].mean()), train['Item_Outlet_Sales'], 1)
            p = np.poly1d(z)
            axes[idx].plot(train[feat], p(train[feat]), "r--", linewidth=2, alpha=0.8, label='Trend')
            axes[idx].legend()
    
    # Hide unused subplot
    if len(top_features) < len(axes):
        axes[-1].axis('off')
    
    plt.tight_layout()
    plt.savefig(plots_dir / '06_top_features_vs_sales.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {plots_dir / '06_top_features_vs_sales.png'}")


def detect_outliers(train, plots_dir):
    """Detect outliers using IQR method"""
    print("\n" + "="*70)
    print("OUTLIER DETECTION")
    print("="*70)
    
    numerical_cols = train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    outlier_summary = []
    
    for col in numerical_cols:
        Q1 = train[col].quantile(0.25)
        Q3 = train[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = train[(train[col] < lower_bound) | (train[col] > upper_bound)]
        outlier_count = len(outliers)
        outlier_pct = (outlier_count / len(train)) * 100
        
        outlier_summary.append({
            'Feature': col,
            'Outlier_Count': outlier_count,
            'Outlier_Percent': outlier_pct,
            'Lower_Bound': lower_bound,
            'Upper_Bound': upper_bound
        })
    
    outlier_df = pd.DataFrame(outlier_summary).sort_values('Outlier_Count', ascending=False)
    
    print("\nOutlier Summary (IQR Method):")
    print(outlier_df[outlier_df['Outlier_Count'] > 0].to_string(index=False))
    
    # Visualization of outlier percentages
    outlier_df_filtered = outlier_df[outlier_df['Outlier_Percent'] > 0]
    
    if len(outlier_df_filtered) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        outlier_df_filtered.plot(x='Feature', y='Outlier_Percent', kind='bar', ax=ax, 
                                 color='coral', alpha=0.7, legend=False)
        ax.set_title('Outlier Percentage by Feature (IQR Method)', fontsize=14)
        ax.set_xlabel('Feature')
        ax.set_ylabel('Outlier Percentage (%)')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f%%', padding=3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / '07_outlier_detection.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved: {plots_dir / '07_outlier_detection.png'}")


def generate_insights(train):
    """Generate key insights from EDA"""
    print("\n" + "="*70)
    print("KEY INSIGHTS FOR MODELING")
    print("="*70)
    
    insights = []
    
    # 1. Target variable skewness
    skewness = train['Item_Outlet_Sales'].skew()
    if abs(skewness) > 1:
        insights.append(f"1. Target variable is {'right' if skewness > 0 else 'left'}-skewed (skew={skewness:.2f}). "
                       "Consider log transformation for linear models.")
    else:
        insights.append(f"1. Target variable is approximately normal (skew={skewness:.2f}).")
    
    # 2. Top correlated features
    numerical_cols = train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    correlations = train[numerical_cols].corr()['Item_Outlet_Sales'].abs().sort_values(ascending=False)
    top_3_features = correlations[1:4]
    insights.append(f"2. Top 3 features by correlation: {', '.join([f'{feat} ({val:.3f})' for feat, val in top_3_features.items()])}")
    
    # 3. Outlet analysis
    outlet_sales = train.groupby('Outlet_Identifier')['Item_Outlet_Sales'].mean().sort_values(ascending=False)
    insights.append(f"3. Best performing outlet: {outlet_sales.index[0]} (avg sales: {outlet_sales.iloc[0]:.2f})")
    insights.append(f"   Worst performing outlet: {outlet_sales.index[-1]} (avg sales: {outlet_sales.iloc[-1]:.2f})")
    
    # 4. Item Type analysis
    if 'Item_Type' in train.columns:
        item_type_sales = train.groupby('Item_Type')['Item_Outlet_Sales'].mean().sort_values(ascending=False)
        insights.append(f"4. Best selling category: {item_type_sales.index[0]} (avg: {item_type_sales.iloc[0]:.2f})")
    
    # 5. MRP impact
    if 'Item_MRP' in train.columns:
        mrp_corr = train[['Item_MRP', 'Item_Outlet_Sales']].corr().iloc[0, 1]
        insights.append(f"5. Item_MRP correlation with sales: {mrp_corr:.3f} - {'Strong' if abs(mrp_corr) > 0.5 else 'Moderate'} relationship")
    
    # 6. Feature count
    insights.append(f"6. Total features available: {len(train.columns) - 1} (excluding target)")
    insights.append(f"   - Numerical: {len(train.select_dtypes(include=['int64', 'float64']).columns) - 1}")
    insights.append(f"   - Categorical: {len(train.select_dtypes(include=['object', 'category']).columns)}")
    
    print("\n")
    for insight in insights:
        print(insight)
    
    return insights


def main():
    """Main EDA pipeline"""
    
    print("="*70)
    print("PHASE 2: EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    # Load configuration
    config = load_config()
    plots_dir = create_plots_directory(config)
    
    # Load processed data
    print("\nLoading processed data...")
    train = pd.read_csv('processed_train.csv')
    print(f"Train shape: {train.shape}")
    
    # Run analyses
    analyze_target_variable(train, plots_dir)
    analyze_numerical_features(train, plots_dir)
    analyze_categorical_features(train, plots_dir)
    analyze_correlations(train, plots_dir)
    analyze_sales_by_categories(train, plots_dir)
    analyze_top_features(train, plots_dir)
    detect_outliers(train, plots_dir)
    
    # Generate insights
    insights = generate_insights(train)
    
    # Save insights to file
    with open(plots_dir / 'eda_insights.txt', 'w') as f:
        f.write("KEY INSIGHTS FROM EXPLORATORY DATA ANALYSIS\n")
        f.write("="*70 + "\n\n")
        for insight in insights:
            f.write(insight + "\n")
    
    print(f"\n✓ Insights saved to: {plots_dir / 'eda_insights.txt'}")
    
    print("\n" + "="*70)
    print("✅ Phase 2: Exploratory Data Analysis COMPLETED!")
    print(f"   All plots saved to: {plots_dir}")
    print("="*70)


if __name__ == "__main__":
    main()
