"""
Visualize Phase 3 Model Comparison Results
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Load results
results_df = pd.read_csv('results/model_results.csv')
results_df = results_df.sort_values('cv_rmse')

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Bar chart of CV RMSE with error bars
colors = ['#2ecc71' if x == results_df['cv_rmse'].min() else '#3498db' 
          for x in results_df['cv_rmse']]

axes[0].barh(results_df['model'], results_df['cv_rmse'], 
             xerr=results_df['cv_std'], capsize=5, color=colors, alpha=0.8)
axes[0].axvline(x=1100, color='red', linestyle='--', linewidth=2, label='Target (1100)')
axes[0].set_xlabel('Cross-Validation RMSE', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Model', fontsize=12, fontweight='bold')
axes[0].set_title('Model Performance Comparison (Lower is Better)', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(axis='x', alpha=0.3)

# Add values on bars
for i, (rmse, std) in enumerate(zip(results_df['cv_rmse'], results_df['cv_std'])):
    axes[0].text(rmse + 10, i, f'{rmse:.2f}±{std:.2f}', 
                va='center', fontsize=10, fontweight='bold')

# Plot 2: Model performance vs features
axes[1].scatter(results_df['n_features'], results_df['cv_rmse'], 
               s=300, c=colors, alpha=0.6, edgecolors='black', linewidth=2)
axes[1].axhline(y=1100, color='red', linestyle='--', linewidth=2, label='Target (1100)')
axes[1].set_xlabel('Number of Features', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Cross-Validation RMSE', fontsize=12, fontweight='bold')
axes[1].set_title('RMSE vs Feature Count', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

# Add model labels
for i, row in results_df.iterrows():
    axes[1].annotate(row['model'], 
                    (row['n_features'], row['cv_rmse']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('plots/08_model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Model comparison visualization saved: plots/08_model_comparison.png")

# Print summary
print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)
print(results_df.to_string(index=False))
print("\n")
print(f"Best Model: {results_df.iloc[0]['model']}")
print(f"Best CV RMSE: {results_df.iloc[0]['cv_rmse']:.2f}")
print(f"Target RMSE: 1100")
print(f"Status: {'✓ TARGET ACHIEVED!' if results_df.iloc[0]['cv_rmse'] < 1100 else '⚠ Target not met'}")
print("="*70)
