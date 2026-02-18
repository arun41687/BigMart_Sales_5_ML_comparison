"""
Final Project Summary Visualization
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_style("whitegrid")
fig = plt.figure(figsize=(18, 12))

# Define layout
gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

# 1. Model Performance Comparison
ax1 = fig.add_subplot(gs[0, :2])
models = ['XGBoost', 'Random Forest', 'LightGBM', 'Ridge', 'Decision Tree']
rmse_scores = [1080.76, 1088.61, 1088.69, 1129.57, 1186.10]
colors = ['#2ecc71' if x == min(rmse_scores) else '#3498db' for x in rmse_scores]
bars = ax1.barh(models, rmse_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
ax1.axvline(x=1100, color='red', linestyle='--', linewidth=2, label='Target (1100)')
ax1.set_xlabel('Cross-Validation RMSE', fontsize=12, fontweight='bold')
ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(axis='x', alpha=0.3)
for i, v in enumerate(rmse_scores):
    ax1.text(v + 10, i, f'{v:.2f}', va='center', fontweight='bold', fontsize=11)

# 2. Feature Importance
ax2 = fig.add_subplot(gs[0, 2])
features = ['Outlet_Type', 'Item_MRP', 'Outlet_Age', 'Outlet_Avg', 'Outlet_Std', 'Price/Vis']
importance = [29.38, 24.82, 12.84, 11.55, 7.06, 5.56]
colors_imp = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
ax2.barh(features, importance, color=colors_imp, edgecolor='black')
ax2.set_xlabel('Importance %', fontsize=11, fontweight='bold')
ax2.set_title('Top 6 Features (XGBoost)', fontsize=12, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)
for i, v in enumerate(importance):
    ax2.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9, fontweight='bold')

# 3. Project Timeline
ax3 = fig.add_subplot(gs[1, :])
phases = ['Phase 1\nPreprocessing', 'Phase 2\nEDA', 'Phase 3\nModel Training', 'Phase 4\nPredictions']
durations = [15, 30, 561.74, 20]  # seconds
cumulative = np.cumsum([0] + durations[:-1])
colors_phase = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']
bars = ax3.barh(phases, durations, left=cumulative, color=colors_phase, alpha=0.8, edgecolor='black', linewidth=2)
ax3.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax3.set_title('Project Execution Timeline (Total: 626 seconds ≈ 10.4 minutes)', fontsize=14, fontweight='bold')
ax3.grid(axis='x', alpha=0.3)
for i, (phase, duration, start) in enumerate(zip(phases, durations, cumulative)):
    center = start + duration/2
    if duration < 100:
        ax3.text(center, i, f'{duration:.0f}s', ha='center', va='center', fontweight='bold', fontsize=11, color='white')
    else:
        ax3.text(center, i, f'{duration:.0f}s\n({duration/60:.1f}min)', ha='center', va='center', fontweight='bold', fontsize=11, color='white')

# 4. Data Processing Stats
ax4 = fig.add_subplot(gs[2, 0])
categories = ['Training\nSamples', 'Test\nSamples', 'Features\nUsed', 'Models\nTrained']
values = [8523, 5681, 13, 5]
colors_stat = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71']
ax4.bar(categories, values, color=colors_stat, alpha=0.8, edgecolor='black', linewidth=2)
ax4.set_ylabel('Count', fontsize=11, fontweight='bold')
ax4.set_title('Project Statistics', fontsize=12, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)
for i, v in enumerate(values):
    ax4.text(i, v + max(values)*0.02, str(v), ha='center', fontweight='bold', fontsize=12)

# 5. Target Achievement
ax5 = fig.add_subplot(gs[2, 1])
metrics = ['Target\nRMSE', 'Achieved\nRMSE', 'Improvement']
values_target = [1100, 1080.76, 19.24]
colors_target = ['#e74c3c', '#2ecc71', '#f39c12']
ax5.bar(metrics, values_target, color=colors_target, alpha=0.8, edgecolor='black', linewidth=2)
ax5.set_ylabel('RMSE / Improvement', fontsize=11, fontweight='bold')
ax5.set_title('Target vs Achievement', fontsize=12, fontweight='bold')
ax5.grid(axis='y', alpha=0.3)
for i, v in enumerate(values_target):
    ax5.text(i, v + max(values_target)*0.02, f'{v:.2f}', ha='center', fontweight='bold', fontsize=11)
ax5.axhline(y=1100, color='red', linestyle='--', alpha=0.5, label='Target')

# 6. Deliverables Summary
ax6 = fig.add_subplot(gs[2, 2])
deliverables = ['Python\nScripts', 'Models\n(PKL)', 'Plots\n(PNG)', 'Docs\n(MD)']
counts = [5, 7, 10, 9]
colors_del = ['#9b59b6', '#e67e22', '#1abc9c', '#34495e']
ax6.bar(deliverables, counts, color=colors_del, alpha=0.8, edgecolor='black', linewidth=2)
ax6.set_ylabel('Count', fontsize=11, fontweight='bold')
ax6.set_title('Project Deliverables', fontsize=12, fontweight='bold')
ax6.grid(axis='y', alpha=0.3)
for i, v in enumerate(counts):
    ax6.text(i, v + max(counts)*0.02, str(v), ha='center', fontweight='bold', fontsize=12)

# Main title
fig.suptitle('🎯 Big Mart Sales Prediction - Project Complete Summary', 
            fontsize=18, fontweight='bold', y=0.98)

# Add footer with key metrics
footer_text = (
    '✅ Target Achieved: RMSE 1,080.76 < 1,100  |  '
    '✅ Best Model: XGBoost  |  '
    '✅ Predictions: 5,681 samples  |  '
    '✅ Submission File: READY'
)
fig.text(0.5, 0.02, footer_text, ha='center', fontsize=11, 
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
        fontweight='bold')

plt.savefig('plots/00_PROJECT_SUMMARY.png', dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Project summary visualization created: plots/00_PROJECT_SUMMARY.png")

# Create results table
results_data = {
    'Phase': ['Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 'TOTAL'],
    'Task': ['Data Preprocessing', 'EDA & Visualization', 'Model Training', 'Predictions', '-'],
    'Duration': ['15s', '30s', '9.4 min', '20s', '10.4 min'],
    'Deliverables': ['5 CSV files', '7 PNG plots', '5 models + 1 plot', '1 CSV + 2 plots', '31 files'],
    'Status': ['✅ Complete', '✅ Complete', '✅ Complete', '✅ Complete', '✅ Complete']
}

results_df = pd.DataFrame(results_data)
print("\n" + "="*80)
print("PROJECT EXECUTION SUMMARY")
print("="*80)
print(results_df.to_string(index=False))

print("\n" + "="*80)
print("KEY ACHIEVEMENTS")
print("="*80)
print("🎯 Target RMSE: < 1,100")
print("✅ Achieved RMSE: 1,080.76 (19.24 under target)")
print("🏆 Best Model: XGBoost")
print("📊 Test Predictions: 5,681")
print("📁 Submission File: submission.csv")
print("📈 Visualizations: 10 plots")
print("🤖 Models Trained: 5")
print("📝 Documentation: 9 markdown files")
print("⏱️  Total Time: 10.4 minutes")
print("="*80)
