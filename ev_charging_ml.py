"""
EV Charging Efficiency - Machine Learning Simulation
Based on: "Enhancing Electric Vehicle Charging Efficiency and Ensuring
Reliable System Performance Through Machine Learning"
Authors: Dr. B. Rajesh Kumar et al., M Kumarasamy College of Engineering
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET GENERATION
# ─────────────────────────────────────────────
np.random.seed(42)
N = 1000

def generate_dataset(n=N):
    """Generate synthetic EV charging session data."""
    starting_soc   = np.random.uniform(10, 90, n)          # % remaining
    time_of_charge = np.random.uniform(0, 23, n)            # hour of day
    day_of_week    = np.random.randint(1, 8, n)             # 1=Mon … 7=Sun
    ambient_temp   = np.random.normal(25, 10, n)            # °C
    grid_load      = np.random.uniform(0.3, 1.0, n)         # normalised 0-1
    electricity_price = np.random.uniform(0.05, 0.30, n)    # $/kWh

    # Session duration class:  1 = <2 h,  2 = 2-6 h,  3 = >6 h
    duration_raw = (
        (100 - starting_soc) * 0.05
        + grid_load * 2
        + np.random.normal(0, 0.5, n)
    )
    session_class = np.where(duration_raw < 2, 1,
                    np.where(duration_raw < 6, 2, 3))

    df = pd.DataFrame({
        'starting_soc':      starting_soc,
        'time_of_charge':    time_of_charge,
        'day_of_week':       day_of_week,
        'ambient_temp':      ambient_temp,
        'grid_load':         grid_load,
        'electricity_price': electricity_price,
        'session_class':     session_class
    })
    return df

df = generate_dataset()
print("Dataset shape:", df.shape)
print(df.describe().round(2))

# ─────────────────────────────────────────────
# 2. FEATURE DISTRIBUTION HISTOGRAMS  (Fig 2)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
fig.suptitle('Feature Distribution Histograms', fontsize=14, fontweight='bold')

features = ['starting_soc', 'time_of_charge', 'day_of_week',
            'ambient_temp', 'grid_load', 'electricity_price']
titles   = ['Starting SOC (%)', 'Time of Charge (Hour)',
            'Day of Week', 'Ambient Temperature (°C)',
            'Grid Load (normalised)', 'Electricity Price ($/kWh)']

for ax, feat, title in zip(axes.flat, features, titles):
    ax.hist(df[feat], bins=20, color='steelblue', edgecolor='white', alpha=0.85)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(title)
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig2_feature_distributions.png', dpi=150)
plt.close()
print("Saved: fig2_feature_distributions.png")

# ─────────────────────────────────────────────
# 3. CLASS DISTRIBUTION  (Fig 7)
# ─────────────────────────────────────────────
class_counts = df['session_class'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(['Class 1\n(<2 hrs)', 'Class 2\n(2-6 hrs)', 'Class 3\n(>6 hrs)'],
              class_counts.values, color=['#FF00FF', '#FF00FF', '#FF00FF'],
              edgecolor='black')
ax.set_title('Class Distribution', fontweight='bold')
ax.set_ylabel('Count')
for bar, v in zip(bars, class_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(v), ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig7_class_distribution.png', dpi=150)
plt.close()
print("Saved: fig7_class_distribution.png")

# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
feature_cols = ['starting_soc', 'time_of_charge', 'day_of_week',
                'ambient_temp', 'grid_load', 'electricity_price']
X = df[feature_cols].values
y = df['session_class'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Random Forest ──
rf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)
rf.fit(X_train, y_train)

# ── SVM ──
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(X_train_s, y_train)

# ── ANN (MLP) ──
ann = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                    activation='relu', random_state=42)
ann.fit(X_train_s, y_train)

print("\n── Model Accuracies ──")
for name, mdl, Xte in [
    ('Random Forest', rf,  X_test),
    ('SVM',           svm, X_test_s),
    ('ANN (MLP)',     ann, X_test_s)]:
    acc = accuracy_score(y_test, mdl.predict(Xte))
    print(f"  {name}: {acc*100:.2f}%")

# ─────────────────────────────────────────────
# 5. OOB ERROR vs NUMBER OF TREES  (Fig 3)
# ─────────────────────────────────────────────
tree_counts = list(range(1, 101))
oob_errors  = []
for n_trees in tree_counts:
    m = RandomForestClassifier(n_estimators=n_trees, oob_score=True,
                               random_state=42)
    m.fit(X_train, y_train)
    oob_errors.append(1 - m.oob_score_)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tree_counts, oob_errors, color='steelblue', linewidth=1.5)
ax.set_title('OOB Error vs. Number of Trees', fontweight='bold')
ax.set_xlabel('Number of Trees')
ax.set_ylabel('Out-of-Bag Classification Error')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig3_oob_error.png', dpi=150)
plt.close()
print("Saved: fig3_oob_error.png")

# ─────────────────────────────────────────────
# 6. FEATURE IMPORTANCE  (Fig 4)
# ─────────────────────────────────────────────
importances = rf.feature_importances_
feat_labels = ['Starting SOC', 'Time of Charge', 'Day of Week',
               'Ambient Temp', 'Grid Load', 'Electricity Price']

fig, ax = plt.subplots(figsize=(8, 4))
colors = ['steelblue' if v >= 0 else 'salmon' for v in importances]
ax.bar(range(len(importances)), importances, color=colors, edgecolor='black')
ax.set_xticks(range(len(feat_labels)))
ax.set_xticklabels(feat_labels, rotation=30, ha='right', fontsize=9)
ax.set_title('Feature Importance (Random Forest)', fontweight='bold')
ax.set_ylabel('Importance Score')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig4_feature_importance.png', dpi=150)
plt.close()
print("Saved: fig4_feature_importance.png")

# ─────────────────────────────────────────────
# 7. CONFUSION MATRIX  (Fig 5)
# ─────────────────────────────────────────────
y_pred_rf = rf.predict(X_test)
cm = confusion_matrix(y_test, y_pred_rf)

fig, ax = plt.subplots(figsize=(5, 4))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                              display_labels=['Class 1', 'Class 2', 'Class 3'])
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title('Confusion Matrix (Random Forest)', fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig5_confusion_matrix.png', dpi=150)
plt.close()
print("Saved: fig5_confusion_matrix.png")

# ─────────────────────────────────────────────
# 8. ACCURACY PER CLASS  (Fig 6)
# ─────────────────────────────────────────────
per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Class 1\n(<2 hrs)', 'Class 2\n(2-6 hrs)', 'Class 3\n(>6 hrs)'],
       per_class_acc, color=['gold', 'gold', 'gold'], edgecolor='black')
ax.set_title('Accuracy per Class', fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 100)
for i, v in enumerate(per_class_acc):
    ax.text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig6_accuracy_per_class.png', dpi=150)
plt.close()
print("Saved: fig6_accuracy_per_class.png")

# ─────────────────────────────────────────────
# 9. BATTERY SoC ESTIMATION (ANN-based)
# ─────────────────────────────────────────────
print("\n── SoC Estimation (ANN) ──")
# Simulate time-series battery data
time_steps = np.arange(0, 120)   # minutes
soc_actual = 20 + 60 * (1 - np.exp(-time_steps / 60)) + np.random.normal(0, 0.5, 120)
voltage    = 3.0 + 1.2 * (soc_actual / 100) + np.random.normal(0, 0.02, 120)
current    = 10 - 8 * (soc_actual / 100) + np.random.normal(0, 0.1, 120)
temp       = 25 + 0.05 * time_steps + np.random.normal(0, 0.2, 120)

X_soc = np.column_stack([voltage, current, temp, time_steps])
y_soc = soc_actual

Xtr_s, Xte_s, ytr_s, yte_s = train_test_split(X_soc, y_soc,
                                               test_size=0.2, random_state=42)
sc2 = StandardScaler()
ann_soc = MLPClassifier.__new__(MLPClassifier)  # reuse scaler only
from sklearn.neural_network import MLPRegressor
ann_soc = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
ann_soc.fit(sc2.fit_transform(Xtr_s), ytr_s)
soc_pred = ann_soc.predict(sc2.transform(X_soc))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(time_steps, soc_actual, label='Actual SoC', linewidth=2)
ax.plot(time_steps, soc_pred, '--', label='ANN Predicted SoC', linewidth=2)
ax.set_title('Battery SoC Estimation using ANN', fontweight='bold')
ax.set_xlabel('Time (minutes)')
ax.set_ylabel('State of Charge (%)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/soc_estimation.png', dpi=150)
plt.close()
print("Saved: soc_estimation.png")

# ─────────────────────────────────────────────
# 10. ENERGY CONSUMPTION PREDICTION
# ─────────────────────────────────────────────
t = np.arange(0, 100)
energy_actual = (
    10 + 0.3 * t
    + 5 * np.sin(2 * np.pi * t / 50)
    + np.random.normal(0, 0.8, 100)
)

Xen = t.reshape(-1, 1)
sc3 = StandardScaler()
from sklearn.neural_network import MLPRegressor as MR
ann_en = MR(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
ann_en.fit(sc3.fit_transform(Xen), energy_actual)
energy_pred = ann_en.predict(sc3.transform(Xen))

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(t, energy_actual, label='Actual Energy (kWh)', linewidth=2)
ax.plot(t, energy_pred, '--', label='Predicted Energy (kWh)', linewidth=2, color='orangered')
ax.set_title('Energy Consumption Prediction (ANN)', fontweight='bold')
ax.set_xlabel('Time Step')
ax.set_ylabel('Energy Consumed (kWh)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/energy_prediction.png', dpi=150)
plt.close()
print("Saved: energy_prediction.png")

# ─────────────────────────────────────────────
# 11. GRID LOAD BALANCING SIMULATION
# ─────────────────────────────────────────────
hours = np.arange(0, 24)
base_load       = 50 + 30 * np.sin(np.pi * (hours - 6) / 12)
unmanaged_ev    = base_load + 20 * np.random.uniform(0.5, 1.5, 24)
ml_managed_ev   = base_load + 8  * np.random.uniform(0.5, 1.5, 24)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hours, base_load,     label='Base Grid Load',      linewidth=2, color='gray')
ax.plot(hours, unmanaged_ev,  label='Unmanaged EV Charging', linewidth=2,
        color='tomato', linestyle='--')
ax.plot(hours, ml_managed_ev, label='ML-Managed Charging',  linewidth=2,
        color='seagreen')
ax.axhspan(80, 100, alpha=0.1, color='red', label='Overload Zone')
ax.set_title('Grid Load Balancing: ML-Managed vs Unmanaged EV Charging',
             fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Grid Load (MW)')
ax.set_xticks(hours)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/grid_load_balancing.png', dpi=150)
plt.close()
print("Saved: grid_load_balancing.png")

# ─────────────────────────────────────────────
# 12. CLASSIFICATION REPORT
# ─────────────────────────────────────────────
print("\n── Random Forest Classification Report ──")
print(classification_report(y_test, y_pred_rf,
      target_names=['<2 hrs', '2-6 hrs', '>6 hrs']))

print("\n── All output plots saved to /mnt/user-data/outputs/ ──")
