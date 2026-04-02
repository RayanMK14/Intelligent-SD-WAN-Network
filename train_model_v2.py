"""
Script d'entraînement du modèle IA — Version 2
Auteur : BENAZIZ Mohammed Rayane
Projet : Conception et Mise en place d'un Réseau SD-WAN Intelligent
Entreprise : NAFTAL - Direction Chéraga

Corrections apportées par rapport à la version initiale :
  - 3 classes (Normal / Warning / Anomaly) au lieu de 2
  - Dataset avec bruit statistique -> accuracy réaliste (~93-97%)
  - Métriques complètes : Confusion Matrix, Learning Curve,
    Classification Report, résultats sur Test Set
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics         import (classification_report,
                                     confusion_matrix,
                                     accuracy_score)

# ── Palette cohérente avec le rapport ──────────────────────────────────────
COLORS = {
    'Normal' : '#1D9E75',
    'Warning': '#EF9F27',
    'Anomaly': '#E24B4A',
}
CLASS_ORDER = ['Normal', 'Warning', 'Anomaly']

# ───────────────────────────────────────────────────────────────────────────
# 1. Chargement des données
# ───────────────────────────────────────────────────────────────────────────
df = pd.read_csv('sdwan_dataset_v2.csv')

X = df[['Latency_ms', 'Jitter_ms', 'Packet_Loss_pct']]
y = df['Network_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Données d'entraînement : {len(X_train)} | Test : {len(X_test)}")

# ───────────────────────────────────────────────────────────────────────────
# 2. Entraînement
# ───────────────────────────────────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=3,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy sur le Test Set : {accuracy * 100:.2f}%")

# ───────────────────────────────────────────────────────────────────────────
# 3. Sauvegarde du modèle
# ───────────────────────────────────────────────────────────────────────────
with open('sdwan_ai_brain_v2.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Modele sauvegarde : sdwan_ai_brain_v2.pkl")

# ───────────────────────────────────────────────────────────────────────────
# 4. Figure principale — 4 graphiques en une page
# ───────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 13))
fig.patch.set_facecolor('#F8F8F6')

gs = gridspec.GridSpec(2, 2, figure=fig,
                       hspace=0.42, wspace=0.35,
                       left=0.07, right=0.96,
                       top=0.91, bottom=0.07)

fig.suptitle(
    "Evaluation du Modele Random Forest — Reseau SD-WAN NAFTAL",
    fontsize=15, fontweight='bold', y=0.96, color='#2C2C2A'
)

# ═══════════════════════════════════════════════════
# Graphique 1 : Matrice de confusion (heatmap)
# ═══════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, 0])

cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

annot = np.array([
    [f"{v}\n({cm_pct[i,j]:.0f}%)" for j, v in enumerate(row)]
    for i, row in enumerate(cm)
])

sns.heatmap(
    cm_pct, annot=annot, fmt='', cmap='YlOrRd',
    xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
    linewidths=0.5, linecolor='white',
    annot_kws={'size': 11, 'weight': 'bold'},
    ax=ax1, cbar_kws={'label': '% par classe reelle'}
)
ax1.set_title("Matrice de Confusion", fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel("Classe Predite", fontsize=10)
ax1.set_ylabel("Classe Reelle", fontsize=10)
ax1.tick_params(axis='x', rotation=0)
ax1.tick_params(axis='y', rotation=0)

# ═══════════════════════════════════════════════════
# Graphique 2 : Courbe d'apprentissage
# ═══════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[0, 1])

train_sizes, train_scores, val_scores = learning_curve(
    model, X, y,
    cv=5,
    n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='accuracy'
)

train_mean = train_scores.mean(axis=1) * 100
train_std  = train_scores.std(axis=1)  * 100
val_mean   = val_scores.mean(axis=1)   * 100
val_std    = val_scores.std(axis=1)    * 100

ax2.plot(train_sizes, train_mean, 'o-',
         color='#185FA5', linewidth=2, markersize=5, label="Entrainement")
ax2.fill_between(train_sizes,
                 train_mean - train_std,
                 train_mean + train_std,
                 alpha=0.12, color='#185FA5')

ax2.plot(train_sizes, val_mean, 's-',
         color='#1D9E75', linewidth=2, markersize=5, label="Validation (CV)")
ax2.fill_between(train_sizes,
                 val_mean - val_std,
                 val_mean + val_std,
                 alpha=0.12, color='#1D9E75')

ax2.axhline(y=accuracy * 100, color='#E24B4A',
            linestyle='--', linewidth=1.2, alpha=0.7,
            label=f"Test ({accuracy*100:.1f}%)")

ax2.set_title("Courbe d'Apprentissage", fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel("Taille de l'ensemble d'entrainement", fontsize=10)
ax2.set_ylabel("Accuracy (%)", fontsize=10)
ax2.set_ylim(70, 102)
ax2.legend(fontsize=9, framealpha=0.8)
ax2.grid(True, alpha=0.25)

# ═══════════════════════════════════════════════════
# Graphique 3 : Classification Report (barres)
# ═══════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 0])

report = classification_report(y_test, y_pred,
                                labels=CLASS_ORDER,
                                output_dict=True)

metrics   = ['precision', 'recall', 'f1-score']
labels_fr = ['Precision', 'Rappel', 'Score F1']
x = np.arange(len(CLASS_ORDER))
width = 0.22

for idx, (metric, label_fr) in enumerate(zip(metrics, labels_fr)):
    vals = [report[cls][metric] * 100 for cls in CLASS_ORDER]
    bars = ax3.bar(x + idx * width, vals, width,
                   label=label_fr,
                   color=['#378ADD', '#1D9E75', '#E24B4A'][idx],
                   alpha=0.85, edgecolor='white', linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.8,
                 f"{v:.1f}%",
                 ha='center', va='bottom', fontsize=8, fontweight='bold')

ax3.set_title("Rapport de Classification par Classe",
              fontsize=12, fontweight='bold', pad=10)
ax3.set_xticks(x + width)
ax3.set_xticklabels(CLASS_ORDER, fontsize=10)
ax3.set_ylabel("Score (%)", fontsize=10)
ax3.set_ylim(0, 112)
ax3.legend(fontsize=9, framealpha=0.8)
ax3.grid(True, axis='y', alpha=0.25)
ax3.spines[['top', 'right']].set_visible(False)

# ═══════════════════════════════════════════════════
# Graphique 4 : Résultats sur données de Test
# ═══════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, 1])

test_df = X_test.copy().reset_index(drop=True)
test_df['Reel']   = y_test.values
test_df['Predit'] = y_pred
test_df['OK']     = test_df['Reel'] == test_df['Predit']

for cls in CLASS_ORDER:
    mask = test_df['Reel'] == cls
    ax4.scatter(
        test_df.loc[mask, 'Latency_ms'],
        test_df.loc[mask, 'Packet_Loss_pct'],
        label=cls,
        color=COLORS[cls],
        alpha=0.55, s=28, edgecolors='none'
    )

erreurs = test_df[~test_df['OK']]
ax4.scatter(
    erreurs['Latency_ms'], erreurs['Packet_Loss_pct'],
    marker='x', color='black', s=60, linewidths=1.2,
    zorder=5, label=f"Erreurs ({len(erreurs)})"
)

ax4.axvline(x=50,  color='#EF9F27', linestyle='--',
            linewidth=1, alpha=0.6, label="Seuil Warning (50ms)")
ax4.axvline(x=150, color='#E24B4A', linestyle='--',
            linewidth=1, alpha=0.6, label="Seuil Anomaly (150ms)")

ax4.set_title("Resultats sur le Test Set (20%)",
              fontsize=12, fontweight='bold', pad=10)
ax4.set_xlabel("Latence (ms)", fontsize=10)
ax4.set_ylabel("Perte de Paquets (%)", fontsize=10)
ax4.legend(fontsize=8, framealpha=0.8)
ax4.grid(True, alpha=0.20)
ax4.spines[['top', 'right']].set_visible(False)

fig.text(0.5, 0.015,
         f"Accuracy globale sur Test Set : {accuracy*100:.2f}%   |   "
         f"Entrainement : {len(X_train)} lignes   |   "
         f"Test : {len(X_test)} lignes   |   "
         f"Algorithme : Random Forest (100 arbres)",
         ha='center', fontsize=9.5, color='#444441',
         style='italic')

# ───────────────────────────────────────────────────────────────────────────
# 5. Sauvegarde
# ───────────────────────────────────────────────────────────────────────────
plt.savefig('metriques_ia_sdwan.png',
            dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()

# ───────────────────────────────────────────────────────────────────────────
# 6. Rapport texte dans le terminal
# ───────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 54)
print("   RAPPORT DE CLASSIFICATION COMPLET")
print("=" * 54)
print(classification_report(y_test, y_pred, labels=CLASS_ORDER))
print(f"Accuracy globale : {accuracy*100:.2f}%")
print(f"Erreurs sur {len(X_test)} echantillons : {len(erreurs)}")
print("=" * 54)
print("\nFigure sauvegardee : metriques_ia_sdwan.png")
