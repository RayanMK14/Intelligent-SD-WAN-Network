"""
Superviseur IA avec Forecasting réel — Version 2
Auteur : BENAZIZ Mohammed Rayane
Projet : Conception et Mise en place d'un Réseau SD-WAN Intelligent
Entreprise : NAFTAL - Direction Chéraga

Amélioration par rapport à la version initiale :
  - Remplacement du if/else par un modèle Linear Regression
  - Sliding Window de 5 lectures pour prédire la prochaine valeur
  - Trois niveaux d'alerte : Normal / Warning (prédictif) / Critical (confirmé)
  - Graphique final montrant la prédiction vs réalité
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')

from collections          import deque
from sklearn.linear_model import LinearRegression
from matplotlib.patches   import Patch

# ───────────────────────────────────────────────────────────────────────────
# 1. Chargement du modèle IA et du dataset
# ───────────────────────────────────────────────────────────────────────────
with open('sdwan_ai_brain_v2.pkl', 'rb') as f:
    rf_model = pickle.load(f)

df = pd.read_csv('sdwan_dataset_v2.csv')

# On travaille sur le tunnel principal du Spoke_1
tunnel_df = df[
    (df['Spoke'] == 'Spoke_1') &
    (df['Tunnel'] == 'To_Spoke')
].reset_index(drop=True).head(200)

# ───────────────────────────────────────────────────────────────────────────
# 2. Paramètres du Forecasting
# ───────────────────────────────────────────────────────────────────────────
WINDOW_SIZE   = 5    # nombre de lectures utilisées pour prédire
SEUIL_WARNING = 80   # ms — alerte prédictive si la prédiction dépasse ce seuil
SEUIL_ANOMALY = 150  # ms — confirmation de panne

# ───────────────────────────────────────────────────────────────────────────
# 3. Fonction de Forecasting par Linear Regression
# ───────────────────────────────────────────────────────────────────────────
def predict_next(window: deque) -> float:
    """
    Prend les WINDOW_SIZE dernières valeurs de latence,
    ajuste une droite de régression linéaire et prédit la valeur suivante.

    Exemple :
      window = [25, 38, 52, 71, 89]
      X      = [0, 1, 2, 3, 4]
      La droite ajustée prédit X=5 -> ~110ms
    """
    X = np.arange(len(window)).reshape(-1, 1)
    y = np.array(window)
    reg = LinearRegression()
    reg.fit(X, y)
    next_x = np.array([[len(window)]])
    return float(reg.predict(next_x)[0])


# ───────────────────────────────────────────────────────────────────────────
# 4. Boucle de supervision
# ───────────────────────────────────────────────────────────────────────────
latency_window = deque(maxlen=WINDOW_SIZE)

latencies_real = []
latencies_pred = []
alertes        = []
timestamps     = []

print("=" * 62)
print("   SUPERVISEUR IA SD-WAN -- Tunnel To_Spoke (Spoke_1)")
print("=" * 62)
print(f"{'Heure':<10} {'Latence':>9} {'Predit':>9} {'Statut RF':<10} {'Alerte'}")
print("-" * 62)

for idx, row in tunnel_df.iterrows():

    latency = row['Latency_ms']
    jitter  = row['Jitter_ms']
    loss    = row['Packet_Loss_pct']
    heure   = row['Timestamp'][11:19]

    # Detection par Random Forest (etat actuel)
    features = pd.DataFrame(
        [[latency, jitter, loss]],
        columns=['Latency_ms', 'Jitter_ms', 'Packet_Loss_pct']
    )
    rf_pred = rf_model.predict(features)[0]

    # Forecasting par Linear Regression (etat futur)
    latency_window.append(latency)
    if len(latency_window) == WINDOW_SIZE:
        next_latency = predict_next(latency_window)
    else:
        next_latency = latency

    # Logique d'alerte a trois niveaux
    if rf_pred == 'Anomaly':
        alerte  = 'CRITICAL'
        symbole = '[CRITICAL]'
    elif next_latency > SEUIL_WARNING and rf_pred == 'Normal':
        alerte  = 'WARNING'
        symbole = '[WARNING] '
    elif next_latency > SEUIL_ANOMALY:
        alerte  = 'WARNING'
        symbole = '[WARNING] '
    else:
        alerte  = 'Normal'
        symbole = '[Normal]  '

    if idx % 5 == 0 or alerte != 'Normal':
        print(f"{heure:<10} {latency:>7.1f}ms {next_latency:>7.1f}ms "
              f"{rf_pred:<10} {symbole} {alerte}")
        if alerte == 'CRITICAL':
            print(f"           --> ACTION : Basculement sur To_Spoke_Backup")
        elif alerte == 'WARNING':
            print(f"           --> PREDICTION : Latence imminente > {SEUIL_WARNING}ms")

    latencies_real.append(latency)
    latencies_pred.append(next_latency)
    alertes.append(alerte)
    timestamps.append(idx)

print("=" * 62)

n_normal   = alertes.count('Normal')
n_warning  = alertes.count('WARNING')
n_critical = alertes.count('CRITICAL')
print(f"\nResume : Normal={n_normal}  Warning={n_warning}  Critical={n_critical}")

# ───────────────────────────────────────────────────────────────────────────
# 5. Graphique : Latence réelle vs Prédiction + zones d'alerte
# ───────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9),
                          gridspec_kw={'height_ratios': [3, 1]})
fig.patch.set_facecolor('#F8F8F6')
fig.suptitle(
    "Superviseur IA SD-WAN — Latence Reelle vs Prediction (Forecasting)\n"
    "Tunnel To_Spoke — Spoke_1 — NAFTAL Direction Cheraga",
    fontsize=13, fontweight='bold', y=0.98, color='#2C2C2A'
)

ax = axes[0]

ax.axhspan(0,             SEUIL_WARNING, alpha=0.06, color='#1D9E75', label='Zone Normal')
ax.axhspan(SEUIL_WARNING, SEUIL_ANOMALY, alpha=0.08, color='#EF9F27', label='Zone Warning')
ax.axhspan(SEUIL_ANOMALY, 420,           alpha=0.08, color='#E24B4A', label='Zone Anomaly')

ax.axhline(y=SEUIL_WARNING, color='#EF9F27', linestyle='--',
           linewidth=1.2, alpha=0.7, label=f'Seuil Warning ({SEUIL_WARNING}ms)')
ax.axhline(y=SEUIL_ANOMALY, color='#E24B4A', linestyle='--',
           linewidth=1.2, alpha=0.7, label=f'Seuil Anomaly ({SEUIL_ANOMALY}ms)')

ax.plot(timestamps, latencies_real,
        color='#185FA5', linewidth=1.8, label='Latence reelle', zorder=3)
ax.plot(timestamps, latencies_pred,
        color='#E24B4A', linewidth=1.5, linestyle=':',
        label='Prediction (Linear Regression)', zorder=3, alpha=0.85)

w_idx = [i for i, a in enumerate(alertes) if a == 'WARNING']
if w_idx:
    ax.scatter(w_idx, [latencies_pred[i] for i in w_idx],
               color='#EF9F27', s=60, zorder=5,
               label=f'Alerte Warning ({len(w_idx)})', marker='^')

c_idx = [i for i, a in enumerate(alertes) if a == 'CRITICAL']
if c_idx:
    ax.scatter(c_idx, [latencies_real[i] for i in c_idx],
               color='#E24B4A', s=80, zorder=5,
               label=f'Alerte Critical ({len(c_idx)})', marker='X')

ax.set_ylabel('Latence (ms)', fontsize=11)
ax.set_xlim(0, len(timestamps) - 1)
ax.set_ylim(0, max(max(latencies_real), max(latencies_pred)) * 1.15)
ax.legend(fontsize=9, loc='upper left', framealpha=0.85)
ax.grid(True, alpha=0.2)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(labelbottom=False)

ax2 = axes[1]
alerte_num = [0 if a == 'Normal' else 1 if a == 'WARNING' else 2
              for a in alertes]
colors_bar = ['#1D9E75' if a == 0 else '#EF9F27' if a == 1 else '#E24B4A'
              for a in alerte_num]

ax2.bar(timestamps, [1] * len(timestamps), color=colors_bar,
        width=1.0, align='center', alpha=0.85)

ax2.set_yticks([])
ax2.set_xlabel('Indice de lecture (intervalle = 3 secondes)', fontsize=10)
ax2.set_xlim(0, len(timestamps) - 1)
ax2.set_ylabel('Alerte', fontsize=9)
ax2.spines[['top', 'right', 'left']].set_visible(False)

legend_els = [
    Patch(facecolor='#1D9E75', label='Normal'),
    Patch(facecolor='#EF9F27', label='Warning (predictif)'),
    Patch(facecolor='#E24B4A', label='Critical (confirme)'),
]
ax2.legend(handles=legend_els, fontsize=9,
           loc='upper right', framealpha=0.85)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('forecasting_sdwan.png',
            dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("\nGraphique sauvegarde : forecasting_sdwan.png")
