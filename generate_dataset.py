"""
Script de génération du dataset SD-WAN simulé
Auteur : BENAZIZ Mohammed Rayane
Projet : Conception et Mise en place d'un Réseau SD-WAN Intelligent
Entreprise : NAFTAL - Direction Chéraga

Ce script simule les métriques réseau collectées par les sondes SD-WAN
(Health Check) du FortiGate pour les deux tunnels IPsec (Principal et Backup).
Les données reflètent trois états réseau réels observés en environnement SD-WAN.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# ─────────────────────────────────────────────
# Paramètres de simulation (basés sur les seuils
# observés dans l'environnement EVE-NG / FortiGate)
# ─────────────────────────────────────────────
TOTAL_SAMPLES = 1500
TUNNELS       = ['To_Spoke', 'To_Spoke_Backup']
SPOKES        = ['Spoke_1', 'Spoke_2']

def generate_samples(n, state):
    """
    Génère n lignes de métriques réseau pour un état donné.

    Normal  : lien stable, faible latence et gigue, aucune perte
    Warning : dégradation progressive (congestion, micro-coupures)
    Anomaly : panne confirmée, perte élevée, latence critique
    """
    if state == 'Normal':
        latency = np.random.normal(loc=22,  scale=10, size=n).clip(5,   65)
        jitter  = np.random.normal(loc=4,   scale=2,  size=n).clip(0.5, 12)
        loss    = np.random.normal(loc=0.15, scale=0.15, size=n).clip(0, 0.8)

    elif state == 'Warning':
        latency = np.random.normal(loc=90,  scale=35, size=n).clip(40, 170)
        jitter  = np.random.normal(loc=20,  scale=8,  size=n).clip(8,  40)
        loss    = np.random.normal(loc=2.5, scale=1.8, size=n).clip(0.3, 6.5)

    else:  # Anomaly
        latency = np.random.normal(loc=200, scale=55, size=n).clip(120, 400)
        jitter  = np.random.normal(loc=45,  scale=15, size=n).clip(30,  90)
        loss    = np.random.normal(loc=12,  scale=6,  size=n).clip(4,   50)

    return latency, jitter, loss


# ─────────────────────────────────────────────
# Répartition réaliste des états
# ─────────────────────────────────────────────
distribution = {
    'Normal' : int(TOTAL_SAMPLES * 0.60),  # 900 lignes
    'Warning': int(TOTAL_SAMPLES * 0.25),  # 375 lignes
    'Anomaly': int(TOTAL_SAMPLES * 0.15),  # 225 lignes
}

records = []
base_time = datetime(2026, 1, 12, 8, 0, 0)
t = 0

for state, count in distribution.items():
    lat, jit, loss = generate_samples(count, state)
    for i in range(count):
        timestamp = base_time + timedelta(seconds=t * 3)
        spoke  = np.random.choice(SPOKES)
        tunnel = np.random.choice(TUNNELS)
        records.append([
            timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            spoke,
            tunnel,
            round(lat[i],  2),
            round(jit[i],  2),
            round(loss[i], 2),
            state
        ])
        t += 1

# Mélange aléatoire
np.random.shuffle(records)

df = pd.DataFrame(records, columns=[
    'Timestamp', 'Spoke', 'Tunnel',
    'Latency_ms', 'Jitter_ms', 'Packet_Loss_pct',
    'Network_Status'
])

# ─────────────────────────────────────────────
# Ajout du bruit sur les étiquettes (6%)
# Représente les cas ambigus réels du réseau
# ─────────────────────────────────────────────
classes   = ['Normal', 'Warning', 'Anomaly']
noise_idx = np.random.choice(df.index, size=int(len(df) * 0.06), replace=False)
for idx in noise_idx:
    current = df.loc[idx, 'Network_Status']
    others  = [c for c in classes if c != current]
    df.loc[idx, 'Network_Status'] = np.random.choice(others)

# Sauvegarde dans le dossier courant (Windows compatible)
df.to_csv('sdwan_dataset_v2.csv', index=False)

# ─────────────────────────────────────────────
# Rapport de vérification
# ─────────────────────────────────────────────
print("=" * 52)
print("   DATASET SD-WAN — Rapport de génération")
print("=" * 52)
print(f"\nTotal d'enregistrements : {len(df)}")
print(f"\nRépartition des classes :")
counts = df['Network_Status'].value_counts()
for cls, cnt in counts.items():
    pct = cnt / len(df) * 100
    bar = '|' * int(pct / 2)
    print(f"  {cls:<8} {cnt:>4} lignes  {pct:5.1f}%  {bar}")

print(f"\nStatistiques par état :")
print(df.groupby('Network_Status')[
    ['Latency_ms', 'Jitter_ms', 'Packet_Loss_pct']
].mean().round(2).to_string())

print(f"\nApercu (5 premieres lignes) :")
print(df.head().to_string(index=False))
print("\nFichier sauvegarde : sdwan_dataset_v2.csv")
print("=" * 52)
