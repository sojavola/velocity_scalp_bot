# VelocityScalp Bot — Guide de Déploiement

Bot de trading scalping M1 hybride : **MQL5 (MetaTrader 5)** + **Agent RL Python (PPO)**

---

## Architecture

```
MetaTrader 5 (MQL5)              Python (RL Agent)
┌──────────────────┐             ┌──────────────────┐
│ VelocityScalp.mq5│──data.csv──►│  live_agent.py   │
│                  │             │  (PPO - SB3)     │
│ Risk Management  │◄─signal.csv─│                  │
│ Order Execution  │             │  environment.py  │
│ TDI Indicator    │             │  train.py        │
└──────────────────┘             └──────────────────┘
```

---

## Structure des Fichiers

```
velocity_scalp_bot/
├── mql5/
│   ├── VelocityScalp.mq5           ← Expert Advisor principal
│   ├── TDI_Indicator.mq5           ← Indicateur TDI custom
│   └── VelocityScalp_Functions.mqh ← Fonctions utilitaires
├── rl_agent/
│   ├── environment.py              ← Environnement Gymnasium
│   ├── train.py                    ← Entraînement PPO
│   ├── live_agent.py               ← Agent en production
│   ├── backtest.py                 ← Rapport de backtest
│   └── requirements.txt
├── data/
│   ├── data.csv                    ← MT5 → Python (données marché)
│   └── signal.csv                  ← Python → MT5 (signal de trading)
├── models/
│   └── velocity_scalp_ppo/         ← Modèle PPO entraîné
└── README.md
```

---

## Étape 1 — Installation de MetaTrader 5

1. Télécharger MT5 sur [metatrader5.com](https://www.metatrader5.com)
2. Installer et créer un compte démo chez un broker proposant **BTC/USD** ou **BTCUSD**
   - Brokers recommandés pour crypto : ICMarkets, Pepperstone, XM
3. Vérifier que la paire **BTCUSD** (ou BTC/USD) est disponible dans l'explorateur de marché

---

## Étape 2 — Copie des Fichiers MQL5

Ouvrir le dossier de données MT5 :
**Menu Fichier → Ouvrir le dossier des données**

```bash
# Copier les fichiers MQL5
cp mql5/VelocityScalp_Functions.mqh  [MT5_DATA]/MQL5/Include/
cp mql5/TDI_Indicator.mq5            [MT5_DATA]/MQL5/Indicators/
cp mql5/VelocityScalp.mq5            [MT5_DATA]/MQL5/Experts/

# Créer le dossier data dans le dossier commun MT5
mkdir -p [MT5_DATA]/MQL5/Files/data/
```

---

## Étape 3 — Compilation dans MetaEditor

1. Ouvrir **MetaEditor** (touche F4 dans MT5)
2. Ouvrir `TDI_Indicator.mq5` → Compiler (F7) → 0 erreurs
3. Ouvrir `VelocityScalp.mq5` → Compiler (F7) → 0 erreurs
4. Vérifier l'onglet **Erreurs** — il doit être vide

---

## Étape 4 — Installation Python (Linux)

```bash
# Prérequis : Python 3.10+
python3 --version

# Créer un environnement virtuel
cd velocity_scalp_bot/rl_agent
python3 -m venv .venv
source .venv/bin/activate

# Installer les dépendances
pip install --upgrade pip
pip install -r requirements.txt

# Vérifier l'installation
python -c "import stable_baselines3; print('SB3 OK')"
python -c "import gymnasium; print('Gym OK')"
```

---

## Étape 5 — Export des Données Historiques M1 depuis MT5

Dans MT5 :

1. Ouvrir le graphique BTCUSD en timeframe M1
2. Menu **Outils → Historique des cotations**
3. Sélectionner BTCUSD, M1
4. Cliquer **Exporter** → sauvegarder sous `velocity_scalp_bot/data/history_M1.csv`

Format attendu du CSV :
```
timestamp,open,high,low,close,volume
2024.01.01 00:01,42000.00,42010.00,41995.00,42005.00,150
...
```

> Minimum recommandé : **6 mois de données M1** (~260 000 bougies)

---

## Étape 6 — Entraînement de l'Agent RL

```bash
cd velocity_scalp_bot/rl_agent
source .venv/bin/activate

# Entraînement standard (environ 1-2h selon GPU)
python train.py \
    --data ../data/history_M1.csv \
    --timesteps 1000000 \
    --n-envs 4 \
    --model-dir ../models/velocity_scalp_ppo

# Suivre l'entraînement avec TensorBoard (optionnel)
tensorboard --logdir ../models/velocity_scalp_ppo/tensorboard/
# Ouvrir http://localhost:6006 dans le navigateur
```

L'entraînement crée :
- `models/velocity_scalp_ppo/best/best_model.zip` ← modèle optimal
- `models/velocity_scalp_ppo/vec_normalize.pkl`   ← normalisation
- `models/velocity_scalp_ppo/metrics.json`         ← métriques

---

## Étape 7 — Validation du Backtest

```bash
python backtest.py \
    --data ../data/history_M1.csv \
    --model ../models/velocity_scalp_ppo/best/best_model \
    --output ../data/backtest_report.html \
    --balance 10000

# Ouvrir le rapport dans le navigateur
xdg-open ../data/backtest_report.html
```

Métriques minimales recommandées avant de passer en live :
- Sharpe Ratio > 1.5
- Max Drawdown < 15 %
- Win Rate > 50 %
- Profit Factor > 1.3

---

## Étape 8 — Lancement de l'Agent Live

```bash
cd velocity_scalp_bot/rl_agent
source .venv/bin/activate

python live_agent.py \
    --model ../models/velocity_scalp_ppo/best/best_model \
    --vec-norm ../models/velocity_scalp_ppo/vec_normalize.pkl \
    --data ../data/data.csv \
    --signal ../data/signal.csv \
    --interval 60 \
    --confidence 0.60
```

L'agent tourne en boucle et met à jour `data/signal.csv` toutes les 60 secondes.

Pour lancer en arrière-plan :
```bash
nohup python live_agent.py [options] > ../data/live_agent.log 2>&1 &
echo $! > ../data/agent.pid
```

Pour arrêter proprement :
```bash
kill $(cat ../data/agent.pid)
```

---

## Étape 9 — Activation de l'EA sur le Graphique MT5

1. Ouvrir le graphique **BTCUSD M1** dans MT5
2. Dans le Navigateur (Ctrl+N) → **Expert Advisors** → double-cliquer **VelocityScalp**
3. Configurer les paramètres :
   - `InpRiskPct` = 2.0 (% capital par trade)
   - `InpUseRL` = true (activer l'agent RL)
   - `InpRLConfMin` = 0.60 (confiance minimale)
   - `InpDataFile` = `data\data.csv`
   - `InpSignalFile` = `data\signal.csv`
4. Onglet **Commun** → cocher **Autoriser le trading en direct**
5. Cliquer **OK**
6. Vérifier que le smiley en haut à droite du graphique est **vert**

Dans la barre d'outils MT5 → bouton **Auto Trading** doit être **vert/actif**

---

## Étape 10 — Checklist Avant Trading Réel

### MT5
- [ ] EA compilé sans erreur dans MetaEditor
- [ ] Indicateur TDI visible sur le graphique (fenêtre séparée)
- [ ] Bouton "Auto Trading" vert dans MT5
- [ ] Smiley vert sur le graphique BTCUSD M1
- [ ] WebRequest activé (Outils → Options → EA → Autoriser WebRequest)
- [ ] Dossier `data/` accessible en lecture/écriture par MT5

### Python
- [ ] Modèle PPO entraîné et validé (metrics.json présent)
- [ ] Backtest : Sharpe > 1.5 et Drawdown < 15 %
- [ ] `live_agent.py` démarre sans erreur
- [ ] `data/signal.csv` se met à jour toutes les 60s (vérifier le timestamp)

### Pré-live
- [ ] Tester sur **compte démo** pendant au moins 1 semaine
- [ ] Vérifier les logs MT5 (onglet Experts) — pas d'erreur OrderSend
- [ ] Capital initial adapté au risk management (min recommandé : 1000 $)
- [ ] Stop journalier testé : perte > 3 % → EA s'arrête automatiquement

---

## Paramètres de l'EA (référence rapide)

| Paramètre | Défaut | Description |
|---|---|---|
| `InpRiskPct` | 2.0 | % du capital par trade |
| `InpTP1Pct` | 0.8 | TP1 en % (ferme 50%) |
| `InpTP2Pct` | 1.6 | TP2 en % (ferme reste) |
| `InpSLPct` | 0.5 | Stop Loss en % |
| `InpMaxTradesDay` | 5 | Trades max par jour |
| `InpMaxConsecLoss` | 3 | Pertes consécutives avant pause |
| `InpMaxDailyLoss` | 3.0 | Perte journalière max en % |
| `InpPauseMinutes` | 120 | Durée de pause en minutes |
| `InpUseRL` | true | Activer validation RL |
| `InpRLConfMin` | 0.60 | Confiance minimale RL |

---

## Dépannage

### L'EA ne trade pas
1. Vérifier que "Auto Trading" est actif (bouton vert)
2. Vérifier l'onglet Experts pour les messages d'erreur
3. Vérifier que la session de trading est active (08h-12h ou 13h-17h UTC)
4. Vérifier que le risk management n'a pas déclenché un stop

### Le signal RL n'est pas lu
1. Vérifier que `live_agent.py` tourne (`ps aux | grep live_agent`)
2. Vérifier que `data/signal.csv` se met à jour
3. Vérifier que le chemin dans MT5 correspond au dossier commun

### Erreur "Données insuffisantes" dans les logs
- Le buffer de données est trop court (< window + 60 bougies)
- Attendre que MT5 exporte suffisamment de données

### L'entraînement est lent
- Utiliser `--n-envs 8` si le CPU a 8+ cœurs
- Installer PyTorch avec support CUDA pour GPU :
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  ```

---

## Avertissement

> Ce bot est fourni à titre **éducatif**. Le trading de cryptomonnaies et de CFD
> implique un risque élevé de perte en capital. Testez **toujours** sur un compte
> démo avant tout déploiement réel. Les performances passées ne garantissent pas
> les performances futures.
