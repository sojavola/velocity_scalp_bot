"""
backtest.py
Backtest complet — compare la stratégie classique vs l'agent RL.
Génère un rapport HTML interactif avec Plotly.

Usage :
    python backtest.py --data ../data/history_M1.csv \
                       --model ../models/velocity_scalp_ppo/best/best_model \
                       --output ../data/backtest_report.html
"""

import os
import argparse
import logging
from datetime import datetime
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from stable_baselines3 import PPO

from environment import VelocityScalpEnv, add_features, WINDOW_SIZE, BUY, SELL, HOLD


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Exécution du backtest RL
# ──────────────────────────────────────────────────────────────────────────────
def run_rl_backtest(model: PPO, df: pd.DataFrame,
                     initial_balance: float = 10_000.0) -> Dict:
    """Exécute le backtest avec l'agent RL et collecte les données."""

    env = VelocityScalpEnv(df, window_size=WINDOW_SIZE, initial_balance=initial_balance)
    obs, _ = env.reset()

    balances  = [initial_balance]
    actions   = []
    positions = []
    prices    = []
    rewards   = []
    timestamps = []

    done = False
    step = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        obs, reward, done, _, info = env.step(action)

        balances.append(info["balance"])
        actions.append(action)
        positions.append(info["position"])
        prices.append(float(df.iloc[min(env.current_step, len(df) - 1)]["close"]))
        rewards.append(reward)

        if "timestamp" in df.columns:
            idx = min(env.current_step, len(df) - 1)
            timestamps.append(df.iloc[idx]["timestamp"])
        else:
            timestamps.append(step)

        step += 1

    return {
        "balances":    balances,
        "actions":     actions,
        "positions":   positions,
        "prices":      prices,
        "rewards":     rewards,
        "timestamps":  timestamps,
        "total_trades": env.total_trades,
        "win_rate":    env.win_rate,
        "total_pnl":   env.total_pnl,
        "final_balance": env.balance,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Stratégie classique (règles Velocity Scalp sans RL)
# ──────────────────────────────────────────────────────────────────────────────
def run_classic_backtest(df: pd.DataFrame,
                          initial_balance: float = 10_000.0) -> Dict:
    """Backtest de la stratégie classique Velocity Scalp."""

    df = add_features(df.copy())
    df = df.reset_index(drop=True)

    balance    = initial_balance
    position   = 0    # 0=neutre, 1=long, -1=short
    entry_price = 0.0
    balances   = [balance]
    actions    = []
    trades     = []
    tp1_hit    = False

    tp1_pct, tp2_pct, sl_pct = 0.008, 0.016, 0.005
    fee = 0.001

    for i in range(50, len(df)):
        row      = df.iloc[i]
        prev_row = df.iloc[i - 1]
        price    = row["close"]

        action = HOLD

        # === CONDITIONS LONG ===
        if position == 0:
            ema_long  = row["ema5"] > row["ema13"] > row["ema50"]
            rsi_cross = prev_row["rsi"] < prev_row["mbb_mid"] and row["rsi"] >= row["mbb_mid"]
            rsi_zone  = 50 <= row["rsi"] <= 70
            above_vwap = row["close"] > row["vwap"]
            vol_ok    = row["vol_ratio"] >= 1.3

            if ema_long and rsi_cross and rsi_zone and above_vwap and vol_ok:
                action = BUY
                position    = 1
                entry_price = price
                tp1_hit     = False

            # === CONDITIONS SHORT ===
            ema_short   = row["ema5"] < row["ema13"] < row["ema50"]
            rsi_cross_s = prev_row["rsi"] > prev_row["mbb_mid"] and row["rsi"] <= row["mbb_mid"]
            rsi_zone_s  = 30 <= row["rsi"] <= 50
            below_vwap  = row["close"] < row["vwap"]

            if ema_short and rsi_cross_s and rsi_zone_s and below_vwap and vol_ok:
                action = SELL
                position    = -1
                entry_price = price
                tp1_hit     = False

        # === GESTION POSITION OUVERTE ===
        elif position != 0:
            if position == 1:  # LONG
                pnl_pct = (price - entry_price) / entry_price

                if pnl_pct <= -sl_pct:    # SL
                    action = SELL
                elif not tp1_hit and pnl_pct >= tp1_pct:  # TP1
                    tp1_hit = True
                    pnl = entry_price * tp1_pct * 0.5 * (balance * 0.02 / (entry_price * sl_pct))
                    balance += pnl * (1 - fee)
                elif tp1_hit and pnl_pct >= tp2_pct:  # TP2
                    action = SELL
                # SL dynamique
                elif price < row["ema13"] or row["ema5"] < row["ema13"]:
                    action = SELL

                if action == SELL and position == 1:
                    pnl = (price - entry_price) / entry_price * balance * 0.02
                    balance += pnl * (1 - fee)
                    trades.append({
                        "type": "LONG",
                        "entry": entry_price,
                        "exit": price,
                        "pnl": pnl,
                        "pnl_pct": (price - entry_price) / entry_price * 100,
                    })
                    position = 0
                    entry_price = 0.0

            else:  # SHORT
                pnl_pct = (entry_price - price) / entry_price

                if pnl_pct <= -sl_pct:
                    action = BUY
                elif not tp1_hit and pnl_pct >= tp1_pct:
                    tp1_hit = True
                    pnl = entry_price * tp1_pct * 0.5 * (balance * 0.02 / (entry_price * sl_pct))
                    balance += pnl * (1 - fee)
                elif tp1_hit and pnl_pct >= tp2_pct:
                    action = BUY
                elif price > row["ema13"]:
                    action = BUY

                if action == BUY and position == -1:
                    pnl = (entry_price - price) / entry_price * balance * 0.02
                    balance += pnl * (1 - fee)
                    trades.append({
                        "type": "SHORT",
                        "entry": entry_price,
                        "exit": price,
                        "pnl": pnl,
                        "pnl_pct": (entry_price - price) / entry_price * 100,
                    })
                    position = 0
                    entry_price = 0.0

        actions.append(action)
        balances.append(balance)

    wins = [t for t in trades if t["pnl"] > 0]

    return {
        "balances":     balances,
        "actions":      actions,
        "trades":       trades,
        "total_trades": len(trades),
        "win_rate":     len(wins) / max(len(trades), 1),
        "total_pnl":    balance - initial_balance,
        "final_balance": balance,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Calcul des métriques
# ──────────────────────────────────────────────────────────────────────────────
def compute_metrics(balances: List[float], name: str = "") -> Dict:
    balances = np.array(balances)
    returns  = np.diff(balances) / (balances[:-1] + 1e-10)

    total_ret = (balances[-1] - balances[0]) / balances[0] * 100

    # Sharpe (annualisé M1)
    rf = 0.0
    excess_ret = returns - rf
    sharpe = 0.0
    if np.std(excess_ret) > 0:
        sharpe = np.mean(excess_ret) / np.std(excess_ret) * np.sqrt(252 * 1440)

    # Sortino
    neg_ret = excess_ret[excess_ret < 0]
    sortino = 0.0
    if len(neg_ret) > 0 and np.std(neg_ret) > 0:
        sortino = np.mean(excess_ret) / np.std(neg_ret) * np.sqrt(252 * 1440)

    # Max Drawdown
    peak = balances[0]
    max_dd = 0.0
    for b in balances:
        if b > peak:
            peak = b
        dd = (peak - b) / (peak + 1e-10)
        max_dd = max(max_dd, dd)

    # Calmar
    annual_ret = total_ret / 100 if total_ret > 0 else 0
    calmar = annual_ret / (max_dd + 1e-10) if max_dd > 0 else 0

    return {
        "name":          name,
        "Return (%)":    round(total_ret, 2),
        "Sharpe":        round(sharpe, 3),
        "Sortino":       round(sortino, 3),
        "Calmar":        round(calmar, 3),
        "Max DD (%)":    round(max_dd * 100, 2),
        "Final Balance": round(float(balances[-1]), 2),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Génération du rapport HTML
# ──────────────────────────────────────────────────────────────────────────────
def generate_html_report(
    df: pd.DataFrame,
    rl_results: Dict,
    classic_results: Dict,
    output_path: str,
    initial_balance: float = 10_000.0,
):
    log.info("Génération du rapport HTML...")

    rl_metrics      = compute_metrics(rl_results["balances"],      "Agent RL (PPO)")
    classic_metrics = compute_metrics(classic_results["balances"],  "Stratégie Classique")

    # ── Sous-graphiques
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Courbe de Portfolio",
            "Distribution des Trades (RL)",
            "Heatmap Performance par Heure",
            "Comparaison Drawdown",
            "Distribution des Actions RL",
            "Métriques Comparatives",
        ],
        row_heights=[0.4, 0.3, 0.3],
    )

    timestamps = rl_results["timestamps"]
    x_axis = timestamps if timestamps else list(range(len(rl_results["balances"])))

    # ── 1. Courbe portfolio
    fig.add_trace(go.Scatter(
        x=x_axis[:len(rl_results["balances"])],
        y=rl_results["balances"],
        name="Agent RL (PPO)",
        line=dict(color="#00ff88", width=2),
    ), row=1, col=1)

    x_classic = list(range(len(classic_results["balances"])))
    fig.add_trace(go.Scatter(
        x=x_classic,
        y=classic_results["balances"],
        name="Stratégie Classique",
        line=dict(color="#ff6b6b", width=2),
    ), row=1, col=1)

    fig.add_hline(y=initial_balance, line_dash="dash",
                   line_color="gray", row=1, col=1)

    # ── 2. Distribution PnL RL
    if rl_results.get("rewards"):
        fig.add_trace(go.Histogram(
            x=rl_results["rewards"],
            name="Rewards RL",
            marker_color="#4ecdc4",
            nbinsx=50,
            showlegend=False,
        ), row=1, col=2)

    # ── 3. Heatmap par heure
    if timestamps and len(timestamps) > 0:
        try:
            ts_series = pd.to_datetime(timestamps[:len(rl_results["actions"])])
            hours   = ts_series.dt.hour.values
            rewards = np.array(rl_results["rewards"])
            min_len = min(len(hours), len(rewards))
            hours, rewards = hours[:min_len], rewards[:min_len]

            hour_perf = pd.DataFrame({"hour": hours, "reward": rewards})
            hour_avg  = hour_perf.groupby("hour")["reward"].mean()

            fig.add_trace(go.Bar(
                x=hour_avg.index.tolist(),
                y=hour_avg.values.tolist(),
                name="Perf/Heure",
                marker_color=[
                    "#00ff88" if v > 0 else "#ff6b6b"
                    for v in hour_avg.values
                ],
                showlegend=False,
            ), row=2, col=1)
        except Exception as e:
            log.warning(f"Heatmap ignorée : {e}")

    # ── 4. Drawdown comparé
    def drawdown_series(balances):
        balances = np.array(balances)
        peak = np.maximum.accumulate(balances)
        return (balances - peak) / (peak + 1e-10) * 100

    fig.add_trace(go.Scatter(
        x=x_axis[:len(rl_results["balances"])],
        y=drawdown_series(rl_results["balances"]),
        name="Drawdown RL",
        fill="tozeroy",
        line=dict(color="#00ff88", width=1),
        fillcolor="rgba(0,255,136,0.1)",
    ), row=2, col=2)

    fig.add_trace(go.Scatter(
        x=x_classic,
        y=drawdown_series(classic_results["balances"]),
        name="Drawdown Classique",
        fill="tozeroy",
        line=dict(color="#ff6b6b", width=1),
        fillcolor="rgba(255,107,107,0.1)",
    ), row=2, col=2)

    # ── 5. Distribution actions RL
    action_labels = ["HOLD", "BUY", "SELL"]
    action_counts = [
        rl_results["actions"].count(i) for i in range(3)
    ]
    fig.add_trace(go.Pie(
        labels=action_labels,
        values=action_counts,
        hole=0.4,
        marker_colors=["#gray", "#00ff88", "#ff6b6b"],
        showlegend=False,
    ), row=3, col=1)

    # ── 6. Tableau métriques
    all_metrics = [rl_metrics, classic_metrics]
    metric_names = ["Return (%)", "Sharpe", "Sortino", "Calmar",
                    "Max DD (%)", "Final Balance"]

    fig.add_trace(go.Table(
        header=dict(
            values=["Métrique", "Agent RL (PPO)", "Stratégie Classique"],
            fill_color="#1a1a2e",
            font=dict(color="white", size=12),
            align="center",
        ),
        cells=dict(
            values=[
                metric_names,
                [rl_metrics.get(m, "N/A") for m in metric_names],
                [classic_metrics.get(m, "N/A") for m in metric_names],
            ],
            fill_color=[
                ["#16213e"] * len(metric_names),
                ["#0f3460" if rl_metrics.get(m, 0) >= classic_metrics.get(m, 0)
                 else "#3d0000" for m in metric_names],
                ["#0f3460" if classic_metrics.get(m, 0) >= rl_metrics.get(m, 0)
                 else "#3d0000" for m in metric_names],
            ],
            font=dict(color="white"),
            align="center",
        ),
    ), row=3, col=2)

    # ── Mise en forme globale
    fig.update_layout(
        title=dict(
            text="VelocityScalp — Rapport de Backtest RL vs Classique",
            font=dict(size=20, color="#ffffff"),
            x=0.5,
        ),
        template="plotly_dark",
        paper_bgcolor="#0a0a0a",
        plot_bgcolor="#0a0a0a",
        height=1200,
        showlegend=True,
        legend=dict(
            bgcolor="rgba(0,0,0,0.5)",
            bordercolor="rgba(255,255,255,0.2)",
            font=dict(color="white"),
        ),
    )

    # ── Sauvegarder le rapport
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="cdn")
    log.info(f"Rapport HTML généré : {output_path}")

    # ── Afficher le résumé dans le terminal
    print("\n" + "="*60)
    print("       RÉSULTATS DU BACKTEST")
    print("="*60)
    print(f"{'Métrique':<20} {'RL (PPO)':>15} {'Classique':>15}")
    print("-"*60)
    for m in metric_names:
        rl_val  = rl_metrics.get(m, "N/A")
        cl_val  = classic_metrics.get(m, "N/A")
        winner  = "←" if rl_val > cl_val else ""
        print(f"{m:<20} {str(rl_val):>15} {str(cl_val):>15} {winner}")
    print("="*60)
    print(f"\nRapport complet : {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Point d'entrée CLI
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest VelocityScalp — RL vs Classique")
    parser.add_argument(
        "--data", type=str, default="../data/history_M1.csv",
        help="Données historiques M1 (CSV)"
    )
    parser.add_argument(
        "--model", type=str,
        default="../models/velocity_scalp_ppo/best/best_model",
        help="Chemin modèle PPO"
    )
    parser.add_argument(
        "--output", type=str, default="../data/backtest_report.html",
        help="Chemin du rapport HTML généré"
    )
    parser.add_argument(
        "--balance", type=float, default=10_000.0,
        help="Capital initial (défaut: 10000)"
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.2,
        help="Proportion de données pour le test (défaut: 0.2)"
    )
    args = parser.parse_args()

    # Charger les données
    if not os.path.exists(args.data):
        log.error(f"Fichier de données introuvable : {args.data}")
        import sys; sys.exit(1)

    df = pd.read_csv(args.data, parse_dates=["timestamp"] if "timestamp" in
                     pd.read_csv(args.data, nrows=1).columns else None)
    df.columns = df.columns.str.lower().str.strip()
    df = df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in df.columns \
         else df.reset_index(drop=True)

    # Utiliser uniquement la portion de test (non vue pendant l'entraînement)
    n_test = int(len(df) * args.test_ratio)
    df_test = df.iloc[-n_test:].reset_index(drop=True)
    log.info(f"Backtest sur {len(df_test):,} bougies")

    # Charger le modèle RL
    if not os.path.exists(args.model + ".zip") and not os.path.exists(args.model):
        log.error(f"Modèle introuvable : {args.model}")
        sys.exit(1)

    model = PPO.load(args.model, device="cpu")
    log.info("Modèle PPO chargé")

    # Exécuter les backtests
    log.info("Backtest Agent RL...")
    rl_results = run_rl_backtest(model, df_test, args.balance)

    log.info("Backtest Stratégie Classique...")
    classic_results = run_classic_backtest(df_test, args.balance)

    # Générer le rapport
    generate_html_report(
        df=df_test,
        rl_results=rl_results,
        classic_results=classic_results,
        output_path=args.output,
        initial_balance=args.balance,
    )
