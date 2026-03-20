"""
train.py — Version Scalping Agressif
Entraînement optimisé pour fréquence + micro TP/SL.
"""

import os, json, logging, argparse
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from stable_baselines3.common.callbacks import (
    CheckpointCallback, EvalCallback, BaseCallback, CallbackList
)
from stable_baselines3.common.monitor import Monitor
from environment import AggressiveScalpEnv, add_features, WINDOW_SIZE

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler("../models/training.log")])
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# CALLBACK MÉTRIQUES SCALPING
# ──────────────────────────────────────────────────────────────────────
class ScalpMetricsCallback(BaseCallback):

    def __init__(self, log_freq=5_000, target_trades_per_day=50):
        super().__init__()
        self.log_freq    = log_freq
        self.target_tpd  = target_trades_per_day
        self.all_trades  = []
        self.all_wr      = []
        self.all_pnl     = []

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            infos = self.locals.get("infos", [])
            for info in infos:
                if "total_trades" in info:
                    self.all_trades.append(info["total_trades"])
                    self.all_wr.append(info.get("win_rate", 0))
                    self.all_pnl.append(info.get("total_pnl", 0))

            if len(self.all_trades) >= 10:
                avg_t  = np.mean(self.all_trades[-50:])
                avg_wr = np.mean(self.all_wr[-50:])
                avg_p  = np.mean(self.all_pnl[-50:])
                target = "✅" if avg_t >= self.target_tpd * 0.5 else "⚠"
                log.info(f"Step {self.n_calls:>8,} | "
                         f"Trades/ep={avg_t:.0f} {target} | "
                         f"WR={avg_wr:.1f}% | PnL={avg_p:.2f}")
        return True


# ──────────────────────────────────────────────────────────────────────
# CHARGEMENT DONNÉES
# ──────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    log.info(f"Chargement : {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Introuvable : {path}")
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    required = {"open","high","low","close","volume"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"Colonnes manquantes : {required - set(df.columns)}")
    df = (df.dropna(subset=list(required))
           .sort_values("timestamp" if "timestamp" in df.columns else df.columns[0])
           .reset_index(drop=True))
    log.info(f"{len(df):,} bougies")
    return df


def split_data(df, ratio=0.8):
    n = int(len(df) * ratio)
    return df.iloc[:n].copy(), df.iloc[n:].copy()


# ──────────────────────────────────────────────────────────────────────
# ÉVALUATION
# ──────────────────────────────────────────────────────────────────────
def evaluate(model, df_test, initial_balance=10_000.0):
    env = AggressiveScalpEnv(df_test, WINDOW_SIZE, initial_balance)
    obs, _ = env.reset()
    balances = [initial_balance]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(int(action))
        balances.append(info["balance"])

    balances = np.array(balances)
    rets     = np.diff(balances) / (balances[:-1] + 1e-10)

    sharpe = np.mean(rets) / (np.std(rets) + 1e-10) * np.sqrt(252 * 1440) if np.std(rets) > 0 else 0
    peak   = np.maximum.accumulate(balances)
    max_dd = float(((peak - balances) / (peak + 1e-10)).max()) * 100
    total  = (balances[-1] / balances[0] - 1) * 100
    pos    = rets[rets > 0]
    neg    = rets[rets < 0]
    pf     = abs(pos.sum()) / (abs(neg.sum()) + 1e-10)

    metrics = {
        "Return (%)":    round(total, 2),
        "Sharpe":        round(float(sharpe), 3),
        "Max DD (%)":    round(max_dd, 2),
        "Win Rate (%)":  round(env.win_rate * 100, 2),
        "Profit Factor": round(float(pf), 3),
        "Total Trades":  env.total_trades,
        "Final Balance": round(float(balances[-1]), 2),
    }
    log.info("── Métriques ──")
    for k, v in metrics.items(): log.info(f"  {k}: {v}")
    return metrics


# ──────────────────────────────────────────────────────────────────────
# ENTRAÎNEMENT
# ──────────────────────────────────────────────────────────────────────
def train(data_path, total_timesteps=1_000_000, n_envs=4,
           model_dir="../models/velocity_scalp_ppo", n_seeds=3):

    os.makedirs(model_dir, exist_ok=True)
    df = load_data(data_path)
    df_train, df_test = split_data(df, 0.8)

    best_sharpe = -999.0
    all_metrics = {}

    for seed in range(n_seeds):
        log.info(f"\n{'='*50}\nAgent {seed+1}/{n_seeds} (seed={seed})\n{'='*50}")

        def make_env():
            def _f():
                e = AggressiveScalpEnv(df_train.copy(), WINDOW_SIZE, 10_000.0)
                return Monitor(e)
            return _f

        vec_env = DummyVecEnv([make_env() for _ in range(n_envs)])
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True,
                                clip_obs=10.0, clip_reward=15.0)

        eval_env = VecNormalize(
            DummyVecEnv([lambda: Monitor(AggressiveScalpEnv(df_test.copy()))]),
            norm_obs=True, norm_reward=False, training=False
        )

        # Architecture adaptée au scalping rapide
        # Réseau plus léger mais plus rapide → réactivité accrue
        policy_kwargs = dict(
            net_arch=dict(
                pi=[256, 128, 64],
                vf=[256, 128, 64],
            ),
            activation_fn=nn.ELU,
            ortho_init=True,
        )

        model = PPO(
            "MlpPolicy", vec_env,
            learning_rate=lambda f: 3e-4 * (0.5 + 0.5 * f),  # LR cosine
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.97,      # Gamma plus court → valorise les gains rapides
            gae_lambda=0.92,
            clip_range=0.20,
            normalize_advantage=True,
            ent_coef=0.010,  # Plus d'exploration → plus de trades
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            seed=seed, verbose=0,
            tensorboard_log=f"{model_dir}/tb/",
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        callbacks = CallbackList([
            CheckpointCallback(
                save_freq=max(100_000 // n_envs, 1),
                save_path=f"{model_dir}/ckpt/s{seed}/",
                name_prefix=f"scalp_s{seed}",
                save_vecnormalize=True,
            ),
            EvalCallback(
                eval_env,
                best_model_save_path=f"{model_dir}/best_s{seed}/",
                eval_freq=max(50_000 // n_envs, 1),
                n_eval_episodes=3, deterministic=True, verbose=0,
            ),
            ScalpMetricsCallback(log_freq=5_000, target_trades_per_day=50),
        ])

        model.learn(total_timesteps, callback=callbacks,
                    progress_bar=True, tb_log_name=f"PPO_Aggressive_s{seed}")

        model.save(f"{model_dir}/final_s{seed}")
        vec_env.save(f"{model_dir}/vecnorm_s{seed}.pkl")

        m = evaluate(model, df_test)
        all_metrics[f"seed_{seed}"] = m

        if m["Sharpe"] > best_sharpe:
            best_sharpe = m["Sharpe"]
            model.save(f"{model_dir}/best/best_model")
            log.info(f"Nouveau meilleur — Sharpe={best_sharpe:.3f}")

        vec_env.close(); eval_env.close()

    best_key = max(all_metrics, key=lambda k: all_metrics[k]["Sharpe"])
    best_m   = all_metrics[best_key]

    with open(f"{model_dir}/metrics.json", "w") as f:
        json.dump({"best": best_m, "all": all_metrics}, f, indent=2)

    log.info(f"\n=== Meilleur modèle : {best_key} ===")
    for k, v in best_m.items(): log.info(f"  {k}: {v}")

    return best_m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",       default="../data/history_M1.csv")
    p.add_argument("--timesteps",  type=int,   default=1_000_000)
    p.add_argument("--n-envs",     type=int,   default=4)
    p.add_argument("--n-seeds",    type=int,   default=3)
    p.add_argument("--model-dir",  default="../models/velocity_scalp_ppo")
    args = p.parse_args()

    train(args.data, args.timesteps, args.n_envs, args.model_dir, args.n_seeds)
