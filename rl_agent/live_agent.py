"""
live_agent.py — Version Scalping Agressif
Cycle 30s (demi-bougie M1), 3 types de signaux, ensemble voting.
"""

import os, sys, json, time, signal, logging, argparse
from pathlib import Path
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from environment import AggressiveScalpEnv, add_features, WINDOW_SIZE

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler("../data/live_agent.log")])
log = logging.getLogger(__name__)

ACTION_LABELS = {0: "HOLD", 1: "BUY", 2: "SELL"}
_running = True

def _stop(sig, f):
    global _running
    log.info("Arrêt demandé")
    _running = False

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT,  _stop)


# ──────────────────────────────────────────────────────────────────────
class AggressiveLiveAgent:
    """
    Agent scalping agressif — cycle 30s, ensemble 3 modèles.
    Détecte automatiquement le type de signal (TDI/MicroEMA/Bounce).
    """

    FEATURE_COLS = AggressiveScalpEnv.FEATURE_COLS

    def __init__(self, model_paths: List[str],
                 data_path="../data/data.csv",
                 signal_path="../data/signal.csv",
                 metrics_path="../data/metrics_live.json",
                 conf_threshold=0.55):

        self.data_path    = Path(data_path)
        self.signal_path  = Path(signal_path)
        self.metrics_path = Path(metrics_path)
        self.conf_thresh  = conf_threshold
        self.buffer       = pd.DataFrame()

        # Charger les modèles
        self.models = []
        for p in model_paths:
            try:
                m = PPO.load(p, device="cpu")
                self.models.append(m)
                log.info(f"Modèle chargé : {p}")
            except Exception as e:
                log.warning(f"Modèle ignoré {p} : {e}")

        if not self.models:
            raise RuntimeError("Aucun modèle disponible")

        log.info(f"Ensemble de {len(self.models)} modèle(s) prêt")

        # Stats live
        self.stats = {"total":0, "buy":0, "sell":0, "hold":0,
                      "errors":0, "disagreements":0}

        # Anti-Martingale live
        self.consec_wins      = 0
        self.consec_losses    = 0
        self.risk_multiplier  = 1.0

        # Détection type de signal courant
        self.current_signal_type = 0
        self.last_signal_time    = None

    # ──────────────────────────────────────────────────────────────
    def load_data(self) -> bool:
        if not self.data_path.exists():
            return False
        try:
            df = pd.read_csv(self.data_path)
            df.columns = df.columns.str.lower().str.strip()
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            req = {"open","high","low","close","volume"}
            if not req.issubset(set(df.columns)):
                return False
            df = df.dropna(subset=list(req)).sort_values(
                "timestamp" if "timestamp" in df.columns else df.columns[0]
            )
            self.buffer = df.tail(400).reset_index(drop=True)
            return len(self.buffer) >= WINDOW_SIZE + 50
        except Exception as e:
            log.error(f"Lecture data.csv : {e}")
            return False

    # ──────────────────────────────────────────────────────────────
    def build_observation(self) -> Optional[np.ndarray]:
        if len(self.buffer) < WINDOW_SIZE + 50:
            return None
        try:
            df = add_features(self.buffer.copy())
            df["rsi_slope"] = df["rsi"].diff(2) / 2.0
            df = df.fillna(0)

            # Détecter le type de signal dominant sur la dernière bougie
            self._detect_live_signal_type(df)

            window = df.tail(WINDOW_SIZE)[self.FEATURE_COLS].values
            window = np.nan_to_num(window, 0.0).clip(-10, 10).flatten().astype(np.float32)

            account = np.array([
                1.0, 0.0, 0.0, 0.0,
                float(self.risk_multiplier),
            ], dtype=np.float32)

            return np.concatenate([window, account])
        except Exception as e:
            log.error(f"Construction observation : {e}")
            return None

    def _detect_live_signal_type(self, df: pd.DataFrame):
        """Détecter le type de signal actif pour logguer."""
        if len(df) < 5:
            return
        last = df.iloc[-1]
        prev = df.iloc[-2]

        rsi      = last.get("rsi", 50)
        rsi_prev = prev.get("rsi", 50)
        mbb_mid  = last.get("mbb_mid", 50)
        mbb_mid_p= prev.get("mbb_mid", 50)
        mbb_up   = last.get("mbb_upper", 70)
        mbb_lo   = last.get("mbb_lower", 30)
        ema3     = last.get("ema3", 0)
        ema8     = last.get("ema8", 0)
        ema3_p   = prev.get("ema3", 0)
        ema8_p   = prev.get("ema8", 0)

        # TDI Bounce
        if (rsi_prev <= mbb_lo and rsi > rsi_prev) or \
           (rsi_prev >= mbb_up and rsi < rsi_prev):
            self.current_signal_type = 3
        # TDI Classic
        elif (rsi_prev < mbb_mid_p and rsi >= mbb_mid) or \
             (rsi_prev > mbb_mid_p and rsi <= mbb_mid):
            self.current_signal_type = 1
        # Micro EMA
        elif (ema3_p <= ema8_p and ema3 > ema8) or \
             (ema3_p >= ema8_p and ema3 < ema8):
            self.current_signal_type = 2
        else:
            self.current_signal_type = 0

    # ──────────────────────────────────────────────────────────────
    def ensemble_predict(self, obs: np.ndarray) -> tuple:
        votes = {0: 0.0, 1: 0.0, 2: 0.0}
        action_list = []

        for model in self.models:
            try:
                import torch
                obs_t = torch.tensor(obs.reshape(1,-1), dtype=torch.float32)
                with torch.no_grad():
                    dist  = model.policy.get_distribution(obs_t)
                    probs = dist.distribution.probs.cpu().numpy()[0]
                a = int(np.argmax(probs))
                votes[a] += float(probs[a])
                action_list.append(a)
            except Exception:
                votes[0] += 0.33

        if len(set(action_list)) > 1:
            self.stats["disagreements"] += 1

        action     = max(votes, key=votes.get)
        total      = sum(votes.values())
        confidence = votes[action] / (total + 1e-10)
        return action, confidence, votes

    # ──────────────────────────────────────────────────────────────
    def compute_levels(self, price: float, action: int, atr: float) -> tuple:
        """Calcule SL/TP adaptés au type de signal."""
        sl_dist = min(atr * 0.8, price * 0.0018) if atr > 0 else price * 0.0018

        # Bounce → TP plus serré (mean-reversion)
        if self.current_signal_type == 3:
            tp1_pct, tp2_pct = 0.0020, 0.0040
        # TDI Classic → TP standard
        elif self.current_signal_type == 1:
            tp1_pct, tp2_pct = 0.0025, 0.0050
        # Micro EMA → TP très serré (signal rapide)
        else:
            tp1_pct, tp2_pct = 0.0020, 0.0035

        if action == 1:
            return price - sl_dist, price*(1+tp1_pct), price*(1+tp2_pct)
        elif action == 2:
            return price + sl_dist, price*(1-tp1_pct), price*(1-tp2_pct)
        return price, price, price

    # ──────────────────────────────────────────────────────────────
    def compute_position_size(self, confidence: float) -> float:
        """Taille de position selon confiance + Anti-Martingale."""
        base = 0.5
        # Anti-Martingale : augmenter après wins
        am_factor = min(1.0 + self.consec_wins * 0.20, 2.0)
        # Pondérer par confiance
        size = base * am_factor * (confidence / 0.80)
        return float(np.clip(size, 0.1, 1.0))

    # ──────────────────────────────────────────────────────────────
    def write_signal(self, action, conf, sl, tp1, tp2, size, regime=0):
        ts = datetime.utcnow().strftime("%Y.%m.%d %H:%M:%S")
        sig_names = {0:"NONE", 1:"TDI", 2:"MEMA", 3:"BOUNCE"}
        try:
            with open(self.signal_path, "w", encoding="utf-8") as f:
                f.write("timestamp,action,confidence,sl_price,tp1_price,"
                        "tp2_price,position_size_pct,regime\n")
                f.write(f"{ts},{action},{conf:.6f},{sl:.5f},{tp1:.5f},"
                        f"{tp2:.5f},{size:.4f},{regime}\n")

            self.stats["total"] += 1
            self.stats[ACTION_LABELS[action].lower()] += 1

            if action != 0:
                log.info(
                    f"▶ {ACTION_LABELS[action]} | Signal={sig_names[self.current_signal_type]} | "
                    f"Conf={conf:.0%} | Size={size:.0%} | "
                    f"SL={sl:.3f} TP1={tp1:.3f} TP2={tp2:.3f} | "
                    f"WStreak={self.consec_wins} | RiskMult={self.risk_multiplier:.1f}x"
                )

            # Sauvegarder métriques toutes les 30 prédictions
            if self.stats["total"] % 30 == 0:
                self._save_metrics()

        except Exception as e:
            log.error(f"Écriture signal.csv : {e}")
            self.stats["errors"] += 1

    def write_hold(self):
        self.write_signal(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    def _save_metrics(self):
        try:
            data = {
                "timestamp":      datetime.utcnow().isoformat(),
                "stats":          self.stats,
                "models":         len(self.models),
                "consec_wins":    self.consec_wins,
                "risk_multiplier":self.risk_multiplier,
                "current_signal": self.current_signal_type,
            }
            with open(self.metrics_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────
    def run_once(self):
        if not self.load_data():
            self.write_hold()
            return

        obs = self.build_observation()
        if obs is None:
            self.write_hold()
            return

        try:
            action, conf, votes = self.ensemble_predict(obs)
        except Exception as e:
            log.error(f"Prédiction : {e}")
            self.write_hold()
            return

        if conf < self.conf_thresh:
            self.write_hold()
            return

        # Prix et ATR courants
        price = float(self.buffer.iloc[-1]["close"])
        try:
            from environment import compute_atr
            atr_s = compute_atr(self.buffer.tail(15), 10)
            atr   = float(atr_s.iloc[-1]) if not atr_s.empty else price * 0.003
        except Exception:
            atr = price * 0.003

        sl, tp1, tp2 = self.compute_levels(price, action, atr)
        size         = self.compute_position_size(conf)

        # Régime simple
        try:
            df_tmp = add_features(self.buffer.tail(60).copy())
            ema50  = float(df_tmp.iloc[-1].get("ema50", price))
            adx    = float(df_tmp.iloc[-1].get("atr", 0)) / (price + 1e-10) * 10000
            regime = 1 if (price > ema50 and adx > 0.5) else \
                     2 if (price < ema50 and adx > 0.5) else 0
        except Exception:
            regime = 0

        self.write_signal(action, conf, sl, tp1, tp2, size, regime)

    # ──────────────────────────────────────────────────────────────
    def run(self, interval: int = 30):
        """
        Boucle principale — 30 secondes par cycle.
        Toutes les 2 itérations = 1 bougie M1 complète.
        """
        log.info(
            f"Agent Scalping Agressif démarré | "
            f"{len(self.models)} modèle(s) | "
            f"Cycle={interval}s | Conf≥{self.conf_thresh:.0%}"
        )
        while _running:
            t0 = time.time()
            try:
                self.run_once()
            except Exception as e:
                log.error(f"Erreur : {e}", exc_info=True)

            elapsed = time.time() - t0
            wait    = max(0, interval - elapsed)
            if _running:
                time.sleep(wait)

        log.info(f"Arrêt — Stats : {self.stats}")
        self._save_metrics()


# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=[
        "../models/velocity_scalp_ppo/best_s0/best_model",
        "../models/velocity_scalp_ppo/best_s1/best_model",
        "../models/velocity_scalp_ppo/best_s2/best_model",
    ])
    p.add_argument("--data",       default="../data/data.csv")
    p.add_argument("--signal",     default="../data/signal.csv")
    p.add_argument("--interval",   type=int,   default=30)   # 30s = demi-bougie M1
    p.add_argument("--confidence", type=float, default=0.55) # Seuil plus bas = plus de trades
    args = p.parse_args()

    agent = AggressiveLiveAgent(
        model_paths   = args.models,
        data_path     = args.data,
        signal_path   = args.signal,
        conf_threshold= args.confidence,
    )
    agent.run(interval=args.interval)
