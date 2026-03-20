"""
environment.py — Version Scalping Agressif 50 trades/jour
Micro TP/SL + Reward fréquence + 3 types de signaux + Anti-Martingale
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict

HOLD, BUY, SELL = 0, 1, 2
WINDOW_SIZE     = 15       # Fenêtre réduite pour scalping rapide
N_FEATURES      = 26

# Micro TP/SL scalping agressif
TP1_PCT = 0.0025   # +0.25%
TP2_PCT = 0.0050   # +0.50%
TP3_PCT = 0.0090   # +0.90%
SL_PCT  = 0.0018   # -0.18%

TRANSACTION_FEE  = 0.0008  # 0.08% (réaliste BTC)
OVERTRADE_PEN    = 0.0005  # Pénalité réduite → encourage plus de trades
MIN_BARS_BETWEEN = 2       # Minimum 2 bougies entre 2 trades


# ──────────────────────────────────────────────────────────────────────
# INDICATEURS
# ──────────────────────────────────────────────────────────────────────
def compute_rsi(s: pd.Series, p: int = 13) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(com=p-1, min_periods=p).mean()
    l = (-d).clip(lower=0).ewm(com=p-1, min_periods=p).mean()
    return 100.0 - (100.0 / (1.0 + g / (l + 1e-10)))

def compute_ema(s: pd.Series, p: int) -> pd.Series:
    return s.ewm(span=p, adjust=False).mean()

def compute_mbb(rsi: pd.Series, p: int = 34, dev: float = 1.6185):
    mid = rsi.rolling(p).mean()
    std = rsi.rolling(p).std()
    return mid + dev*std, mid, mid - dev*std

def compute_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    if "timestamp" in df.columns:
        df = df.copy()
        df["_d"] = pd.to_datetime(df["timestamp"]).dt.date
        pv  = (tp * df["volume"]).groupby(df["_d"]).cumsum()
        vol = df["volume"].groupby(df["_d"]).cumsum()
    else:
        pv, vol = (tp * df["volume"]).cumsum(), df["volume"].cumsum()
    return pv / (vol + 1e-10)

def compute_atr(df: pd.DataFrame, p: int = 10) -> pd.Series:
    hl  = df["high"] - df["low"]
    hpc = (df["high"] - df["close"].shift(1)).abs()
    lpc = (df["low"]  - df["close"].shift(1)).abs()
    return pd.concat([hl, hpc, lpc], axis=1).max(axis=1).rolling(p).mean()

def compute_cvd(df: pd.DataFrame, w: int = 10) -> pd.Series:
    rng  = (df["high"] - df["low"]).replace(0, np.nan)
    buy  = (df["close"] - df["low"])  / rng * df["volume"]
    sell = (df["high"]  - df["close"]) / rng * df["volume"]
    return (buy - sell).fillna(0).rolling(w).sum()

def compute_volume_ratio(vol: pd.Series, p: int = 14) -> pd.Series:
    return vol / (vol.rolling(p).mean() + 1e-10)

def detect_signal_type(df: pd.DataFrame) -> pd.Series:
    """
    Détecte le type de signal dominant sur chaque bougie.
    0=aucun, 1=TDI classic, 2=Micro EMA, 3=TDI Bounce
    """
    rsi     = df["rsi"]
    mbb_mid = df["mbb_mid"]
    mbb_up  = df["mbb_upper"]
    mbb_lo  = df["mbb_lower"]
    ema3    = df["ema3"]
    ema8    = df["ema8"]
    ema21   = df["ema21"]

    sig = pd.Series(0, index=df.index)

    # Signal TDI : RSI croise MBB Mid + EMA3>EMA8>EMA21 ou inverse
    tdi_long  = (rsi.shift(1) < mbb_mid.shift(1)) & (rsi >= mbb_mid) & (ema3 > ema8) & (ema8 > ema21)
    tdi_short = (rsi.shift(1) > mbb_mid.shift(1)) & (rsi <= mbb_mid) & (ema3 < ema8) & (ema8 < ema21)
    sig[tdi_long | tdi_short] = 1

    # Signal Micro EMA : EMA3 croise EMA8
    mema_long  = (ema3.shift(1) <= ema8.shift(1)) & (ema3 > ema8)
    mema_short = (ema3.shift(1) >= ema8.shift(1)) & (ema3 < ema8)
    sig[(mema_long | mema_short) & (sig == 0)] = 2

    # Signal Bounce : RSI touche MBB extrêmes
    bounce_long  = (rsi.shift(1) <= mbb_lo.shift(1)) & (rsi > rsi.shift(1))
    bounce_short = (rsi.shift(1) >= mbb_up.shift(1)) & (rsi < rsi.shift(1))
    sig[(bounce_long | bounce_short) & (sig == 0)] = 3

    return sig

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["rsi"]                           = compute_rsi(df["close"], 13)
    df["mbb_upper"], df["mbb_mid"], df["mbb_lower"] = compute_mbb(df["rsi"], 34, 1.6185)
    df["ema3"]                          = compute_ema(df["close"], 3)
    df["ema8"]                          = compute_ema(df["close"], 8)
    df["ema21"]                         = compute_ema(df["close"], 21)
    df["ema50"]                         = compute_ema(df["close"], 50)
    df["vwap"]                          = compute_vwap(df)
    df["vol_ratio"]                     = compute_volume_ratio(df["volume"], 14)
    df["atr"]                           = compute_atr(df, 10)
    df["atr_norm"]                      = df["atr"] / (df["close"] + 1e-10)
    df["cvd_norm"]                      = compute_cvd(df, 10) / (df["volume"].rolling(10).sum() + 1e-10)

    # Returns courts pour scalping
    df["ret_1"]  = df["close"].pct_change(1)
    df["ret_3"]  = df["close"].pct_change(3)
    df["ret_8"]  = df["close"].pct_change(8)

    # Microstructure
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_ratio"]   = (df["close"] - df["open"]).abs() / rng
    df["upper_shadow"] = (df["high"] - df[["open","close"]].max(axis=1)) / rng
    df["lower_shadow"] = (df[["open","close"]].min(axis=1) - df["low"]) / rng

    # EMA spreads normalisés
    df["ema3_ema8_spread"]  = (df["ema3"]  - df["ema8"])  / (df["atr"] + 1e-10)
    df["ema8_ema21_spread"] = (df["ema8"]  - df["ema21"]) / (df["atr"] + 1e-10)
    df["vwap_dev"]          = (df["close"] - df["vwap"])  / (df["atr"] + 1e-10)
    df["rsi_mbb_dist"]      = (df["rsi"]   - df["mbb_mid"]) / 10.0  # Normalisé

    # Type de signal détecté
    df["signal_type"] = detect_signal_type(df) / 3.0  # Normalisé 0-1

    # Session
    df["session_hour"] = pd.to_datetime(df["timestamp"]).dt.hour / 23.0 \
                         if "timestamp" in df.columns else 0.5

    # Normalisation prix/volume
    df["close_norm"]  = (df["close"]  - df["close"].rolling(30).mean())  / (df["close"].rolling(30).std()  + 1e-10)
    df["volume_norm"] = (df["volume"] - df["volume"].rolling(30).mean()) / (df["volume"].rolling(30).std() + 1e-10)

    return df.fillna(0)


# ──────────────────────────────────────────────────────────────────────
# ENVIRONNEMENT
# ──────────────────────────────────────────────────────────────────────

class AggressiveScalpEnv(gym.Env):
    """
    Environnement scalping agressif 50 trades/jour.
    - Micro TP/SL adaptés au scalping M1
    - 3 types de signaux encodés dans les features
    - Anti-Martingale simulé dans la gestion de position
    - Reward qui valorise la fréquence ET la qualité
    """

    metadata = {"render_modes": ["human"]}

    FEATURE_COLS = [
        # TDI (conservé)
        "rsi", "mbb_upper", "mbb_mid", "mbb_lower", "rsi_mbb_dist",
        # EMAs
        "ema3", "ema8", "ema21", "ema50",
        "ema3_ema8_spread", "ema8_ema21_spread",
        # VWAP + volume
        "vwap_dev", "vol_ratio", "cvd_norm",
        # ATR + returns courts
        "atr_norm", "ret_1", "ret_3", "ret_8",
        # Microstructure
        "body_ratio", "upper_shadow", "lower_shadow",
        # Normalisation
        "close_norm", "volume_norm",
        # Signal type + session
        "signal_type", "session_hour",
        # Momentum RSI court
        "rsi_slope",
    ]

    def __init__(self, df: pd.DataFrame, window_size: int = WINDOW_SIZE,
                 initial_balance: float = 10_000.0, render_mode=None):
        super().__init__()
        self.window          = window_size
        self.initial_balance = initial_balance
        self.render_mode     = render_mode

        df_feat = add_features(df.reset_index(drop=True))
        df_feat["rsi_slope"] = df_feat["rsi"].diff(2) / 2.0
        self.raw_df = df_feat.fillna(0).reset_index(drop=True)

        assert len(self.FEATURE_COLS) == N_FEATURES, \
            f"Feature mismatch: {len(self.FEATURE_COLS)} vs {N_FEATURES}"

        obs_dim = self.window * N_FEATURES + 5  # +5 états compte
        self.observation_space = spaces.Box(-10.0, 10.0, (obs_dim,), np.float32)
        self.action_space      = spaces.Discrete(3)

        self._reset_state()

    def _reset_state(self):
        self.current_step      = self.window + 40
        self.balance           = self.initial_balance
        self.position          = 0
        self.entry_price       = 0.0
        self.entry_atr         = 0.0
        self.last_trade_step   = -999
        self.total_trades      = 0
        self.winning_trades    = 0
        self.total_pnl         = 0.0
        self.max_balance       = self.initial_balance
        self.tp1_hit           = False
        self.tp2_hit           = False
        # Anti-Martingale state
        self.consec_wins       = 0
        self.consec_losses     = 0
        self.risk_multiplier   = 1.0  # 1.0 = base, monte après wins
        # Buffer Sharpe incrémental
        self._ret_buf          = []
        self._trade_pnls       = []

    def _get_obs(self) -> np.ndarray:
        end   = self.current_step
        start = end - self.window
        data  = self.raw_df.iloc[start:end][self.FEATURE_COLS].values
        data  = np.nan_to_num(data, 0.0).clip(-10, 10).flatten().astype(np.float32)

        # 5 états compte
        dd = (self.max_balance - self.balance) / max(self.max_balance, 1)
        account = np.array([
            self.balance / self.initial_balance,
            float(self.position),
            self._unrealized_pnl(),
            float(np.clip(dd * 10, 0, 5)),
            float(self.risk_multiplier),  # État Anti-Martingale
        ], dtype=np.float32)
        return np.concatenate([data, account])

    def _unrealized_pnl(self) -> float:
        if self.position == 0 or self.entry_price == 0: return 0.0
        cp  = float(self.raw_df.iloc[self.current_step]["close"])
        pnl = (cp - self.entry_price) / self.entry_price if self.position == 1 \
              else (self.entry_price - cp) / self.entry_price
        return float(np.clip(pnl * 20.0, -5.0, 5.0))

    # ──────────────────────────────────────────────────────────────
    # REWARD — Valorise fréquence + qualité + anti-Martingale
    # ──────────────────────────────────────────────────────────────
    def _compute_reward(self, pnl: float, action: int) -> float:
        ret = pnl / self.initial_balance

        # Sharpe incrémental
        self._ret_buf.append(ret)
        if len(self._ret_buf) > 30: self._ret_buf.pop(0)
        if len(self._ret_buf) >= 5:
            mu  = np.mean(self._ret_buf)
            std = np.std(self._ret_buf) + 1e-10
            reward = mu / std * 8.0
        else:
            reward = ret * 80.0

        # Frais si nouveau trade
        if action != HOLD and self.position == 0:
            reward -= TRANSACTION_FEE * 80.0

        # Pénalité overtrade très légère (scalping = fréquence voulue)
        steps_since = self.current_step - self.last_trade_step
        if action != HOLD and steps_since < MIN_BARS_BETWEEN:
            reward -= OVERTRADE_PEN * 80.0

        # Pénalité drawdown exponentielle
        dd = (self.max_balance - self.balance) / max(self.max_balance, 1)
        if dd > 0.03:
            reward -= (np.exp(dd * 8.0) - 1.0)

        # Bonus si série gagnante (Anti-Martingale reward)
        if pnl > 0 and self.consec_wins >= 2:
            reward *= (1.0 + self.consec_wins * 0.05)

        # Bonus signal de qualité (signal_type > 0)
        sig_type = float(self.raw_df.iloc[self.current_step].get("signal_type", 0))
        if action != HOLD and sig_type > 0:
            reward += 0.05 * sig_type

        return float(reward)

    # ──────────────────────────────────────────────────────────────
    def _execute(self, action: int) -> float:
        cp  = float(self.raw_df.iloc[self.current_step]["close"])
        atr = float(self.raw_df.iloc[self.current_step].get("atr", cp * 0.003))
        pnl = 0.0

        if action == BUY:
            if self.position == 0:
                self.position = 1; self.entry_price = cp; self.entry_atr = atr
                self.tp1_hit = self.tp2_hit = False
                self.last_trade_step = self.current_step
            elif self.position == -1:
                pnl = self._close(cp)
                self.position = 1; self.entry_price = cp; self.entry_atr = atr
                self.tp1_hit = self.tp2_hit = False

        elif action == SELL:
            if self.position == 0:
                self.position = -1; self.entry_price = cp; self.entry_atr = atr
                self.tp1_hit = self.tp2_hit = False
                self.last_trade_step = self.current_step
            elif self.position == 1:
                pnl = self._close(cp)
                self.position = -1; self.entry_price = cp; self.entry_atr = atr
                self.tp1_hit = self.tp2_hit = False

        if self.position != 0:
            pnl += self._check_tp_sl(cp)
        return pnl

    def _close(self, price: float) -> float:
        if self.position == 0: return 0.0
        pnl_pct = (price - self.entry_price) / self.entry_price if self.position == 1 \
                  else (self.entry_price - price) / self.entry_price
        # Taille position adaptée à l'Anti-Martingale (base 1%)
        pos_size = 0.01 * self.risk_multiplier
        pnl = pnl_pct * self.balance * pos_size - TRANSACTION_FEE * self.balance

        self.balance   += pnl
        self.total_pnl += pnl
        self.total_trades += 1

        if pnl > 0:
            self.winning_trades += 1
            self.consec_wins    += 1
            self.consec_losses   = 0
            # Anti-Martingale : augmenter le multiplicateur
            self.risk_multiplier = min(1.0 + self.consec_wins * 0.20, 2.0)
        else:
            self.consec_losses  += 1
            self.consec_wins     = 0
            self.risk_multiplier = 1.0  # Reset

        self._trade_pnls.append(pnl)
        self.position = 0; self.entry_price = 0.0
        return pnl

    def _check_tp_sl(self, price: float) -> float:
        if self.position == 0: return 0.0
        sl_dist = self.entry_atr * 0.8 / self.entry_price if self.entry_atr > 0 else SL_PCT

        if self.position == 1:
            pnl_pct = (price - self.entry_price) / self.entry_price
            if pnl_pct <= -sl_dist:
                return self._close(price)
            if not self.tp1_hit and pnl_pct >= TP1_PCT:
                self.tp1_hit = True
                partial = TP1_PCT * self.balance * 0.005  # 50% de 1%
                self.balance += partial * (1 - TRANSACTION_FEE)
                return partial
            if self.tp1_hit and not self.tp2_hit and pnl_pct >= TP2_PCT:
                self.tp2_hit = True
                partial = (TP2_PCT - TP1_PCT) * self.balance * 0.003  # 30%
                self.balance += partial * (1 - TRANSACTION_FEE)
                return partial
            if self.tp2_hit and pnl_pct >= TP3_PCT:
                return self._close(price)
        else:
            pnl_pct = (self.entry_price - price) / self.entry_price
            if pnl_pct <= -sl_dist:
                return self._close(price)
            if not self.tp1_hit and pnl_pct >= TP1_PCT:
                self.tp1_hit = True
                partial = TP1_PCT * self.balance * 0.005
                self.balance += partial * (1 - TRANSACTION_FEE)
                return partial
            if self.tp1_hit and not self.tp2_hit and pnl_pct >= TP2_PCT:
                self.tp2_hit = True
                partial = (TP2_PCT - TP1_PCT) * self.balance * 0.003
                self.balance += partial * (1 - TRANSACTION_FEE)
                return partial
            if self.tp2_hit and pnl_pct >= TP3_PCT:
                return self._close(price)
        return 0.0

    # ──────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        max_s = len(self.raw_df) - self.window - 200
        if max_s > self.window + 40:
            self.current_step = self.np_random.integers(self.window + 40, max_s)
        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action)
        pnl    = self._execute(action)
        reward = self._compute_reward(pnl, action)
        self.current_step += 1
        if self.balance > self.max_balance:
            self.max_balance = self.balance

        done = False
        if self.current_step >= len(self.raw_df) - 1:
            done = True
            if self.position != 0:
                pnl += self._close(float(self.raw_df.iloc[-1]["close"]))
        if self.balance < self.initial_balance * 0.6:
            done = True; reward -= 15.0

        dd = (self.max_balance - self.balance) / max(self.max_balance, 1) * 100
        info = {
            "balance":      self.balance,
            "position":     self.position,
            "total_pnl":    self.total_pnl,
            "total_trades": self.total_trades,
            "win_rate":     self.win_rate * 100,
            "drawdown":     dd,
            "consec_wins":  self.consec_wins,
            "risk_mult":    self.risk_multiplier,
        }
        return self._get_obs(), reward, done, False, info

    def render(self):
        if self.render_mode == "human":
            cp = float(self.raw_df.iloc[self.current_step]["close"])
            print(f"Step={self.current_step} | Price={cp:.2f} | "
                  f"Pos={self.position:+d} | Bal={self.balance:.2f} | "
                  f"Trades={self.total_trades} | WStreak={self.consec_wins} | "
                  f"RiskMult={self.risk_multiplier:.1f}x")

    def close(self): pass

    @property
    def win_rate(self): return self.winning_trades / max(self.total_trades, 1)

    @property
    def trades_per_episode(self): return self.total_trades
