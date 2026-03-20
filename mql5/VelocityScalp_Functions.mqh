//+------------------------------------------------------------------+
//|  VelocityScalp_Functions.mqh — Version Scalping Agressif        |
//|  3 types de signaux + Money Management avancé                   |
//|  Objectif : 50 trades/jour                                      |
//+------------------------------------------------------------------+
#ifndef VELOCITY_SCALP_FUNCTIONS_MQH
#define VELOCITY_SCALP_FUNCTIONS_MQH

#include <Trade\Trade.mqh>
#include <Trade\PositionInfo.mqh>

//+------------------------------------------------------------------+
//|  CONSTANTES DES TYPES DE SIGNAUX                                  |
//+------------------------------------------------------------------+
#define SIGNAL_NONE        0
#define SIGNAL_TDI         1   // TDI Classic (RSI + MBB Mid crossover)
#define SIGNAL_MICRO_EMA   2   // EMA3/EMA8 micro-crossover rapide
#define SIGNAL_TDI_BOUNCE  3   // Rebond sur MBB Upper/Lower (TDI extreme)
#define SIGNAL_PRICE_ACTION 4  // Price action : pin bar ou engulfing
#define SIGNAL_PRE_CROSS   5   // Anticipation : RSI approche MBB Mid

#define DIR_LONG   1
#define DIR_SHORT -1
#define DIR_NONE   0

//+------------------------------------------------------------------+
//|  STRUCTURES                                                       |
//+------------------------------------------------------------------+

// Signal d'entrée généré par l'un des 3 types
struct TradeSignal {
    int      type;        // SIGNAL_TDI / SIGNAL_MICRO_EMA / SIGNAL_TDI_BOUNCE
    int      direction;   // DIR_LONG ou DIR_SHORT
    double   strength;    // Force du signal 0.0 à 1.0
    string   label;       // Description lisible
};

// Signal RL depuis Python
struct RLSignal {
    datetime timestamp;
    int      action;            // 0=HOLD, 1=BUY, 2=SELL
    double   confidence;
    double   sl_price;
    double   tp1_price;
    double   tp2_price;
    double   position_size_pct;
    int      regime;
    bool     valid;
};

// Export données vers Python
struct MarketData {
    datetime timestamp;
    double   open, high, low, close;
    long     volume;
    double   rsi, ema3, ema8, ema21, ema50;
    double   mbb_upper, mbb_mid, mbb_lower;
    double   vwap, vol_ratio, atr;
    double   cvd, adx;
    int      market_regime;
    int      last_signal_type;
};

// État Money Management avancé
struct MMState {
    // Risk de base et dynamique
    double   base_risk_pct;
    double   current_risk_pct;
    // Anti-Martingale
    int      consecutive_wins;
    int      consecutive_losses;
    double   win_multiplier;     // Augmente après wins
    // Pyramiding
    bool     pyramid_allowed;
    int      pyramid_count;
    double   pyramid_entry;
    // Kelly rolling
    double   kelly_fraction;
    // Statistiques rolling 20 trades
    double   pnl_history[50];
    int      pnl_idx;
    int      pnl_count;
    // Session stats
    int      trades_today;
    int      wins_today;
    int      losses_today;
    double   pnl_today;
    // Protection
    datetime pause_until;
    bool     daily_stop;
    datetime daily_stop_time;
};

//+------------------------------------------------------------------+
//|  VWAP JOURNALIER (incrémental si vwap_pv et vwap_vol passés)    |
//+------------------------------------------------------------------+
double CalculateVWAP(const string symbol, const ENUM_TIMEFRAMES tf)
{
    datetime day_start = StringToTime(TimeToString(TimeCurrent(), TIME_DATE) + " 00:00");
    MqlRates rates[];
    int bars = CopyRates(symbol, tf, day_start, TimeCurrent(), rates);
    if (bars <= 0) return 0.0;
    double pv = 0.0, vol = 0.0;
    for (int i = 0; i < bars; i++) {
        double tp = (rates[i].high + rates[i].low + rates[i].close) / 3.0;
        pv  += tp * rates[i].tick_volume;
        vol += rates[i].tick_volume;
    }
    return (vol > 0) ? pv / vol : 0.0;
}

//+------------------------------------------------------------------+
//|  VOLUME RATIO                                                     |
//+------------------------------------------------------------------+
double CalculateVolumeRatio(const string symbol, const ENUM_TIMEFRAMES tf,
                             int period = 14)
{
    long vols[];
    // Offset 1 = dernière bougie CLÔTURÉE (offset 0 = bougie encore en formation → volume quasi-zéro)
    if (CopyTickVolume(symbol, tf, 1, period + 1, vols) < period + 1) return 1.0;
    long cur = vols[0]; // vols[0] = bougie clôturée (shift 1)
    double sum = 0.0;
    for (int i = 1; i <= period; i++) sum += vols[i];
    double avg = sum / period;
    return (avg > 0) ? (double)cur / avg : 1.0;
}

//+------------------------------------------------------------------+
//|  RATIO CORPS DE BOUGIE                                            |
//+------------------------------------------------------------------+
double GetBodyRatio(const string symbol, const ENUM_TIMEFRAMES tf, int shift = 1)
{
    MqlRates r[];
    if (CopyRates(symbol, tf, shift, 1, r) < 1) return 0.0;
    double range = r[0].high - r[0].low;
    if (range == 0) return 0.0;
    return MathAbs(r[0].close - r[0].open) / range;
}

//+------------------------------------------------------------------+
//|  CVD APPROXIMÉ                                                    |
//+------------------------------------------------------------------+
double CalculateCVD(const string symbol, const ENUM_TIMEFRAMES tf, int bars = 10)
{
    MqlRates rates[];
    ArraySetAsSeries(rates, true);
    if (CopyRates(symbol, tf, 0, bars, rates) < bars) return 0.0;
    double cvd = 0.0;
    for (int i = 0; i < bars; i++) {
        double rng = rates[i].high - rates[i].low;
        if (rng == 0) continue;
        double buy  = (rates[i].close - rates[i].low)  / rng;
        double sell = (rates[i].high  - rates[i].close) / rng;
        cvd += (buy - sell) * rates[i].tick_volume;
    }
    return cvd;
}

//+------------------------------------------------------------------+
//|  ATR                                                              |
//+------------------------------------------------------------------+
double GetATR(int handle_atr)
{
    double buf[];
    ArraySetAsSeries(buf, true);
    if (CopyBuffer(handle_atr, 0, 1, 1, buf) < 1) return 0.0;
    return buf[0];
}

//+------------------------------------------------------------------+
//|  SESSIONS DE TRADING ÉTENDUES                                     |
//|  06h00 - 18h00 UTC (12h actives) — évite pause déjeuner 11h45-13h|
//+------------------------------------------------------------------+
bool IsInTradingSession()
{
    return true; // Trading 24h/24 — aucune restriction horaire
}

//+------------------------------------------------------------------+
//|  SPREAD NORMALISÉ                                                 |
//+------------------------------------------------------------------+
double GetNormalizedSpread(const string symbol)
{
    double ask = SymbolInfoDouble(symbol, SYMBOL_ASK);
    double bid = SymbolInfoDouble(symbol, SYMBOL_BID);
    double mid = (ask + bid) / 2.0;
    return (mid > 0) ? (ask - bid) / mid * 100.0 : 0.0;
}

//+------------------------------------------------------------------+
//|  PRICE ACTION — DÉTECTION DE PATTERNS                            |
//+------------------------------------------------------------------+

// Marteau haussier (hammer) sur barre shift
bool IsPinBarBull(const string symbol, const ENUM_TIMEFRAMES tf, int shift = 1)
{
    MqlRates r[];
    if (CopyRates(symbol, tf, shift, 1, r) < 1) return false;
    double range = r[0].high - r[0].low;
    if (range == 0.0) return false;
    double body       = MathAbs(r[0].close - r[0].open);
    double lower_wick = MathMin(r[0].open, r[0].close) - r[0].low;
    double upper_wick = r[0].high - MathMax(r[0].open, r[0].close);
    // Corps < 30% de la range, ombre basse > 60%, corps dans tiers supérieur
    return (body / range < 0.30 &&
            lower_wick / range > 0.60 &&
            upper_wick / range < 0.20);
}

// Étoile filante baissière (shooting star)
bool IsPinBarBear(const string symbol, const ENUM_TIMEFRAMES tf, int shift = 1)
{
    MqlRates r[];
    if (CopyRates(symbol, tf, shift, 1, r) < 1) return false;
    double range = r[0].high - r[0].low;
    if (range == 0.0) return false;
    double body       = MathAbs(r[0].close - r[0].open);
    double upper_wick = r[0].high - MathMax(r[0].open, r[0].close);
    double lower_wick = MathMin(r[0].open, r[0].close) - r[0].low;
    return (body / range < 0.30 &&
            upper_wick / range > 0.60 &&
            lower_wick / range < 0.20);
}

// Engulfing haussier : bar[1] baissière, bar[2] haussière qui l'englobe
bool IsEngulfingBull(const string symbol, const ENUM_TIMEFRAMES tf)
{
    MqlRates r[];
    if (CopyRates(symbol, tf, 1, 2, r) < 2) return false;
    // r[0] = barre la plus récente fermée, r[1] = barre d'avant
    bool prev_bear = (r[1].close < r[1].open);
    bool cur_bull  = (r[0].close > r[0].open);
    bool engulfs   = (r[0].open  <= r[1].close) && (r[0].close >= r[1].open);
    return (prev_bear && cur_bull && engulfs);
}

// Engulfing baissier
bool IsEngulfingBear(const string symbol, const ENUM_TIMEFRAMES tf)
{
    MqlRates r[];
    if (CopyRates(symbol, tf, 1, 2, r) < 2) return false;
    bool prev_bull = (r[1].close > r[1].open);
    bool cur_bear  = (r[0].close < r[0].open);
    bool engulfs   = (r[0].open  >= r[1].close) && (r[0].close <= r[1].open);
    return (prev_bull && cur_bear && engulfs);
}

//+------------------------------------------------------------------+
//|  MONEY MANAGEMENT — INITIALISATION                                |
//+------------------------------------------------------------------+
void InitMMState(MMState &mm, double base_risk_pct)
{
    mm.base_risk_pct      = base_risk_pct;
    mm.current_risk_pct   = base_risk_pct;
    mm.consecutive_wins   = 0;
    mm.consecutive_losses = 0;
    mm.win_multiplier     = 1.0;
    mm.pyramid_allowed    = false;
    mm.pyramid_count      = 0;
    mm.pyramid_entry      = 0.0;
    mm.kelly_fraction     = base_risk_pct / 100.0;
    mm.pnl_idx            = 0;
    mm.pnl_count          = 0;
    mm.trades_today       = 0;
    mm.wins_today         = 0;
    mm.losses_today       = 0;
    mm.pnl_today          = 0.0;
    mm.pause_until        = 0;
    mm.daily_stop         = false;
    ArrayInitialize(mm.pnl_history, 0.0);
}

//+------------------------------------------------------------------+
//|  MONEY MANAGEMENT — ANTI-MARTINGALE                              |
//|  Augmente la mise après les gains, resets après perte            |
//|  Principe : laisser courir les séries gagnantes                  |
//+------------------------------------------------------------------+
void UpdateMMAfterTrade(MMState &mm, double pnl_pct, double max_risk_pct)
{
    // Enregistrer dans l'historique
    mm.pnl_history[mm.pnl_idx % 50] = pnl_pct;
    mm.pnl_idx++;
    mm.pnl_count = MathMin(mm.pnl_count + 1, 50);
    mm.pnl_today += pnl_pct;

    if (pnl_pct > 0) {
        // GAIN → Anti-Martingale : augmenter la mise
        mm.consecutive_wins++;
        mm.consecutive_losses = 0;
        mm.wins_today++;

        // Augmenter progressivement : +20% par win consécutif, max 2x la base
        mm.win_multiplier = MathMin(1.0 + mm.consecutive_wins * 0.20, 2.0);
        mm.current_risk_pct = MathMin(mm.base_risk_pct * mm.win_multiplier, max_risk_pct);

        // Permettre le pyramiding après 2 wins consécutifs
        mm.pyramid_allowed = (mm.consecutive_wins >= 2);

    } else {
        // PERTE → Reset à la mise de base
        mm.consecutive_losses++;
        mm.consecutive_wins = 0;
        mm.win_multiplier   = 1.0;
        mm.current_risk_pct = mm.base_risk_pct;
        mm.pyramid_allowed  = false;
        mm.pyramid_count    = 0;
    }

    // Recalculer Kelly rolling sur les 20 derniers trades
    if (mm.pnl_count >= 10) {
        double sum_win = 0, sum_loss = 0;
        int n_win = 0, n_loss = 0;
        int n = MathMin(mm.pnl_count, 20);
        for (int i = 0; i < n; i++) {
            double p = mm.pnl_history[(mm.pnl_idx - 1 - i + 50) % 50];
            if (p > 0) { sum_win  += p; n_win++;  }
            else       { sum_loss += MathAbs(p); n_loss++; }
        }
        if (n_win > 0 && n_loss > 0) {
            double wr  = (double)n_win / (n_win + n_loss);
            double b   = (sum_win / n_win) / (sum_loss / n_loss);
            double k   = (wr * b - (1.0 - wr)) / b;
            // Quarter-Kelly conservateur
            mm.kelly_fraction = MathMax(0.002, MathMin(k / 4.0, max_risk_pct / 100.0));
        }
    }
}

//+------------------------------------------------------------------+
//|  CALCUL TAILLE DE LOT (Kelly-aware)                              |
//+------------------------------------------------------------------+
double CalculateLotSize(const string symbol, double risk_pct, double sl_pts)
{
    if (sl_pts <= 0) return 0.0;
    double balance   = AccountInfoDouble(ACCOUNT_BALANCE);
    double risk_amt  = balance * risk_pct / 100.0;
    double tick_val  = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_VALUE);
    double tick_size = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_SIZE);
    double point     = SymbolInfoDouble(symbol, SYMBOL_POINT);
    if (tick_size == 0 || tick_val == 0 || point == 0) return 0.0;
    double pip_val   = tick_val * point / tick_size;
    double lot       = risk_amt / (sl_pts * pip_val);
    double lot_step  = SymbolInfoDouble(symbol, SYMBOL_VOLUME_STEP);
    double lot_min   = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MIN);
    double lot_max   = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MAX);
    lot = MathFloor(lot / lot_step) * lot_step;
    return MathMax(lot_min, MathMin(lot_max, lot));
}

//+------------------------------------------------------------------+
//|  EXPORT CSV VERS PYTHON                                           |
//+------------------------------------------------------------------+
bool ExportDataCSV(const string filepath, const MarketData &d)
{
    int h = FileOpen(filepath, FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
    if (h == INVALID_HANDLE) return false;
    FileWrite(h, "timestamp","open","high","low","close","volume",
        "rsi","ema3","ema8","ema21","ema50",
        "mbb_upper","mbb_mid","mbb_lower",
        "vwap","vol_ratio","atr","cvd","adx",
        "market_regime","last_signal_type");
    FileWrite(h,
        TimeToString(d.timestamp, TIME_DATE|TIME_SECONDS),
        DoubleToString(d.open,   5), DoubleToString(d.high,  5),
        DoubleToString(d.low,    5), DoubleToString(d.close, 5),
        IntegerToString(d.volume),
        DoubleToString(d.rsi,       4),
        DoubleToString(d.ema3,      5), DoubleToString(d.ema8,  5),
        DoubleToString(d.ema21,     5), DoubleToString(d.ema50, 5),
        DoubleToString(d.mbb_upper, 4), DoubleToString(d.mbb_mid, 4),
        DoubleToString(d.mbb_lower, 4),
        DoubleToString(d.vwap,      5), DoubleToString(d.vol_ratio, 4),
        DoubleToString(d.atr,       5), DoubleToString(d.cvd,       2),
        DoubleToString(d.adx,       2),
        IntegerToString(d.market_regime),
        IntegerToString(d.last_signal_type));
    FileClose(h);
    return true;
}

//+------------------------------------------------------------------+
//|  LECTURE SIGNAL RL                                                |
//+------------------------------------------------------------------+
RLSignal ReadSignalCSV(const string filepath)
{
    RLSignal sig; sig.valid = false;
    if (!FileIsExist(filepath, FILE_COMMON)) return sig;
    int h = FileOpen(filepath, FILE_READ|FILE_CSV|FILE_ANSI|FILE_COMMON, ',');
    if (h == INVALID_HANDLE) return sig;
    for (int i = 0; i < 8; i++)
        if (!FileIsEnding(h)) FileReadString(h);
    if (!FileIsEnding(h)) {
        sig.timestamp        = StringToTime(FileReadString(h));
        sig.action           = (int)StringToInteger(FileReadString(h));
        sig.confidence       = StringToDouble(FileReadString(h));
        sig.sl_price         = StringToDouble(FileReadString(h));
        sig.tp1_price        = StringToDouble(FileReadString(h));
        sig.tp2_price        = StringToDouble(FileReadString(h));
        sig.position_size_pct= StringToDouble(FileReadString(h));
        sig.regime           = (int)StringToInteger(FileReadString(h));
        sig.valid            = true;
    }
    FileClose(h);
    return sig;
}

//+------------------------------------------------------------------+
//|  UTILITAIRES                                                      |
//+------------------------------------------------------------------+
int CountOpenPositions(const string symbol, long magic) {
    int c = 0;
    for (int i = 0; i < PositionsTotal(); i++) {
        if (PositionGetTicket(i) == 0) continue;
        if (PositionGetString(POSITION_SYMBOL) == symbol &&
            PositionGetInteger(POSITION_MAGIC)  == magic) c++;
    }
    return c;
}

bool ClosePartialPosition(CTrade &trade, ulong ticket, double vol) {
    if (!PositionSelectByTicket(ticket)) return false;
    double min = SymbolInfoDouble(PositionGetString(POSITION_SYMBOL), SYMBOL_VOLUME_MIN);
    vol = MathMin(vol, PositionGetDouble(POSITION_VOLUME));
    if (vol < min) return trade.PositionClose(ticket);
    return trade.PositionClosePartial(ticket, vol);
}

bool IsSignalRecent(datetime ts, int max_age = 70) {
    return (TimeCurrent() - ts) <= max_age;
}

void LogInfo(const string msg) {
    PrintFormat("[VS-AGG][INFO][%s] %s", TimeToString(TimeCurrent(), TIME_SECONDS), msg);
}
void LogWarning(const string msg) {
    PrintFormat("[VS-AGG][WARN][%s] %s", TimeToString(TimeCurrent(), TIME_SECONDS), msg);
}
void LogError(const string msg) {
    PrintFormat("[VS-AGG][ERR ][%s] %s", TimeToString(TimeCurrent(), TIME_SECONDS), msg);
}

#endif
