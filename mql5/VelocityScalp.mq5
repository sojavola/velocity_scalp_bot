//+------------------------------------------------------------------+
//|  VelocityScalp.mq5 — Version Scalping Agressif 50 trades/jour   |
//|  3 Types de signaux : TDI Classic, Micro-EMA, TDI Bounce        |
//|  Money Management : Anti-Martingale + Pyramiding + Kelly        |
//|  TDI conservé comme filtre principal                             |
//+------------------------------------------------------------------+
#property copyright "VelocityScalp Aggressive"
#property version   "4.10"
#property strict

#include "VelocityScalp_Functions.mqh"
#include <Trade\Trade.mqh>

//+------------------------------------------------------------------+
//|  PARAMÈTRES                                                       |
//+------------------------------------------------------------------+

// --- Money Management ---
input double InpBaseRisk        = 0.5;   // % risque de base par trade
input double InpMaxRisk         = 2.0;   // % risque maximum absolu
input double InpMaxTradesDay    = 50;    // Max trades par jour
input double InpMaxDailyLoss    = 5.0;   // % perte journalière max
input int    InpMaxConsecLoss   = 5;     // Pertes consécutives → pause
input int    InpPauseMinutes    = 30;    // Durée pause (minutes)
input bool   InpAntiMartingale  = true;  // Activer anti-martingale
input bool   InpPyramiding      = true;  // Activer pyramiding

// --- TP/SL Micro (scalping) ---
input double InpTP1Pct          = 0.25;  // TP1 : +0.25%
input double InpTP2Pct          = 0.50;  // TP2 : +0.50%
input double InpTP3Pct          = 0.90;  // TP3 : +0.90% (runner)
input double InpSLPct           = 0.18;  // SL  : -0.18%
input double InpSLAtrMult       = 0.8;   // SL  = 0.8 × ATR (si ATR dispo)
// Répartition fermeture : 50% / 30% / 20%
input double InpTP1ClosePct     = 0.50;
input double InpTP2ClosePct     = 0.30;
// les 20% restants vont au TP3

// --- Indicateurs ---
input int    InpRSIPeriod       = 13;
input int    InpBBPeriod        = 34;
input double InpBBDeviation     = 1.6185;
input int    InpEMA3Period      = 3;     // Ultra-rapide
input int    InpEMA8Period      = 8;     // Rapide
input int    InpEMA21Period     = 21;    // Moyen
input int    InpEMA50Period     = 50;    // Lent
input int    InpATRPeriod       = 10;    // ATR court pour scalp

// --- Filtres signaux (agressif — seuils bas pour max trades) ---
// Signal A — TDI Classic
input double InpTDI_VolMin      = 0.7;   // Volume ratio min (était 1.2)
input double InpTDI_BodyMin     = 0.25;  // Corps bougie min (était 0.50)
// Signal B — Micro EMA (très permissif)
input double InpMEMA_VolMin     = 0.6;   // Volume ratio min (était 1.1)
input double InpMEMA_BodyMin    = 0.15;  // Corps bougie min (était 0.35)
// Signal C — TDI Bounce (rebond extrême)
input double InpBNC_VolMin      = 0.8;   // Volume ratio min (était 1.3)
input double InpBNC_RSIOverSold = 35.0;  // RSI sous ce niveau → bounce long
input double InpBNC_RSIOverBought=65.0;  // RSI au-dessus → bounce short
// Filtre spread commun
input double InpMaxSpreadPct    = 0.20;  // Spread max toléré (était 0.08)

// --- Agent RL ---
input bool   InpUseRL             = false;
input double InpRLConfMin         = 0.58;  // Seuil plus bas pour + de trades
input int    InpRLTimeoutSec      = 70;
// TDI Classic : RL obligatoire | Micro EMA : optionnel | TDI Bounce : obligatoire
input bool   InpRLMandatoryTDI    = true;
input bool   InpRLMandatoryBounce = true;

// --- Signaux avancés ---
input bool   InpUsePreCross     = false; // Pre-Cross désactivé : trop de faux signaux sur M1
input double InpPreCrossZone    = 2.5;   // Zone d'anticipation (pts RSI)
input bool   InpUsePriceAction  = true;  // Signaux Price Action (pin bar / engulfing)
input double InpPyramidMinPct   = 0.30;  // Profit min pour pyramider (+%)
input bool   InpEMASlopeFilter  = false; // Filtrer par pente EMA3 (désactivé pour + de trades)

// --- Fichiers ---
input string InpDataFile        = "data\\data.csv";
input string InpSignalFile      = "data\\signal.csv";

// --- Divers ---
input long   InpMagicNumber     = 20250319;
input bool   InpShowDashboard   = true;
input bool   InpVerboseLog      = false;
input int    InpMinBarsBetween  = 2;     // Min bougies entre 2 trades

//+------------------------------------------------------------------+
//|  VARIABLES GLOBALES                                               |
//+------------------------------------------------------------------+
CTrade g_trade;

// Handles indicateurs M1
int g_h_rsi, g_h_ema3, g_h_ema8, g_h_ema21, g_h_ema50, g_h_atr, g_h_adx;
int g_h_atr_slow;  // ATR lent (50) pour détection de régime
// Handles indicateurs M5 (contexte directionnel — TDI institutionnel)
int g_h_rsi_m5;    // RSI(13) sur M5 → biais directionnel slow

// Cache indicateurs (bougie fermée)
double g_rsi_cur, g_rsi_prev;
double g_mbb_upper, g_mbb_mid_cur, g_mbb_mid_prev, g_mbb_lower;
// ─── Contexte M5 (filtre de biais directionnel) ──────────────────────
// Règle : trader LONG seulement si RSI M5 > MBBMid M5 (et inversement)
// Évite d'entrer LONG quand la tendance M5 est baissière
double g_rsi_m5;        // RSI(13) M5 — bougie fermée
double g_mbb_mid_m5;    // MBBMid(34) M5 — biais de direction
int    g_bias;          // 1=BULL, -1=BEAR, 0=NEUTRE (pas de trade)
double g_ema3, g_ema8, g_ema21, g_ema50;
double g_ema3_prev, g_ema8_prev;
double g_ema3_slope, g_ema8_slope;
double g_rsi_slope, g_rsi_slope_prev;   // Pente RSI actuelle et précédente
double g_rsi_accel;                     // Accélération RSI = d²RSI/dt² (edge clé)
double g_atr, g_atr_slow;              // ATR rapide(10) et lent(50) pour régime
double g_vwap, g_vol_ratio, g_body_ratio, g_cvd, g_adx_val;
double g_mbb_width, g_mbb_width_prev;  // Largeur MBB — squeeze = compression → explosion
// Régime de marché : 0=ranging, 1=trending bull, -1=trending bear, 2=volatile
int    g_regime        = 0;
int    g_consec_dir    = 0;
int    g_last_dir      = 0;
// Fraîcheur du croisement EMA3/EMA8 (barres depuis le dernier crossover)
int    g_ema_cross_bar = -999; // barre du dernier crossover
bool   g_ema_cross_was_bull = false;

// Money Management
MMState g_mm;

// Contrôle temporel
datetime g_last_bar      = 0;
datetime g_last_day      = 0;
int      g_last_trade_bar= 0;
int      g_bar_count     = 0;

// Gestion TP partiels (3 niveaux)
struct PartialPos {
    ulong  ticket;
    bool   tp1_hit, tp2_hit;
    double init_vol;
    double entry_price;
    int    signal_type;
    // ─── Niveaux ATR (prix absolus) ──────────────────────────────────
    double tp1_price;   // Prix TP1 = entry ± ATR×1.5  (fermer 50%)
    double tp2_price;   // Prix TP2 = entry ± ATR×2.8  (fermer 30%)
    double tp3_price;   // Prix TP3 = entry ± ATR×4.5  (runner — TP broker)
    int    entry_bar;   // Barre d'entrée (pour minimum hold)
};
PartialPos g_parts[];
int g_last_signal_type = SIGNAL_NONE; // Dernier signal exécuté (pour dashboard)

//+------------------------------------------------------------------+
//|  GUI — DASHBOARD MODERNE (objets graphiques MT5)                 |
//+------------------------------------------------------------------+
#define DP      "VS_"    // Préfixe tous les objets
#define DB_X    10
#define DB_Y    28
#define DB_W    252
#define LH      15

#define C_BG    C'16,18,32'
#define C_HDR   C'22,26,50'
#define C_SEC   C'28,32,58'
#define C_BORD  C'55,65,105'
#define C_WHITE clrWhite
#define C_MUTED C'128,138,175'
#define C_GREEN C'45,210,100'
#define C_RED   C'215,60,68'
#define C_YELO  C'250,200,48'
#define C_BLUE  C'88,150,255'
#define C_ORNG  C'250,148,45'

void _Rect(string id, int x, int y, int w, int h, color bg, color bord=clrNONE)
{
    string n = DP+id;
    if (ObjectFind(0,n)<0) ObjectCreate(0,n,OBJ_RECTANGLE_LABEL,0,0,0);
    ObjectSetInteger(0,n,OBJPROP_XDISTANCE,  x);
    ObjectSetInteger(0,n,OBJPROP_YDISTANCE,  y);
    ObjectSetInteger(0,n,OBJPROP_XSIZE,      w);
    ObjectSetInteger(0,n,OBJPROP_YSIZE,      h);
    ObjectSetInteger(0,n,OBJPROP_BGCOLOR,    bg);
    ObjectSetInteger(0,n,OBJPROP_BORDER_TYPE,BORDER_FLAT);
    ObjectSetInteger(0,n,OBJPROP_COLOR,      bord==clrNONE?bg:bord);
    ObjectSetInteger(0,n,OBJPROP_WIDTH,      bord==clrNONE?0:1);
    ObjectSetInteger(0,n,OBJPROP_BACK,       true);
    ObjectSetInteger(0,n,OBJPROP_SELECTABLE, false);
    ObjectSetInteger(0,n,OBJPROP_CORNER,     CORNER_LEFT_UPPER);
}

void _Label(string id, int x, int y, string txt, color clr, int fs=8, string font="Consolas")
{
    string n = DP+id;
    if (ObjectFind(0,n)<0) ObjectCreate(0,n,OBJ_LABEL,0,0,0);
    ObjectSetInteger(0,n,OBJPROP_XDISTANCE, x);
    ObjectSetInteger(0,n,OBJPROP_YDISTANCE, y);
    ObjectSetString (0,n,OBJPROP_TEXT,      txt);
    ObjectSetInteger(0,n,OBJPROP_COLOR,     clr);
    ObjectSetInteger(0,n,OBJPROP_FONTSIZE,  fs);
    ObjectSetString (0,n,OBJPROP_FONT,      font);
    ObjectSetInteger(0,n,OBJPROP_BACK,      false);
    ObjectSetInteger(0,n,OBJPROP_SELECTABLE,false);
    ObjectSetInteger(0,n,OBJPROP_CORNER,    CORNER_LEFT_UPPER);
}

void DashboardDelete() { ObjectsDeleteAll(0,DP); Comment(""); }

//+------------------------------------------------------------------+
//|  INIT                                                             |
//+------------------------------------------------------------------+
int OnInit()
{
    LogInfo("=== VelocityScalp AGGRESSIVE v4.1 — 5 signaux + anticipation pré-croisement ===");

    g_trade.SetExpertMagicNumber(InpMagicNumber);
    g_trade.SetDeviationInPoints(40);
    g_trade.SetTypeFilling(ORDER_FILLING_FOK);
    g_trade.LogLevel(LOG_LEVEL_NO);

    g_h_rsi  = iRSI(_Symbol, PERIOD_M1, InpRSIPeriod, PRICE_CLOSE);
    g_h_ema3 = iMA (_Symbol, PERIOD_M1, InpEMA3Period,  0, MODE_EMA, PRICE_CLOSE);
    g_h_ema8 = iMA (_Symbol, PERIOD_M1, InpEMA8Period,  0, MODE_EMA, PRICE_CLOSE);
    g_h_ema21= iMA (_Symbol, PERIOD_M1, InpEMA21Period, 0, MODE_EMA, PRICE_CLOSE);
    g_h_ema50= iMA (_Symbol, PERIOD_M1, InpEMA50Period, 0, MODE_EMA, PRICE_CLOSE);
    g_h_atr      = iATR(_Symbol, PERIOD_M1, InpATRPeriod);
    g_h_atr_slow = iATR(_Symbol, PERIOD_M1, 50);
    g_h_adx      = iADX(_Symbol, PERIOD_M1, 14);
    // ─── RSI M5 pour le filtre de biais directionnel ──────────────────
    g_h_rsi_m5   = iRSI(_Symbol, PERIOD_M5, InpRSIPeriod, PRICE_CLOSE);

    if (g_h_rsi == INVALID_HANDLE || g_h_ema3 == INVALID_HANDLE ||
        g_h_ema8 == INVALID_HANDLE || g_h_ema21 == INVALID_HANDLE ||
        g_h_ema50 == INVALID_HANDLE || g_h_atr == INVALID_HANDLE ||
        g_h_rsi_m5 == INVALID_HANDLE) {
        LogError("Handles indicateurs invalides");
        return INIT_FAILED;
    }

    InitMMState(g_mm, InpBaseRisk);

    LogInfo(StringFormat(
        "Config — Base risk=%.1f%% Max risk=%.1f%% Max trades=%d "
        "TP1=%.2f%% TP2=%.2f%% TP3=%.2f%% SL=%.2f%%",
        InpBaseRisk, InpMaxRisk, (int)InpMaxTradesDay,
        InpTP1Pct, InpTP2Pct, InpTP3Pct, InpSLPct));

    return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//|  DEINIT                                                           |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
    IndicatorRelease(g_h_rsi);  IndicatorRelease(g_h_ema3);
    IndicatorRelease(g_h_ema8); IndicatorRelease(g_h_ema21);
    IndicatorRelease(g_h_ema50);IndicatorRelease(g_h_atr);
    IndicatorRelease(g_h_rsi_m5);
    IndicatorRelease(g_h_atr_slow); IndicatorRelease(g_h_adx);
    DashboardDelete();
}

//+------------------------------------------------------------------+
//|  TICK PRINCIPAL                                                   |
//+------------------------------------------------------------------+
void OnTick()
{
    datetime cur_bar = iTime(_Symbol, PERIOD_M1, 0);

    if (cur_bar != g_last_bar) {
        g_last_bar = cur_bar;
        g_bar_count++;
        CheckDailyReset();
        if (!UpdateIndicators()) return;
        ExportToCSV();
        if (CheckRiskManagement() && IsInTradingSession()
            && GetNormalizedSpread(_Symbol) <= InpMaxSpreadPct
            && (g_bar_count - g_last_trade_bar) >= InpMinBarsBetween)
        {
            ScanAllSignals();
        }
        if (InpShowDashboard) UpdateDashboard();
    }
    // ─── Chaque tick : TP partiels + SL dynamique ─────────────────────
    // ManagePartialTP DOIT tourner à chaque tick — si TP1 est touché intra-bougie
    // et qu'on attend la bougie suivante, le prix peut inverser avant qu'on le gère
    ManagePartialTP();
    CheckDynamicSL();
}

//+------------------------------------------------------------------+
//|  MISE À JOUR DES INDICATEURS                                      |
//+------------------------------------------------------------------+
bool UpdateIndicators()
{
    double rsi_b[], ema3_b[], ema8_b[], ema21_b[], ema50_b[], atr_b[], atr_slow_b[], adx_b[];
    ArraySetAsSeries(rsi_b,     true); ArraySetAsSeries(ema3_b,     true);
    ArraySetAsSeries(ema8_b,    true); ArraySetAsSeries(ema21_b,    true);
    ArraySetAsSeries(ema50_b,   true); ArraySetAsSeries(atr_b,      true);
    ArraySetAsSeries(atr_slow_b,true); ArraySetAsSeries(adx_b,      true);

    // RSI sur 3 barres pour accélération (d²RSI/dt²)
    if (CopyBuffer(g_h_rsi,      0,1,3,rsi_b)      < 3) return false;
    if (CopyBuffer(g_h_ema3,     0,1,2,ema3_b)      < 2) return false;
    if (CopyBuffer(g_h_ema8,     0,1,2,ema8_b)      < 2) return false;
    if (CopyBuffer(g_h_ema21,    0,1,1,ema21_b)     < 1) return false;
    if (CopyBuffer(g_h_ema50,    0,1,1,ema50_b)     < 1) return false;
    if (CopyBuffer(g_h_atr,      0,1,1,atr_b)       < 1) return false;
    if (CopyBuffer(g_h_atr_slow, 0,1,1,atr_slow_b)  < 1) return false;
    if (CopyBuffer(g_h_adx,      0,1,1,adx_b)       < 1) return false;

    g_rsi_cur      = rsi_b[0]; g_rsi_prev = rsi_b[1];
    g_ema3         = ema3_b[0]; g_ema3_prev = ema3_b[1];
    g_ema8         = ema8_b[0]; g_ema8_prev = ema8_b[1];
    g_ema3_slope   = g_ema3 - g_ema3_prev;
    g_ema8_slope   = g_ema8 - g_ema8_prev;

    // Détecter crossover EMA3/EMA8 — fraîcheur du signal
    bool cross_up   = (g_ema3_prev <= g_ema8_prev) && (g_ema3 > g_ema8);
    bool cross_down = (g_ema3_prev >= g_ema8_prev) && (g_ema3 < g_ema8);
    if (cross_up || cross_down) {
        g_ema_cross_bar      = g_bar_count;
        g_ema_cross_was_bull = cross_up;
    }
    g_ema21        = ema21_b[0]; g_ema50 = ema50_b[0];
    g_adx_val      = adx_b[0];
    g_atr          = atr_b[0];
    g_atr_slow     = atr_slow_b[0];

    // ─── RSI slope + accélération ───────────────────────────────────
    double slope_cur  = rsi_b[0] - rsi_b[1];   // pente barre -1 → -0
    double slope_prev = rsi_b[1] - rsi_b[2];   // pente barre -2 → -1
    g_rsi_slope_prev  = slope_prev;
    g_rsi_slope       = slope_cur;
    g_rsi_accel       = slope_cur - slope_prev; // positif = RSI accélère à la hausse

    // ─── MBB + squeeze ──────────────────────────────────────────────
    g_mbb_width_prev = g_mbb_width;
    CalculateMBB();
    g_mbb_width = g_mbb_upper - g_mbb_lower;   // > 0, petit = compression = squeeze

    // ─── Régime de marché ────────────────────────────────────────────
    // ATR rapide vs ATR lent → mesure l'expansion de volatilité
    double atr_ratio = (g_atr_slow > 0) ? g_atr / g_atr_slow : 1.0;
    bool   trending  = (g_adx_val > 22.0);
    bool   volatile_ = (atr_ratio > 1.35);     // Volatilité en expansion
    bool   ranging   = (atr_ratio < 0.80 && g_adx_val < 20.0);

    if (volatile_)                          g_regime =  2;  // Volatile → méfiance
    else if (trending && g_ema3 > g_ema8)   g_regime =  1;  // Trend Bull
    else if (trending && g_ema3 < g_ema8)   g_regime = -1;  // Trend Bear
    else if (ranging)                       g_regime =  0;  // Range → mean reversion
    else                                    g_regime =  0;

    g_vwap      = CalculateVWAP(_Symbol, PERIOD_M1);
    g_vol_ratio = CalculateVolumeRatio(_Symbol, PERIOD_M1, 14);
    g_body_ratio= GetBodyRatio(_Symbol, PERIOD_M1, 1);
    g_cvd       = CalculateCVD(_Symbol, PERIOD_M1, 10);

    // ─── BIAIS DIRECTIONNEL M5 ────────────────────────────────────────
    // RSI(13) M5 vs sa MBBMid(34) → détermine si le contexte supporte LONG ou SHORT
    // C'est le filtre anti-contre-tendance le plus fiable sur TDI
    UpdateBiasM5();

    return true;
}

//+------------------------------------------------------------------+
//|  BIAIS DIRECTIONNEL M5 — Filtre contextuel anti-bruit            |
//|  Principe : ne LONG que si le RSI M5 est au-dessus de sa MBBMid  |
//|             ne SHORT que si le RSI M5 est sous sa MBBMid         |
//|  La zone ±3pts autour de MBBMid = pas de trade (neutre)          |
//+------------------------------------------------------------------+
void UpdateBiasM5()
{
    double rsi_m5_buf[];
    ArraySetAsSeries(rsi_m5_buf, true);
    // Besoin de InpBBPeriod+1 barres M5 pour calculer MBBMid M5
    if (CopyBuffer(g_h_rsi_m5, 0, 1, InpBBPeriod + 2, rsi_m5_buf) < InpBBPeriod) {
        g_rsi_m5     = 50.0;
        g_mbb_mid_m5 = 50.0;
        g_bias       = 0;
        return;
    }
    g_rsi_m5 = rsi_m5_buf[0];

    // Calculer MBBMid M5 = SMA(RSI M5, 34)
    double sum = 0.0;
    for (int i = 0; i < InpBBPeriod; i++) sum += rsi_m5_buf[i];
    g_mbb_mid_m5 = sum / InpBBPeriod;

    // Zone neutre ±3 pts = pas de trade (TDI oscille naturellement dans cette zone)
    double gap = g_rsi_m5 - g_mbb_mid_m5;
    if      (gap >  3.0) g_bias =  1;   // BULL : RSI M5 nettement au-dessus
    else if (gap < -3.0) g_bias = -1;   // BEAR : RSI M5 nettement en dessous
    else                 g_bias =  0;   // NEUTRE : ne pas trader
}

//+------------------------------------------------------------------+
//|  MBB (Bollinger sur RSI)                                          |
//+------------------------------------------------------------------+
void CalculateMBB()
{
    double rsi_s[];
    ArraySetAsSeries(rsi_s, true);
    if (CopyBuffer(g_h_rsi, 0, 1, InpBBPeriod + 2, rsi_s) < InpBBPeriod) {
        g_mbb_mid_cur = g_mbb_mid_prev = 50.0;
        g_mbb_upper = 70.0; g_mbb_lower = 30.0;
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < InpBBPeriod; i++) sum += rsi_s[i];
    g_mbb_mid_cur = sum / InpBBPeriod;
    sum = 0.0;
    for (int i = 1; i <= InpBBPeriod; i++) sum += rsi_s[i];
    g_mbb_mid_prev = sum / InpBBPeriod;
    double var = 0.0;
    for (int i = 0; i < InpBBPeriod; i++) var += MathPow(rsi_s[i] - g_mbb_mid_cur, 2);
    double std = MathSqrt(var / InpBBPeriod);
    g_mbb_upper = MathMin(g_mbb_mid_cur + InpBBDeviation * std, 100.0);
    g_mbb_lower = MathMax(g_mbb_mid_cur - InpBBDeviation * std, 0.0);
}

//+------------------------------------------------------------------+
//|  SCANNER LES 3 TYPES DE SIGNAUX                                   |
//+------------------------------------------------------------------+
void ScanAllSignals()
{
    // Une seule position à la fois (on peut pyramider si déjà en position)
    bool in_position = (CountOpenPositions(_Symbol, InpMagicNumber) > 0);

    // --- Pyramiding si autorisé ---
    if (in_position && InpPyramiding && g_mm.pyramid_allowed
        && g_mm.pyramid_count == 0) {
        CheckPyramiding();
        return;
    }
    if (in_position) return;

    // ─── FILTRE BIAIS M5 (anti-contre-tendance institutionnel) ──────
    // Ne trader que dans la direction du RSI M5 — élimine ~40% des mauvaises entrées
    // g_bias=0 (neutre) = RSI M5 trop proche de MBBMid = pas de position
    if (g_bias == 0) {
        if (InpVerboseLog) LogInfo(StringFormat("Biais M5 NEUTRE (RSI_M5=%.1f MBBMid_M5=%.1f) — skip",
            g_rsi_m5, g_mbb_mid_m5));
        return;
    }

    // ─── Filtre direction persistante ───────────────────────────────
    if (g_consec_dir >=  3) {
        LogWarning(StringFormat("Direction filter: %d longs consécutifs → skip LONG", g_consec_dir));
    }
    if (g_consec_dir <= -3) {
        LogWarning(StringFormat("Direction filter: %d shorts consécutifs → skip SHORT", MathAbs(g_consec_dir)));
    }

    // --- Scanner tous les signaux, garder le plus fort ---
    TradeSignal candidates[5];
    int n = 0;

    candidates[n] = CheckSignalTDI();          if (candidates[n].type != SIGNAL_NONE) n++;
    candidates[n] = CheckSignalMicroEMA();     if (candidates[n].type != SIGNAL_NONE) n++;
    candidates[n] = CheckSignalTDIBounce();    if (candidates[n].type != SIGNAL_NONE) n++;
    if (InpUsePreCross) {
        candidates[n] = CheckSignalPreCross(); if (candidates[n].type != SIGNAL_NONE) n++;
    }
    if (InpUsePriceAction) {
        candidates[n] = CheckSignalPriceAction(); if (candidates[n].type != SIGNAL_NONE) n++;
    }

    if (n == 0) return;

    // Sélectionner le signal avec la plus grande strength
    int   best_i  = 0;
    double best_s = candidates[0].strength;
    for (int i = 1; i < n; i++) {
        if (candidates[i].strength > best_s) { best_s = candidates[i].strength; best_i = i; }
    }

    TradeSignal sig = candidates[best_i];

    // ─── Qualité minimum absolue ──────────────────────────────────
    // Seuil relevé à 0.72 : moins de trades = moins de spread payé = meilleur résultat net
    // Sur M1, chaque trade coûte ~0.02-0.05% de spread → signaux faibles = perte garantie
    if (sig.strength < 0.72) {
        if (InpVerboseLog) LogInfo(StringFormat("Signal rejeté force=%.2f < 0.72", sig.strength));
        return;
    }

    // Bloquer si filtre direction actif
    if (sig.direction == DIR_LONG  && g_consec_dir >=  3) return;
    if (sig.direction == DIR_SHORT && g_consec_dir <= -3) return;

    if (InpVerboseLog) LogInfo(StringFormat("Signal [%d/%d] regime=%d consec=%d : %s",
        best_i+1, n, g_regime, g_consec_dir, sig.label));
    ProcessSignal(sig);
}

//+------------------------------------------------------------------+
//|  SIGNAL A — TDI CLASSIC + REGIME AWARE                          |
//|  RSI croise MBBMid — booste par accélération RSI et régime      |
//+------------------------------------------------------------------+
TradeSignal CheckSignalTDI()
{
    TradeSignal sig;
    sig.type     = SIGNAL_NONE;
    sig.strength = 0.0;

    // Éviter le régime volatile — trop de faux signaux
    if (g_regime == 2) return sig;

    bool l_cross = (g_rsi_prev < g_mbb_mid_prev) && (g_rsi_cur >= g_mbb_mid_cur);
    bool l_zone  = (g_rsi_cur >= 42.0 && g_rsi_cur <= 75.0);
    // Accélération RSI positive = momentum confirmé (edge institutionnel)
    bool l_accel = (g_rsi_accel >= 0.0);

    if (l_cross && l_zone && l_accel && g_bias >= 0) {  // g_bias>=0 : pas en contexte BEAR M5
        sig.type      = SIGNAL_TDI;
        sig.direction = DIR_LONG;
        sig.strength  = 0.78
            + (g_ema3 > g_ema8            ? 0.07 : 0.0)
            + (g_cvd  > 0                 ? 0.06 : 0.0)
            + (g_rsi_accel > 0.3          ? 0.06 : 0.0)  // Forte accélération
            + (g_mbb_width > g_mbb_width_prev ? 0.05 : 0.0)  // MBB en expansion
            + (g_regime == 1              ? 0.05 : 0.0);  // Bonus si trend bull
        sig.label = StringFormat("TDI LONG RSI=%.1f accel=%+.2f regime=%d",
                       g_rsi_cur, g_rsi_accel, g_regime);
        return sig;
    }

    bool s_cross = (g_rsi_prev > g_mbb_mid_prev) && (g_rsi_cur <= g_mbb_mid_cur);
    bool s_zone  = (g_rsi_cur >= 25.0 && g_rsi_cur <= 58.0);
    bool s_accel = (g_rsi_accel <= 0.0);

    if (s_cross && s_zone && s_accel && g_bias <= 0) {  // g_bias<=0 : pas en contexte BULL M5
        sig.type      = SIGNAL_TDI;
        sig.direction = DIR_SHORT;
        sig.strength  = 0.78
            + (g_ema3 < g_ema8            ? 0.07 : 0.0)
            + (g_cvd  < 0                 ? 0.06 : 0.0)
            + (g_rsi_accel < -0.3         ? 0.06 : 0.0)
            + (g_mbb_width > g_mbb_width_prev ? 0.05 : 0.0)
            + (g_regime == -1             ? 0.05 : 0.0);
        sig.label = StringFormat("TDI SHORT RSI=%.1f accel=%+.2f regime=%d",
                       g_rsi_cur, g_rsi_accel, g_regime);
        return sig;
    }

    return sig;
}

//+------------------------------------------------------------------+
//|  SIGNAL B — MICRO EMA MOMENTUM + ACCELERATION FILTER            |
//|  EMA3 vs EMA8 + RSI momentum + accélération RSI comme gate      |
//|  L'accélération filtre les entrées dans les tendances mortes     |
//+------------------------------------------------------------------+
TradeSignal CheckSignalMicroEMA()
{
    TradeSignal sig;
    sig.type = SIGNAL_NONE;

    double accel_min = (g_regime == 2) ? 0.5 : 0.0;

    // ─── Fraîcheur crossover : max 4 barres depuis EMA3/EMA8 crossover ──
    // Entrer tôt = meilleur prix, meilleur R/R
    // Entrer tard = milieu du move = risque de retournement
    int bars_since_cross = g_bar_count - g_ema_cross_bar;
    bool cross_fresh_bull = (bars_since_cross <= 4) && g_ema_cross_was_bull;
    bool cross_fresh_bear = (bars_since_cross <= 4) && !g_ema_cross_was_bull;

    // LONG : EMA3 > EMA8 + momentum + crossover récent
    bool l_pos    = (g_ema3 > g_ema8);
    bool l_mom    = (g_rsi_slope > 0.0);
    bool l_acc    = (g_rsi_accel >= accel_min);
    bool l_rsi    = (g_rsi_cur >= 32.0 && g_rsi_cur <= 68.0); // Zone plus étroite = évite extrêmes
    bool l_regime = (g_regime != -1);
    // Ne pas entrer si RSI déjà trop haut — move potentiellement épuisé
    bool l_fresh  = cross_fresh_bull || (bars_since_cross <= 2); // Récent ou TRÈS récent
    // Filtre contre-tendance : le prix doit être au-dessus de EMA21
    double close1 = iClose(_Symbol, PERIOD_M1, 1);
    bool l_trend  = (close1 > g_ema21);

    if (l_pos && l_mom && l_acc && l_rsi && l_regime && l_fresh && l_trend) {
        sig.type      = SIGNAL_MICRO_EMA;
        sig.direction = DIR_LONG;
        sig.strength  = 0.65
            + (cross_fresh_bull     ? 0.08 : 0.0)  // Crossover récent = bonus
            + (g_rsi_accel  > 0.3   ? 0.08 : 0.0)
            + (g_cvd > 0            ? 0.06 : 0.0)
            + (g_regime == 1        ? 0.06 : 0.0)
            + (close1 > g_vwap && g_vwap > 0 ? 0.05 : 0.0); // Au-dessus VWAP = bull
        sig.label = StringFormat("MEMA LONG cross+%d RSI=%.1f accel=%+.2f",
                       bars_since_cross, g_rsi_cur, g_rsi_accel);
        return sig;
    }

    // SHORT : EMA3 < EMA8 + momentum baissier + crossover récent
    bool s_pos    = (g_ema3 < g_ema8);
    bool s_mom    = (g_rsi_slope < 0.0);
    bool s_acc    = (g_rsi_accel <= -accel_min);
    bool s_rsi    = (g_rsi_cur >= 32.0 && g_rsi_cur <= 68.0);
    bool s_regime = (g_regime != 1);
    bool s_fresh  = cross_fresh_bear || (bars_since_cross <= 2);
    bool s_trend  = (close1 < g_ema21);  // Prix sous EMA21 = contexte baissier

    if (s_pos && s_mom && s_acc && s_rsi && s_regime && s_fresh && s_trend) {
        sig.type      = SIGNAL_MICRO_EMA;
        sig.direction = DIR_SHORT;
        sig.strength  = 0.65
            + (cross_fresh_bear      ? 0.08 : 0.0)
            + (g_rsi_accel  < -0.3   ? 0.08 : 0.0)
            + (g_cvd < 0             ? 0.06 : 0.0)
            + (g_regime == -1        ? 0.06 : 0.0)
            + (close1 < g_vwap && g_vwap > 0 ? 0.05 : 0.0);
        sig.label = StringFormat("MEMA SHORT cross+%d RSI=%.1f accel=%+.2f",
                       bars_since_cross, g_rsi_cur, g_rsi_accel);
        return sig;
    }

    return sig;
}

//+------------------------------------------------------------------+
//|  SIGNAL C — TDI BOUNCE + MBB SQUEEZE DETECTION                  |
//|  Squeeze (MBB compressé) → expansion = rebond haute probabilité  |
//+------------------------------------------------------------------+
TradeSignal CheckSignalTDIBounce()
{
    TradeSignal sig;
    sig.type = SIGNAL_NONE;

    // Détection squeeze : MBB était compressé, maintenant s'élargit
    bool squeeze_release = (g_mbb_width_prev > 0 &&
                            g_mbb_width > g_mbb_width_prev * 1.05);

    // LONG : RSI touche/dépasse MBBLower et rebondit
    bool l_touch   = (g_rsi_prev <= g_mbb_lower + 1.5);
    bool l_rebound = (g_rsi_cur  >  g_rsi_prev);
    bool l_accel   = (g_rsi_accel > 0.0); // RSI accélère vers le haut

    if (l_touch && l_rebound && l_accel) {
        sig.type      = SIGNAL_TDI_BOUNCE;
        sig.direction = DIR_LONG;
        sig.strength  = 0.72
            + (squeeze_release  ? 0.12 : 0.0)  // Bonus squeeze = forte expansion
            + (g_cvd > 0        ? 0.10 : 0.0)
            + (g_rsi_accel > 0.5? 0.08 : 0.0); // Accélération forte
        sig.label = StringFormat("BOUNCE LONG RSI=%.1f MBBLow=%.1f squeeze=%s",
                       g_rsi_cur, g_mbb_lower, squeeze_release?"OUI":"NON");
        return sig;
    }

    // SHORT : RSI touche MBBUpper et redescend
    bool s_touch   = (g_rsi_prev >= g_mbb_upper - 1.5);
    bool s_rebound = (g_rsi_cur  <  g_rsi_prev);
    bool s_accel   = (g_rsi_accel < 0.0);

    if (s_touch && s_rebound && s_accel) {
        sig.type      = SIGNAL_TDI_BOUNCE;
        sig.direction = DIR_SHORT;
        sig.strength  = 0.72
            + (squeeze_release   ? 0.12 : 0.0)
            + (g_cvd < 0         ? 0.10 : 0.0)
            + (g_rsi_accel < -0.5? 0.08 : 0.0);
        sig.label = StringFormat("BOUNCE SHORT RSI=%.1f MBBUp=%.1f squeeze=%s",
                       g_rsi_cur, g_mbb_upper, squeeze_release?"OUI":"NON");
        return sig;
    }

    return sig;
}

//+------------------------------------------------------------------+
//|  SIGNAL D — PRÉ-CROISEMENT AVEC ACCÉLÉRATION CONFIRMÉE          |
//|  RSI approche MBBMid + accélère = croisement imminent            |
//+------------------------------------------------------------------+
TradeSignal CheckSignalPreCross()
{
    TradeSignal sig;
    sig.type     = SIGNAL_NONE;
    sig.strength = 0.0;

    if (!InpUsePreCross) return sig;
    if (g_regime == 2)   return sig;  // Trop volatile pour anticiper

    double dist_l = g_mbb_mid_cur - g_rsi_cur;   // RSI sous Mid
    double dist_s = g_rsi_cur - g_mbb_mid_cur;    // RSI au-dessus Mid

    // LONG : RSI monte vers MBBMid + accélère
    bool l_ok = (dist_l > 0.0 && dist_l <= InpPreCrossZone)
             && (g_rsi_slope > 0.1)
             && (g_rsi_accel >= 0.0)              // Accélération nulle ou positive
             && (g_rsi_cur >= 38.0 && g_rsi_cur <= 56.0);

    if (l_ok) {
        sig.type      = SIGNAL_PRE_CROSS;
        sig.direction = DIR_LONG;
        sig.strength  = 0.60
            + (g_rsi_accel > 0.2  ? 0.10 : 0.0)
            + (g_cvd > 0          ? 0.07 : 0.0)
            + (g_ema3 > g_ema8    ? 0.06 : 0.0)
            + MathMin(g_rsi_slope * 0.04, 0.08);
        sig.label = StringFormat("PRE-X LONG RSI=%.1f Δ=%.1f accel=%+.2f",
                       g_rsi_cur, dist_l, g_rsi_accel);
        return sig;
    }

    // SHORT : RSI descend vers MBBMid + accélère
    bool s_ok = (dist_s > 0.0 && dist_s <= InpPreCrossZone)
             && (g_rsi_slope < -0.1)
             && (g_rsi_accel <= 0.0)
             && (g_rsi_cur >= 44.0 && g_rsi_cur <= 62.0);

    if (s_ok) {
        sig.type      = SIGNAL_PRE_CROSS;
        sig.direction = DIR_SHORT;
        sig.strength  = 0.60
            + (g_rsi_accel < -0.2 ? 0.10 : 0.0)
            + (g_cvd < 0          ? 0.07 : 0.0)
            + (g_ema3 < g_ema8    ? 0.06 : 0.0)
            + MathMin(MathAbs(g_rsi_slope) * 0.04, 0.08);
        sig.label = StringFormat("PRE-X SHORT RSI=%.1f Δ=%.1f accel=%+.2f",
                       g_rsi_cur, dist_s, g_rsi_accel);
        return sig;
    }

    return sig;
}

//+------------------------------------------------------------------+
//|  SIGNAL E — PRICE ACTION (pin bar + engulfing)                   |
//|  Détecte les patterns de retournement candidats                  |
//+------------------------------------------------------------------+
TradeSignal CheckSignalPriceAction()
{
    TradeSignal sig;
    sig.type = SIGNAL_NONE;
    sig.strength = 0.0;

    if (!InpUsePriceAction) return sig;

    bool vol_ok = (g_vol_ratio >= InpMEMA_VolMin);

    // LONG — Hammer ou Engulfing Bull
    bool hammer    = IsPinBarBull(_Symbol, PERIOD_M1, 1);
    bool engulf_l  = IsEngulfingBull(_Symbol, PERIOD_M1);
    bool l_confirm = (g_rsi_cur > 35.0 && g_rsi_cur < 65.0)   // RSI zone neutre
                  && (g_ema3 > g_ema50 * 0.9985)               // Pas en crash
                  && (g_rsi_slope >= 0.0);                     // RSI ne descend pas

    if ((hammer || engulf_l) && l_confirm && vol_ok) {
        sig.type      = SIGNAL_PRICE_ACTION;
        sig.direction = DIR_LONG;
        sig.strength  = (engulf_l ? 0.72 : 0.66)
                      + (g_cvd > 0 ? 0.08 : 0.0)
                      + (g_ema3 > g_ema8 ? 0.05 : 0.0);
        sig.label     = StringFormat("PA LONG %s RSI=%.1f EMA3slope=%.4f",
                            engulf_l ? "ENGULF" : "HAMMER",
                            g_rsi_cur, g_ema3_slope);
        return sig;
    }

    // SHORT — Shooting Star ou Engulfing Bear
    bool star      = IsPinBarBear(_Symbol, PERIOD_M1, 1);
    bool engulf_s  = IsEngulfingBear(_Symbol, PERIOD_M1);
    bool s_confirm = (g_rsi_cur > 35.0 && g_rsi_cur < 65.0)
                  && (g_ema3 < g_ema50 * 1.0015)
                  && (g_rsi_slope <= 0.0);

    if ((star || engulf_s) && s_confirm && vol_ok) {
        sig.type      = SIGNAL_PRICE_ACTION;
        sig.direction = DIR_SHORT;
        sig.strength  = (engulf_s ? 0.72 : 0.66)
                      + (g_cvd < 0 ? 0.08 : 0.0)
                      + (g_ema3 < g_ema8 ? 0.05 : 0.0);
        sig.label     = StringFormat("PA SHORT %s RSI=%.1f EMA3slope=%.4f",
                            engulf_s ? "ENGULF" : "STAR",
                            g_rsi_cur, g_ema3_slope);
        return sig;
    }

    return sig;
}

//+------------------------------------------------------------------+
//|  TRAITEMENT D'UN SIGNAL (validation RL + ouverture)              |
//+------------------------------------------------------------------+
void ProcessSignal(TradeSignal &sig)
{
    g_last_signal_type = sig.type; // Tracker pour le dashboard
    // Vérifier RL selon le type de signal
    if (InpUseRL) {
        bool rl_mandatory = (sig.type == SIGNAL_TDI          && InpRLMandatoryTDI) ||
                            (sig.type == SIGNAL_TDI_BOUNCE    && InpRLMandatoryBounce);
        // Pre-Cross, Micro EMA et Price Action = RL optionnel (fallback si timeout)

        bool rl_ok = ValidateWithRL(sig.direction == DIR_LONG ? 1 : 2,
                                     sig.type, rl_mandatory);
        if (!rl_ok) return;
    }

    double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
    double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);

    if (sig.direction == DIR_LONG)
        OpenPosition(ORDER_TYPE_BUY,  ask, sig.type, sig.strength);
    else
        OpenPosition(ORDER_TYPE_SELL, bid, sig.type, sig.strength);
}

//+------------------------------------------------------------------+
//|  VALIDATION RL                                                    |
//+------------------------------------------------------------------+
bool ValidateWithRL(int classical_dir, int sig_type, bool mandatory)
{
    RLSignal rl = ReadSignalCSV(InpSignalFile);

    if (!rl.valid || !IsSignalRecent(rl.timestamp, InpRLTimeoutSec)) {
        if (mandatory) {
            LogWarning("RL requis mais signal absent/expiré — trade annulé");
            return false;
        }
        return true; // Fallback autorisé pour Micro EMA
    }

    if (rl.confidence < InpRLConfMin) {
        if (mandatory) return false;
        return true; // Confiance faible mais signal non obligatoire
    }

    bool agree = (rl.action == classical_dir);
    if (InpVerboseLog)
        LogInfo(StringFormat("RL conf=%.0f%% action=%s accord=%s",
            rl.confidence*100,
            rl.action==1?"BUY":rl.action==2?"SELL":"HOLD",
            agree?"OUI":"NON"));

    return agree;
}

//+------------------------------------------------------------------+
//|  OUVERTURE DE POSITION                                            |
//+------------------------------------------------------------------+
void OpenPosition(ENUM_ORDER_TYPE type, double price,
                   int sig_type, double strength)
{
    // ─── SL / TP — R/R minimum 1.8:1 ────────────────────────────────
    // SL serré = 0.8×ATR | TP large = 1.5×ATR  → R/R = 1.875
    // Avant : TP1=1.0×ATR vs SL=1.2×ATR = R/R 0.83 → perte assurée à 50% winrate
    double atr_use   = (g_atr > 0) ? g_atr : price * InpSLPct / 100.0;
    double sl_dist   = atr_use * 0.8;
    sl_dist          = MathMax(sl_dist, price * 0.0005); // Plancher 0.05%

    double tp1_dist  = atr_use * 1.5;   // R/R TP1 = 1.875:1
    double tp2_dist  = atr_use * 2.8;   // R/R TP2 = 3.5:1
    double tp3_dist  = atr_use * 4.5;   // R/R TP3 = 5.6:1  (runner)

    // ─── Vérification R/R minimum après spread ───────────────────────
    double spread_pts = (SymbolInfoDouble(_Symbol, SYMBOL_ASK)
                       - SymbolInfoDouble(_Symbol, SYMBOL_BID));
    double net_tp1    = tp1_dist - spread_pts;
    if (net_tp1 <= sl_dist * 0.8) {   // TP net doit valoir > 0.8× le SL
        LogWarning(StringFormat("R/R KO : netTP1=%.5f <= 0.8×SL=%.5f",
            net_tp1, sl_dist));
        return;
    }

    double sl, tp1, tp2, tp3;
    if (type == ORDER_TYPE_BUY) {
        sl  = price - sl_dist;
        tp1 = price + tp1_dist;
        tp2 = price + tp2_dist;
        tp3 = price + tp3_dist;
    } else {
        sl  = price + sl_dist;
        tp1 = price - tp1_dist;
        tp2 = price - tp2_dist;
        tp3 = price - tp3_dist;
    }

    // Taille de position — Anti-Martingale + Kelly
    double risk_pct = InpAntiMartingale
        ? g_mm.current_risk_pct
        : InpBaseRisk;

    // Bonus de taille si signal fort
    if (strength >= 0.90) risk_pct = MathMin(risk_pct * 1.25, InpMaxRisk);

    double sl_pts = MathAbs(price - sl) / SymbolInfoDouble(_Symbol, SYMBOL_POINT);
    double lot    = CalculateLotSize(_Symbol, risk_pct, sl_pts);
    if (lot <= 0) { LogError("Lot invalide"); return; }

    string type_str[] = {"NONE", "TDI", "MEMA", "BOUNCE"};
    string comment = StringFormat("VS_%s_%s_str%.0f",
        type_str[MathMin(sig_type, 3)],
        type == ORDER_TYPE_BUY ? "L" : "S",
        strength * 100);

    // TP broker = TP3 (runner) — les fermetures partielles TP1/TP2 sont gérées
    // par ManagePartialTP() basé sur les prix ATR stockés dans g_parts
    bool ok = (type == ORDER_TYPE_BUY)
        ? g_trade.Buy (lot, _Symbol, price, sl, tp3, comment)
        : g_trade.Sell(lot, _Symbol, price, sl, tp3, comment);

    if (!ok) {
        LogError(StringFormat("OrderSend échoué %d : %s",
            g_trade.ResultRetcode(), g_trade.ResultComment()));
        return;
    }

    ulong ticket = g_trade.ResultOrder();

    LogInfo(StringFormat("#%d %s %s | lot=%.3f risk=%.2f%% | "
        "SL=%.5f TP1=%.5f TP2=%.5f TP3(broker)=%.5f | trades=%d",
        ticket, comment,
        type == ORDER_TYPE_BUY ? "LONG" : "SHORT",
        lot, risk_pct, sl, tp1, tp2, tp3,
        g_mm.trades_today + 1));

    // Enregistrer pour TP partiels
    int idx = ArraySize(g_parts);
    ArrayResize(g_parts, idx + 1);
    g_parts[idx].ticket      = ticket;
    g_parts[idx].tp1_hit     = false;
    g_parts[idx].tp2_hit     = false;
    g_parts[idx].init_vol    = lot;
    g_parts[idx].entry_price = price;
    g_parts[idx].signal_type = sig_type;
    g_parts[idx].tp1_price   = tp1;   // prix ATR×1.5
    g_parts[idx].tp2_price   = tp2;   // prix ATR×2.8
    g_parts[idx].tp3_price   = tp3;   // prix ATR×4.5 (TP broker)
    g_parts[idx].entry_bar   = g_bar_count;

    g_mm.trades_today++;
    g_last_trade_bar = g_bar_count;
}

//+------------------------------------------------------------------+
//|  PYRAMIDING — Ajouter à une position gagnante                    |
//|  Déclenché après 2 wins consécutifs si position +0.1%            |
//+------------------------------------------------------------------+
void CheckPyramiding()
{
    for (int i = 0; i < PositionsTotal(); i++) {
        ulong ticket = PositionGetTicket(i);
        if (ticket == 0) continue;
        if (PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
        if (PositionGetInteger(POSITION_MAGIC)  != InpMagicNumber) continue;

        double open_p = PositionGetDouble(POSITION_PRICE_OPEN);
        double cur_p  = PositionGetDouble(POSITION_PRICE_CURRENT);
        ENUM_POSITION_TYPE pt = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);

        double pnl_pct = (pt == POSITION_TYPE_BUY)
            ? (cur_p - open_p) / open_p * 100.0
            : (open_p - cur_p) / open_p * 100.0;

        // Pyramider si position déjà +InpPyramidMinPct% (défaut 0.30%) + momentum aligné
        bool momentum_ok = (pt == POSITION_TYPE_BUY)
            ? (g_ema3_slope > 0.0 && g_rsi_slope > 0.0)
            : (g_ema3_slope < 0.0 && g_rsi_slope < 0.0);
        if (pnl_pct >= InpPyramidMinPct && momentum_ok) {
            double add_risk = g_mm.base_risk_pct * 0.5; // Moitié de la mise de base
            double sl_pts   = open_p * InpSLPct / 100.0 / SymbolInfoDouble(_Symbol, SYMBOL_POINT);
            double add_lot  = CalculateLotSize(_Symbol, add_risk, sl_pts);

            if (add_lot <= 0) return;

            bool ok = (pt == POSITION_TYPE_BUY)
                ? g_trade.Buy (add_lot, _Symbol, 0, 0, 0, "VS_PYRAMID")
                : g_trade.Sell(add_lot, _Symbol, 0, 0, 0, "VS_PYRAMID");

            if (ok) {
                g_mm.pyramid_count++;
                g_mm.pyramid_allowed = false; // 1 seul pyramiding par série
                g_mm.trades_today++;
                LogInfo(StringFormat("PYRAMIDING +%.3f lots à %.5f (PnL=+%.2f%%)",
                    add_lot, cur_p, pnl_pct));
            }
        }
    }
}

//+------------------------------------------------------------------+
//|  GESTION TP PARTIELS 3 NIVEAUX (50% / 30% / 20%)                |
//+------------------------------------------------------------------+
void ManagePartialTP()
{
    for (int i = ArraySize(g_parts) - 1; i >= 0; i--) {
        ulong ticket = g_parts[i].ticket;
        if (!PositionSelectByTicket(ticket)) {
            ArrayRemove(g_parts, i, 1);
            continue;
        }

        double open_p = PositionGetDouble(POSITION_PRICE_OPEN);
        double cur_p  = PositionGetDouble(POSITION_PRICE_CURRENT);
        ENUM_POSITION_TYPE pt = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
        bool   is_long = (pt == POSITION_TYPE_BUY);

        double lot_step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

        // ─── Comparaisons de prix ATR (cohérent avec OpenPosition) ───────
        // Ancienne méthode : pnl_pct >= 0.25% → TP1 jamais atteint car broker
        //   TP ferme tout à ATR×1.5 (~0.10% sur forex) avant pnl_pct = 0.25%
        // Nouvelle méthode : comparer le prix actuel aux niveaux ATR stockés
        bool tp1_reached = is_long ? (cur_p >= g_parts[i].tp1_price)
                                   : (cur_p <= g_parts[i].tp1_price);
        bool tp2_reached = is_long ? (cur_p >= g_parts[i].tp2_price)
                                   : (cur_p <= g_parts[i].tp2_price);

        // TP1 : fermer 50% dès que prix atteint ATR×1.5
        if (!g_parts[i].tp1_hit && tp1_reached) {
            double v = MathFloor(g_parts[i].init_vol * InpTP1ClosePct / lot_step) * lot_step;
            if (ClosePartialPosition(g_trade, ticket, v)) {
                g_parts[i].tp1_hit = true;
                // SL → breakeven (entry price)
                g_trade.PositionModify(ticket, open_p, g_parts[i].tp3_price);
                LogInfo(StringFormat("TP1 ATR×1.5 prix=%.5f — 50%% fermé, SL→breakeven", g_parts[i].tp1_price));
            }
        }
        // TP2 : fermer 30% dès que prix atteint ATR×2.8
        else if (g_parts[i].tp1_hit && !g_parts[i].tp2_hit && tp2_reached) {
            double v = MathFloor(g_parts[i].init_vol * InpTP2ClosePct / lot_step) * lot_step;
            if (ClosePartialPosition(g_trade, ticket, v)) {
                g_parts[i].tp2_hit = true;
                // Trailing SL → TP1 (déjà en profit garanti)
                g_trade.PositionModify(ticket, g_parts[i].tp1_price, g_parts[i].tp3_price);
                LogInfo(StringFormat("TP2 ATR×2.8 prix=%.5f — 30%% fermé, SL→TP1", g_parts[i].tp2_price));
            }
        }
        // TP3 est géré directement par le broker (TP fixé à tp3 dans OpenPosition)
    }
}

//+------------------------------------------------------------------+
//|  SL DYNAMIQUE (intra-bougie)                                     |
//+------------------------------------------------------------------+
void CheckDynamicSL()
{
    for (int i = PositionsTotal() - 1; i >= 0; i--) {
        ulong ticket = PositionGetTicket(i);
        if (ticket == 0) continue;
        if (PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
        if (PositionGetInteger(POSITION_MAGIC)  != InpMagicNumber) continue;

        ENUM_POSITION_TYPE pt = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
        double profit = PositionGetDouble(POSITION_PROFIT);

        // ─── Trouver l'entrée dans g_parts pour minimum hold ──────────
        int entry_bar = 0;
        for (int j = 0; j < ArraySize(g_parts); j++) {
            if (g_parts[j].ticket == ticket) { entry_bar = g_parts[j].entry_bar; break; }
        }
        int bars_held = g_bar_count - entry_bar;

        // Ne pas sortir avant 3 barres — évite les faux retournements sur M1
        if (bars_held < 3) continue;

        // ─── RÈGLE CRITIQUE : ne fermer dynamiquement QUE si profitable ─
        // Les positions perdantes sont gérées par le SL broker (ATR×0.8)
        // Le SL dynamique sert à PROTÉGER les gains, pas à couper les pertes
        if (profit <= 0) continue;

        // ─── Retournement FORT requis : EMA ET RSI simultanément ──────
        // Sur M1, EMA3/EMA8 flippe très souvent → exige les deux conditions
        bool close_it = false;
        string reason = "";

        if (pt == POSITION_TYPE_BUY) {
            // Retournement baissier fort : EMA3 sous EMA8 + RSI accélère à la baisse
            bool ema_rev = (g_ema3 < g_ema8) && (g_ema3_slope < 0.0);
            bool rsi_rev = (g_rsi_cur < g_mbb_mid_cur) && (g_rsi_accel < -0.3);
            if (ema_rev && rsi_rev) { close_it=true; reason="LONG-REV EMA+RSI"; }
        } else {
            // Retournement haussier fort : EMA3 sur EMA8 + RSI accélère à la hausse
            bool ema_rev = (g_ema3 > g_ema8) && (g_ema3_slope > 0.0);
            bool rsi_rev = (g_rsi_cur > g_mbb_mid_cur) && (g_rsi_accel > 0.3);
            if (ema_rev && rsi_rev) { close_it=true; reason="SHORT-REV EMA+RSI"; }
        }

        if (close_it) {
            if (g_trade.PositionClose(ticket)) {
                LogInfo(StringFormat("SL dyn [%s] PnL=+%.2f (profit protégé)", reason, profit));
                double pnl_pct = profit / AccountInfoDouble(ACCOUNT_BALANCE) * 100.0;
                UpdateMMAfterTrade(g_mm, pnl_pct, InpMaxRisk);
            }
        }
    }
}

//+------------------------------------------------------------------+
//|  RISK MANAGEMENT                                                  |
//+------------------------------------------------------------------+
bool CheckRiskManagement()
{
    if (g_mm.daily_stop) return false;
    if (TimeCurrent() < g_mm.pause_until) return false;
    if (g_mm.trades_today >= (int)InpMaxTradesDay) return false;

    double daily_pnl = AccountInfoDouble(ACCOUNT_EQUITY) / AccountInfoDouble(ACCOUNT_BALANCE) * 100.0 - 100.0;
    if (daily_pnl < -InpMaxDailyLoss) {
        g_mm.daily_stop = true;
        LogWarning(StringFormat("Perte journalière %.2f%% — STOP", MathAbs(daily_pnl)));
        return false;
    }

    // Pause après N pertes consécutives
    if (g_mm.consecutive_losses >= InpMaxConsecLoss) {
        g_mm.pause_until = TimeCurrent() + InpPauseMinutes * 60;
        g_mm.consecutive_losses = 0;
        LogWarning(StringFormat("Pause %d min après %d pertes consécutives",
            InpPauseMinutes, InpMaxConsecLoss));
        return false;
    }

    return true;
}

//+------------------------------------------------------------------+
//|  EXPORT CSV                                                       |
//+------------------------------------------------------------------+
void ExportToCSV()
{
    MarketData md;
    md.timestamp        = iTime(_Symbol, PERIOD_M1, 1);
    md.open             = iOpen (_Symbol, PERIOD_M1, 1);
    md.high             = iHigh (_Symbol, PERIOD_M1, 1);
    md.low              = iLow  (_Symbol, PERIOD_M1, 1);
    md.close            = iClose(_Symbol, PERIOD_M1, 1);
    md.volume           = iVolume(_Symbol, PERIOD_M1, 1);
    md.rsi              = g_rsi_cur;
    md.ema3             = g_ema3; md.ema8 = g_ema8;
    md.ema21            = g_ema21;md.ema50= g_ema50;
    md.mbb_upper        = g_mbb_upper; md.mbb_mid= g_mbb_mid_cur;
    md.mbb_lower        = g_mbb_lower;
    md.vwap             = g_vwap; md.vol_ratio= g_vol_ratio;
    md.atr              = g_atr;  md.cvd      = g_cvd;
    md.adx              = g_adx_val;
    md.market_regime    = (g_adx_val > 20) ? (md.close > g_ema50 ? 1 : 2) : 0;
    // Encoder l'anticipation pré-croisement dans last_signal_type si actif
    double dist = g_mbb_mid_cur - g_rsi_cur;
    if (MathAbs(dist) < InpPreCrossZone && MathAbs(g_rsi_slope) > 0.3)
        md.last_signal_type = SIGNAL_PRE_CROSS;
    else
        md.last_signal_type = 0;
    ExportDataCSV(InpDataFile, md);
}

//+------------------------------------------------------------------+
//|  RESET JOURNALIER                                                 |
//+------------------------------------------------------------------+
void CheckDailyReset()
{
    MqlDateTime dt;
    TimeToStruct(TimeCurrent(), dt);
    datetime today = StringToTime(StringFormat("%04d.%02d.%02d 00:00", dt.year, dt.mon, dt.day));
    if (today != g_last_day) {
        g_last_day            = today;
        g_mm.trades_today     = 0;
        g_mm.wins_today       = 0;
        g_mm.losses_today     = 0;
        g_mm.pnl_today        = 0.0;
        g_mm.daily_stop       = false;
        g_mm.pyramid_count    = 0;
        LogInfo("Reset journalier MM");
    }
}

//+------------------------------------------------------------------+
//|  DASHBOARD                                                        |
//+------------------------------------------------------------------+
void UpdateDashboard()
{
    if (!InpShowDashboard) return;
    Comment(""); // Effacer l'ancien texte

    double balance  = AccountInfoDouble(ACCOUNT_BALANCE);
    double equity   = AccountInfoDouble(ACCOUNT_EQUITY);
    string currency = AccountInfoString(ACCOUNT_CURRENCY);
    double spread   = GetNormalizedSpread(_Symbol);
    double dist_mid = g_mbb_mid_cur - g_rsi_cur;

    // ─── Status ───────────────────────────
    color  st_col; string st_txt;
    if      (g_mm.daily_stop)                  { st_col=C_RED;  st_txt="STOP JOUR"; }
    else if (TimeCurrent() < g_mm.pause_until) { st_col=C_ORNG; st_txt="PAUSE";     }
    else                                        { st_col=C_GREEN;st_txt="ACTIF 24h"; }

    // ─── EMA alignment ────────────────────
    bool ema_bull = (g_ema3>g_ema8)&&(g_ema8>g_ema21)&&(g_ema21>g_ema50);
    bool ema_bear = (g_ema3<g_ema8)&&(g_ema8<g_ema21)&&(g_ema21<g_ema50);
    string ema_txt = ema_bull ? "BULL ↑↑↑↑" : ema_bear ? "BEAR ↓↓↓↓" : "NEUTRE ~";
    color  ema_col = ema_bull ? C_GREEN : ema_bear ? C_RED : C_YELO;

    // ─── MM Mode ──────────────────────────
    string mm_txt; color mm_col;
    if (g_mm.consecutive_wins >= 2)
        { mm_txt=StringFormat("AntiMart x%.1f",g_mm.win_multiplier); mm_col=C_ORNG; }
    else
        { mm_txt="Base Risk"; mm_col=C_BLUE; }

    color pnl_col = g_mm.pnl_today >= 0 ? C_GREEN : C_RED;
    color rsi_col = g_rsi_cur>62 ? C_RED : g_rsi_cur<38 ? C_GREEN : C_WHITE;
    color spd_col = spread<0.07 ? C_GREEN : spread<0.14 ? C_YELO : C_RED;
    color vol_col = g_vol_ratio>=1.0 ? C_GREEN : g_vol_ratio>=0.7 ? C_YELO : C_RED;

    int x=DB_X, y=DB_Y, w=DB_W, sy=DB_Y;

    // ═══ FOND PRINCIPAL ═══════════════════
    _Rect("bg",    x,   sy,   w,   320, C_BG,  C_BORD);

    // ═══ HEADER ═══════════════════════════
    _Rect("hdr",   x+1, sy+1, w-2, 22,  C_HDR);
    _Label("h_dot",  x+8,  sy+6, "●",             st_col, 11);
    _Label("h_name", x+22, sy+6, "VelocityScalp", C_WHITE,  9, "Arial Bold");
    _Label("h_ver",  x+132,sy+6, "v4.1",          C_MUTED,  8);
    _Label("h_stat", x+160,sy+6, st_txt,           st_col,  8);
    sy += 24;

    // ═══ PERFORMANCE ══════════════════════
    _Rect("s_prf",  x+1, sy, w-2, 13, C_SEC);
    _Label("h_prf", x+6, sy+2, "PERFORMANCE", C_MUTED, 7, "Arial Bold");
    sy += 14;
    _Label("p_tr",  x+6,   sy, StringFormat("Trades  %d / %d",
           g_mm.trades_today,(int)InpMaxTradesDay), C_WHITE, 8);
    _Label("p_wl",  x+150, sy, StringFormat("W:%d  L:%d",
           g_mm.wins_today,g_mm.losses_today),
           g_mm.wins_today>=g_mm.losses_today?C_GREEN:C_RED, 8);
    sy += LH;
    _Label("p_pnl", x+6,   sy, StringFormat("PnL     %+.2f%%",g_mm.pnl_today), pnl_col, 8);
    _Label("p_bal", x+150, sy, StringFormat("%.0f %s",balance,currency),        C_MUTED, 8);
    sy += LH+3;

    // ═══ SIGNAUX ══════════════════════════
    _Rect("s_sig",  x+1, sy, w-2, 13, C_SEC);
    _Label("h_sig", x+6,   sy+2, "SIGNAUX",  C_MUTED, 7, "Arial Bold");
    _Label("h_sic", x+178, sy+2, "ACTIF",    C_MUTED, 7, "Arial Bold");
    sy += 14;
    string snames[5] = {"TDI Classic","MicroEMA  ","Bounce    ","Pre-Cross ","PriceAct  "};
    int    sids[5]   = {SIGNAL_TDI,SIGNAL_MICRO_EMA,SIGNAL_TDI_BOUNCE,
                        SIGNAL_PRE_CROSS,SIGNAL_PRICE_ACTION};
    color  scols[5]  = {C_BLUE,C_GREEN,C_ORNG,C_YELO,C_WHITE};
    for (int i=0; i<5; i++) {
        bool act = (g_last_signal_type==sids[i]);
        _Label("sn"+IntegerToString(i), x+6,   sy, snames[i], act?C_WHITE:C_MUTED, 8);
        _Label("sd"+IntegerToString(i), x+180, sy, act?"●":"○", act?scols[i]:C_MUTED, 10);
        sy += LH;
    }
    sy += 3;

    // ═══ MONEY MANAGEMENT ═════════════════
    _Rect("s_mm",  x+1, sy, w-2, 13, C_SEC);
    _Label("h_mm", x+6, sy+2, "MONEY MANAGEMENT", C_MUTED, 7, "Arial Bold");
    sy += 14;
    _Label("mm_m", x+6,   sy, StringFormat("Mode    %s",mm_txt),          mm_col, 8);
    sy += LH;
    _Label("mm_r", x+6,   sy, StringFormat("Risk    %.2f%%",g_mm.current_risk_pct), C_WHITE, 8);
    _Label("mm_k", x+145, sy, StringFormat("K:%.1f%%",g_mm.kelly_fraction*100),     C_BLUE,  8);
    sy += LH;
    int streak = MathMax(g_mm.consecutive_wins,g_mm.consecutive_losses);
    bool is_w  = g_mm.consecutive_wins > 0;
    string bar = ""; for(int i=0;i<MathMin(streak,8);i++) bar+="█";
    _Label("str", x+6, sy,
           streak>0 ? StringFormat("%s:%d  %s",is_w?"W":"L",streak,bar) : "Streak  --",
           streak>0 ? (is_w?C_GREEN:C_RED) : C_MUTED, 8);
    sy += LH+3;

    // ═══ INDICATEURS ══════════════════════
    _Rect("s_ind",  x+1, sy, w-2, 13, C_SEC);
    _Label("h_ind", x+6, sy+2, "INDICATEURS", C_MUTED, 7, "Arial Bold");
    sy += 14;
    _Label("i_rsi", x+6,   sy, StringFormat("RSI M1  %.1f  (%+.1f  acc%+.2f)",
           g_rsi_cur, g_rsi_slope, g_rsi_accel), rsi_col, 8);
    sy += LH;
    // ─── Biais M5 ────────────────────────────────────────────────────
    string bias_str[] = {"BEAR ↓", "NEUTRE ~", "BULL ↑"};
    color  bias_col[] = {C_RED,    C_YELO,     C_GREEN};
    int    bi = g_bias + 1;  // -1→0, 0→1, 1→2
    _Label("i_bias", x+6, sy, StringFormat("Biais M5 %s  RSI_M5=%.1f",
           bias_str[bi], g_rsi_m5), bias_col[bi], 8);
    sy += LH;
    // g_regime: -1=bear → ri=0, 0=range → ri=1, 1=bull → ri=2, 2=volatile → ri=3
    string regime_txt[] = {"BEAR","RANGE","BULL","VOLATILE","?"};
    color  regime_col[] = {C_RED, C_YELO, C_GREEN, C_ORNG, C_MUTED};
    int    ri = g_regime + 1; if(ri<0||ri>3) ri=4;
    _Label("i_reg", x+6, sy, StringFormat("Regime  %s  ATR×%.2f",
           regime_txt[ri], (g_atr_slow>0)?g_atr/g_atr_slow:0),
           regime_col[ri], 8);
    _Label("i_adx", x+168, sy, StringFormat("ADX %.0f",g_adx_val),
           g_adx_val>25?C_ORNG:C_MUTED, 8);
    sy += LH;
    _Label("i_mbb", x+6, sy, StringFormat("MBB  U:%.1f  M:%.1f  L:%.1f",
           g_mbb_upper,g_mbb_mid_cur,g_mbb_lower), C_MUTED, 8);
    sy += LH;
    _Label("i_ema", x+6, sy, StringFormat("EMA  %s",ema_txt), ema_col, 8);
    sy += LH;
    _Label("i_vol", x+6,   sy, StringFormat("Vol     %.2fx",g_vol_ratio), vol_col, 8);
    _Label("i_spd", x+145, sy, StringFormat("Sprd %.3f%%",spread),        spd_col, 8);
    sy += LH;
    // Pre-cross alert
    if (MathAbs(dist_mid) < InpPreCrossZone)
        _Label("i_pre", x+6, sy, StringFormat("PRE-X  dist=%.1fpt",dist_mid), C_YELO, 8);
    else
        _Label("i_pre", x+6, sy, "                          ", C_MUTED, 8);
    sy += LH+3;

    // ═══ FOOTER ═══════════════════════════
    _Rect("foot",  x+1, sy, w-2, 17, C_HDR);
    double eq_pct = (balance>0)?(equity-balance)/balance*100.0:0;
    _Label("f_eq", x+6, sy+4,
           StringFormat("Equity  %.2f %s  (%+.2f%%)",equity,currency,eq_pct),
           equity>=balance?C_GREEN:C_RED, 8);

    ObjectSetInteger(0,DP+"bg",OBJPROP_YSIZE,sy-y+20);
    ChartRedraw(0);
}

//+------------------------------------------------------------------+
//|  TRADE TRANSACTION                                                |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans,
                         const MqlTradeRequest &req,
                         const MqlTradeResult  &res)
{
    if (trans.type != TRADE_TRANSACTION_DEAL_ADD) return;

    // ─── Bug fix critique #1 : n'agir QUE sur les deals de CLÔTURE ──
    // DEAL_TRANSACTION_DEAL_ADD se déclenche aussi à l'ouverture (profit=0)
    // → enregistrer un "0" corrompt le Kelly et les compteurs consécutifs
    if (!HistoryDealSelect(trans.deal)) return;
    ENUM_DEAL_ENTRY deal_entry = (ENUM_DEAL_ENTRY)HistoryDealGetInteger(trans.deal, DEAL_ENTRY);
    if (deal_entry != DEAL_ENTRY_OUT && deal_entry != DEAL_ENTRY_INOUT) return;

    double deal_profit = HistoryDealGetDouble(trans.deal, DEAL_PROFIT);
    // Inclure le swap et la commission dans le P&L réel
    double deal_swap   = HistoryDealGetDouble(trans.deal, DEAL_SWAP);
    double deal_comm   = HistoryDealGetDouble(trans.deal, DEAL_COMMISSION);
    double net_profit  = deal_profit + deal_swap + deal_comm;

    double bal    = AccountInfoDouble(ACCOUNT_BALANCE);
    double pnl_pct = (bal > 0) ? net_profit / bal * 100.0 : 0;
    UpdateMMAfterTrade(g_mm, pnl_pct, InpMaxRisk);

    // ─── Bug fix critique #2 : direction CORRIGÉE ────────────────────
    // En MT5 : deal_type sur la clôture = OPPOSÉ au type de position
    //   LONG ouvert  → deal d'ouverture DEAL_TYPE_BUY
    //   LONG fermé   → deal de clôture  DEAL_TYPE_SELL  ← profit ici
    //   SHORT ouvert → deal d'ouverture DEAL_TYPE_SELL
    //   SHORT fermé  → deal de clôture  DEAL_TYPE_BUY   ← profit ici
    // Donc DEAL_TYPE_SELL clôture = position LONG, DEAL_TYPE_BUY clôture = position SHORT
    bool was_long = (trans.deal_type == DEAL_TYPE_SELL);  // clôture d'un LONG

    if (pnl_pct > 0) {
        g_consec_dir = 0;  // Gain → réinitialiser le filtre directionnel
        LogInfo(StringFormat("CLOSE +%.3f%% net | %s | W=%d | regime=%d | Risk→%.2f%%",
            pnl_pct, was_long?"LONG":"SHORT",
            g_mm.consecutive_wins, g_regime, g_mm.current_risk_pct));
    } else {
        // Perte sur un LONG → bloquer les longs (g_consec_dir positif)
        // Perte sur un SHORT → bloquer les shorts (g_consec_dir négatif)
        if (was_long)
            g_consec_dir = MathMax(g_consec_dir + 1, 1);   // +1 = perte LONG
        else
            g_consec_dir = MathMin(g_consec_dir - 1, -1);  // -1 = perte SHORT
        LogInfo(StringFormat("CLOSE %.3f%% net | %s | L=%d | consec=%d | Risk→reset",
            pnl_pct, was_long?"LONG":"SHORT",
            g_mm.consecutive_losses, g_consec_dir));
    }
}
