//+------------------------------------------------------------------+
//|  TDI_Indicator.mq5                                               |
//|  Traders Dynamic Index (TDI) personnalisé                         |
//|  RSI(13) + Bollinger Bands(34, 1.6185) appliqués au RSI           |
//|  Fenêtre séparée sous le graphique principal                      |
//+------------------------------------------------------------------+
#property copyright   "VelocityScalp"
#property version     "1.00"
#property description "TDI - Traders Dynamic Index"
#property description "RSI(13) avec Bollinger Bands (34, 1.6185)"

// Affichage dans une sous-fenêtre
#property indicator_separate_window
#property indicator_minimum    0
#property indicator_maximum    100

// 4 buffers : RSI, MBB Upper, MBB Mid, MBB Lower
#property indicator_buffers    4
#property indicator_plots      4

// --- RSI Line (bleu) ---
#property indicator_label1    "RSI(13)"
#property indicator_type1     DRAW_LINE
#property indicator_color1    clrDodgerBlue
#property indicator_style1    STYLE_SOLID
#property indicator_width1    2

// --- MBB Upper (rouge) ---
#property indicator_label2    "MBB Upper"
#property indicator_type2     DRAW_LINE
#property indicator_color2    clrRed
#property indicator_style2    STYLE_DOT
#property indicator_width2    1

// --- MBB Mid (jaune) ---
#property indicator_label3    "MBB Mid"
#property indicator_type3     DRAW_LINE
#property indicator_color3    clrYellow
#property indicator_style3    STYLE_SOLID
#property indicator_width3    1

// --- MBB Lower (vert) ---
#property indicator_label4    "MBB Lower"
#property indicator_type4     DRAW_LINE
#property indicator_color4    clrLime
#property indicator_style4    STYLE_DOT
#property indicator_width4    1

//--- Paramètres configurables
input int    RSI_Period     = 13;       // Période RSI
input int    BB_Period      = 34;       // Période Bollinger sur RSI
input double BB_Deviation   = 1.6185;  // Déviation Bollinger (ratio phi)
input ENUM_APPLIED_PRICE Price_Type = PRICE_CLOSE;

//--- Buffers indicateurs
double BufferRSI[];
double BufferBBUpper[];
double BufferBBMid[];
double BufferBBLower[];

//--- Lignes de référence (50, 30, 70)
#property indicator_level1    70
#property indicator_level2    50
#property indicator_level3    30
#property indicator_levelcolor clrGray
#property indicator_levelstyle STYLE_DOT
#property indicator_levelwidth 1

//+------------------------------------------------------------------+
//|  Initialisation de l'indicateur                                   |
//+------------------------------------------------------------------+
int OnInit()
{
    // Associer les buffers aux tableaux
    SetIndexBuffer(0, BufferRSI,     INDICATOR_DATA);
    SetIndexBuffer(1, BufferBBUpper, INDICATOR_DATA);
    SetIndexBuffer(2, BufferBBMid,   INDICATOR_DATA);
    SetIndexBuffer(3, BufferBBLower, INDICATOR_DATA);

    // Labels pour la DataWindow
    PlotIndexSetString(0, PLOT_LABEL, StringFormat("RSI(%d)", RSI_Period));
    PlotIndexSetString(1, PLOT_LABEL, StringFormat("MBB Upper(%d,%.4f)", BB_Period, BB_Deviation));
    PlotIndexSetString(2, PLOT_LABEL, StringFormat("MBB Mid(%d)", BB_Period));
    PlotIndexSetString(3, PLOT_LABEL, StringFormat("MBB Lower(%d,%.4f)", BB_Period, BB_Deviation));

    // Nom court de l'indicateur dans la fenêtre
    IndicatorSetString(INDICATOR_SHORTNAME,
        StringFormat("TDI RSI(%d) BB(%d,%.4f)", RSI_Period, BB_Period, BB_Deviation));

    // Nombre minimum de barres avant le premier calcul
    IndicatorSetInteger(INDICATOR_DIGITS, 2);

    // Initialiser les buffers avec EMPTY_VALUE
    ArrayInitialize(BufferRSI,     EMPTY_VALUE);
    ArrayInitialize(BufferBBUpper, EMPTY_VALUE);
    ArrayInitialize(BufferBBMid,   EMPTY_VALUE);
    ArrayInitialize(BufferBBLower, EMPTY_VALUE);

    Print("[TDI] Indicateur initialisé — RSI(", RSI_Period,
          ") BB(", BB_Period, ",", BB_Deviation, ")");

    return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//|  Calcul de l'indicateur sur chaque barre                          |
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,
                const int prev_calculated,
                const datetime &time[],
                const double   &open[],
                const double   &high[],
                const double   &low[],
                const double   &close[],
                const long     &tick_volume[],
                const long     &volume[],
                const int      &spread[])
{
    // Nombre minimum de barres requises
    int min_bars = RSI_Period + BB_Period + 5;
    if (rates_total < min_bars) return 0;

    // Première barre à calculer
    int start = (prev_calculated == 0) ? min_bars : prev_calculated - 1;

    // Calculer le RSI pour toutes les barres nécessaires
    // Utilisation de l'algorithme Wilder (EMA lissée)
    for (int i = start; i < rates_total; i++)
    {
        // 1. Calculer le RSI(13)
        double rsi_val = CalculateRSI(close, i, RSI_Period);
        if (rsi_val < 0) {
            BufferRSI[i] = EMPTY_VALUE;
            continue;
        }
        BufferRSI[i] = rsi_val;

        // 2. Calculer les Bollinger Bands sur le RSI
        if (i >= BB_Period) {
            double bb_mid   = 0.0;
            double bb_upper = 0.0;
            double bb_lower = 0.0;

            CalculateBBonRSI(i, BB_Period, BB_Deviation, bb_mid, bb_upper, bb_lower);

            BufferBBMid[i]   = bb_mid;
            BufferBBUpper[i] = bb_upper;
            BufferBBLower[i] = bb_lower;
        }
    }

    return rates_total;
}

//+------------------------------------------------------------------+
//|  Calcul RSI selon la méthode Wilder                               |
//+------------------------------------------------------------------+
double CalculateRSI(const double &close[], int bar, int period)
{
    if (bar < period) return -1.0;

    double avg_gain = 0.0;
    double avg_loss = 0.0;

    // Première période : moyenne simple des gains/pertes
    for (int i = bar - period; i < bar; i++) {
        double change = close[i + 1] - close[i];
        if (change > 0) avg_gain += change;
        else            avg_loss += MathAbs(change);
    }

    avg_gain /= period;
    avg_loss /= period;

    if (avg_loss == 0) return 100.0;

    double rs  = avg_gain / avg_loss;
    return 100.0 - (100.0 / (1.0 + rs));
}

//+------------------------------------------------------------------+
//|  Calcul Bollinger Bands appliquées au buffer RSI                  |
//+------------------------------------------------------------------+
void CalculateBBonRSI(int bar, int period, double deviation,
                       double &mid, double &upper, double &lower)
{
    // Vérifier qu'on a assez de données RSI calculées
    if (bar < period) {
        mid = upper = lower = 50.0;
        return;
    }

    // Moyenne du RSI sur la période
    double sum = 0.0;
    int count  = 0;

    for (int i = bar - period + 1; i <= bar; i++) {
        if (BufferRSI[i] != EMPTY_VALUE) {
            sum += BufferRSI[i];
            count++;
        }
    }

    if (count == 0) {
        mid = upper = lower = 50.0;
        return;
    }

    mid = sum / count;

    // Écart-type du RSI
    double variance = 0.0;
    for (int i = bar - period + 1; i <= bar; i++) {
        if (BufferRSI[i] != EMPTY_VALUE)
            variance += MathPow(BufferRSI[i] - mid, 2);
    }

    double std_dev = MathSqrt(variance / count);

    upper = mid + deviation * std_dev;
    lower = mid - deviation * std_dev;

    // Borner entre 0 et 100
    upper = MathMin(upper, 100.0);
    lower = MathMax(lower, 0.0);
}

//+------------------------------------------------------------------+
//|  Nettoyage                                                        |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
    Print("[TDI] Indicateur retiré");
}
