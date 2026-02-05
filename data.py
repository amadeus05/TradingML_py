import time
import sqlite3
import requests
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from numba import njit

# ================= LOGGING =====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ================= CONFIG ======================
SYMBOLS = ["ETHUSDT"]
SYMBOL_MAP = {"ETHUSDT": 0}

BASE_TF = "15m"
HTF = "1h"
TF_MS = {"15m": 15 * 60 * 1000, "1h": 60 * 60 * 1000}

START_DATE = "2023-01-01"
END_DATE = "2026-01-01"  # None = до текущего момента
DB_PATH = "market.db"
BINANCE_LIMIT = 1000
BINANCE_SLEEP = 0.2

# Triple Barrier параметры (синхронизированы с bt.py)
HORIZON = 32
SL_PCT = 0.01
TP_CAP_ATR_MULT = 2
TP_MAX_PCT = 0.05

# ================= DB ==========================
def get_conn():
    return sqlite3.connect(DB_PATH)

def init_db(conn):
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS candles (
        symbol TEXT, timeframe TEXT, open_time INTEGER,
        open REAL, high REAL, low REAL, close REAL, 
        volume REAL, taker_buy_vol REAL,
        PRIMARY KEY(symbol, timeframe, open_time)
    )""")
    conn.commit()

# ================= BINANCE =====================
BASE_URL = "https://api.binance.com/api/v3/klines"

def validate_timestamps(conn, symbol, tf):
    """
    Проверяет целостность таймстампов: строгий порядок и отсутствие пропусков.
    Возвращает (is_valid, gaps_count, details)
    """
    cur = conn.cursor()
    cur.execute(
        "SELECT open_time FROM candles WHERE symbol=? AND timeframe=? ORDER BY open_time",
        (symbol, tf)
    )
    timestamps = [row[0] for row in cur.fetchall()]
    
    if len(timestamps) < 2:
        return True, 0, "Недостаточно данных для валидации"
    
    expected_interval = TF_MS[tf]
    gaps = []
    wrong_order = []
    
    for i in range(1, len(timestamps)):
        prev_ts = timestamps[i - 1]
        curr_ts = timestamps[i]
        diff = curr_ts - prev_ts
        
        # Проверка порядка
        if curr_ts <= prev_ts:
            wrong_order.append((i, prev_ts, curr_ts))
            continue
        
        # Проверка интервала (допускаем небольшую погрешность ±1 сек)
        if abs(diff - expected_interval) > 1000:
            gap_count = round(diff / expected_interval) - 1
            if gap_count > 0:
                gaps.append({
                    'index': i,
                    'from': datetime.fromtimestamp(prev_ts / 1000),
                    'to': datetime.fromtimestamp(curr_ts / 1000),
                    'missing_candles': gap_count
                })
    
    is_valid = len(gaps) == 0 and len(wrong_order) == 0
    
    details = []
    if wrong_order:
        details.append(f"Нарушен порядок в {len(wrong_order)} местах")
    if gaps:
        total_missing = sum(g['missing_candles'] for g in gaps)
        details.append(f"Пропущено {total_missing} свечей в {len(gaps)} интервалах")
        # Показываем первые 5 пропусков
        for g in gaps[:5]:
            details.append(f"  • {g['from']} → {g['to']}: -{g['missing_candles']} свечей")
        if len(gaps) > 5:
            details.append(f"  ... и ещё {len(gaps) - 5} пропусков")
    
    return is_valid, len(gaps), "\n".join(details) if details else "OK"


def fill_gaps(conn, symbol, tf, max_retries=3):
    """
    Пытается заполнить пропуски в данных, запрашивая недостающие свечи.
    """
    cur = conn.cursor()
    cur.execute(
        "SELECT open_time FROM candles WHERE symbol=? AND timeframe=? ORDER BY open_time",
        (symbol, tf)
    )
    timestamps = [row[0] for row in cur.fetchall()]
    
    if len(timestamps) < 2:
        return 0
    
    expected_interval = TF_MS[tf]
    filled_total = 0
    
    for i in range(1, len(timestamps)):
        prev_ts = timestamps[i - 1]
        curr_ts = timestamps[i]
        diff = curr_ts - prev_ts
        
        if diff > expected_interval + 1000:  # Есть пропуск
            gap_start = prev_ts + expected_interval
            gap_end = curr_ts - 1
            
            # Учитываем END_DATE
            if END_DATE:
                end_ts = int(datetime.fromisoformat(END_DATE).timestamp() * 1000)
                if gap_start >= end_ts:
                    continue  # Пропуск за пределами диапазона
                gap_end = min(gap_end, end_ts)
            
            logger.info(f"[{symbol}-{tf}] Заполняем пропуск: {datetime.fromtimestamp(gap_start/1000)} → {datetime.fromtimestamp(gap_end/1000)}")
            
            for retry in range(max_retries):
                try:
                    params = {
                        "symbol": symbol,
                        "interval": tf,
                        "startTime": gap_start,
                        "endTime": gap_end,
                        "limit": BINANCE_LIMIT
                    }
                    r = requests.get(BASE_URL, params=params, timeout=10)
                    r.raise_for_status()
                    data = r.json()
                    
                    if data:
                        rows = []
                        for k in data:
                            rows.append((symbol, tf, k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])))
                        cur.executemany("INSERT OR IGNORE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", rows)
                        conn.commit()
                        filled_total += len(rows)
                        logger.info(f"[{symbol}-{tf}] Заполнено {len(rows)} свечей")
                    break
                    
                except Exception as e:
                    logger.warning(f"[{symbol}-{tf}] Ошибка заполнения пропуска (попытка {retry+1}): {e}")
                    time.sleep(1)
            
            time.sleep(BINANCE_SLEEP)
    
    return filled_total


def load_symbol_tf(conn, symbol, tf):
    cur = conn.cursor()
    cur.execute("SELECT MAX(open_time) FROM candles WHERE symbol=? AND timeframe=?", (symbol, tf))
    last_ts = cur.fetchone()[0]
    
    # Старт с последней точки в БД или с константы
    start_ts = (last_ts + 1) if last_ts else int(datetime.fromisoformat(START_DATE).timestamp() * 1000)
    
    # Конец: END_DATE или текущее время
    end_ts = int(datetime.fromisoformat(END_DATE).timestamp() * 1000) if END_DATE else None
    
    # Проверяем, не вышли ли мы за пределы END_DATE
    if end_ts and start_ts >= end_ts:
        logger.info(f"[{symbol}-{tf}] Данные уже загружены до {END_DATE}")
        return 0
    
    total_loaded = 0

    while True:
        params = {"symbol": symbol, "interval": tf, "startTime": start_ts, "limit": BINANCE_LIMIT}
        if end_ts:
            params["endTime"] = end_ts
        try:
            r = requests.get(BASE_URL, params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            logger.error(f"Ошибка загрузки {symbol}-{tf}: {e}")
            break

        if not data:
            break

        rows = []
        prev_ts = None
        expected_interval = TF_MS[tf]
        
        for k in data:
            current_ts = k[0]
            
            # Валидация порядка в полученных данных
            if prev_ts is not None:
                diff = current_ts - prev_ts
                if diff != expected_interval:
                    logger.warning(f"[{symbol}-{tf}] Неожиданный интервал в API: {diff}ms вместо {expected_interval}ms")
            
            rows.append((symbol, tf, current_ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[9])))
            prev_ts = current_ts
            start_ts = current_ts + 1  # +1 мс чтобы не запрашивать эту же свечу снова

        cur.executemany("INSERT OR IGNORE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        total_loaded += len(rows)
        
        logger.info(f"[{symbol}-{tf}] Синхронизировано до {datetime.fromtimestamp((start_ts-1)/1000)}")
        
        # Выход: получили меньше лимита или достигли END_DATE
        if len(data) < BINANCE_LIMIT:
            break
        if end_ts and start_ts >= end_ts:
            logger.info(f"[{symbol}-{tf}] Достигнута дата окончания {END_DATE}")
            break
            
        time.sleep(BINANCE_SLEEP)
    
    return total_loaded

# ================= TRIPLE BARRIER (NUMBA) ======
@njit
def compute_triple_barrier_numba(close, high, low, horizon, tp, sl):
    """
    Симметричный Triple Barrier для LONG и SHORT позиций с динамическими барьерами.
    
    ИСПРАВЛЕНИЕ: Унифицирована логика одновременного пробоя TP/SL - считается SL (пессимистичный сценарий)
    
    tp, sl: массивы (float[:]) той же длины, что и close
    
    LONG сигнал (+1):  цена достигла +TP% раньше, чем -SL%
    SHORT сигнал (-1): цена достигла -TP% раньше, чем +SL%
    NEUTRAL (0):       ни один барьер не пробит за горизонт
    
    Возвращает: labels, mfe (max favorable), mae (max adverse)
    """
    n = len(close)
    labels = np.zeros(n)
    mfe = np.zeros(n)
    mae = np.zeros(n)
    
    # Мы не можем вычислять барьер для последних 'horizon' свечей корректно,
    # но цикл делаем до n-horizon
    for i in range(n - horizon):
        entry = close[i]
        cur_tp = tp[i]
        cur_sl = sl[i]
        
        # Если волатильность околонулевая - пропускаем
        if cur_tp <= 0 or cur_sl <= 0:
            labels[i] = 0
            continue
        
        # Симметричные барьеры
        long_tp_price = entry * (1 + cur_tp)    # LONG Take Profit
        long_sl_price = entry * (1 - cur_sl)    # LONG Stop Loss
        short_tp_price = entry * (1 - cur_tp)   # SHORT Take Profit
        short_sl_price = entry * (1 + cur_sl)   # SHORT Stop Loss
        
        max_up = 0.0
        max_down = 0.0
        
        # Отслеживаем когда какой барьер пробит (0 = не пробит)
        long_tp_bar = 0
        long_sl_bar = 0
        short_tp_bar = 0
        short_sl_bar = 0
        
        for j in range(1, horizon + 1):
            h = high[i + j]
            l = low[i + j]
            
            # Обновляем MFE/MAE (максимальные отклонения)
            up = (h - entry) / entry
            down = (l - entry) / entry
            if up > max_up:
                max_up = up
            if down < max_down: 
                max_down = down
            
            # ВАЖНО: Приоритет проверок. В одной свече может быть и High, и Low.
            # Обычно пессимистичный сценарий: SL срабатывает раньше TP, если оба в одной свече.
            # Но здесь мы просто фиксируем факт пробоя.
            
            # Проверки для LONG
            if long_tp_bar == 0 and h >= long_tp_price:
                long_tp_bar = j
            if long_sl_bar == 0 and l <= long_sl_price:
                long_sl_bar = j
                
            # Проверки для SHORT
            if short_tp_bar == 0 and l <= short_tp_price:
                short_tp_bar = j
            if short_sl_bar == 0 and h >= short_sl_price:
                short_sl_bar = j
        
        # Логика определения метки
        label = 0
        
        # --- Анализ для LONG ---
        # ИСПРАВЛЕНИЕ: Унифицированная логика одновременного пробоя
        long_valid = False
        if long_tp_bar > 0:
            if long_sl_bar == 0:
                # TP пробит, SL не пробит
                long_valid = True
            elif long_tp_bar < long_sl_bar:
                # TP пробит раньше SL
                long_valid = True
            elif long_tp_bar == long_sl_bar:
                # Одновременный пробой - считаем это SL (пессимизм)
                long_valid = False
            # else: long_tp_bar > long_sl_bar - SL раньше, не валидно
        
        # --- Анализ для SHORT ---
        # ИСПРАВЛЕНИЕ: Та же логика для SHORT
        short_valid = False
        if short_tp_bar > 0:
            if short_sl_bar == 0:
                # TP пробит, SL не пробит
                short_valid = True
            elif short_tp_bar < short_sl_bar:
                # TP пробит раньше SL
                short_valid = True
            elif short_tp_bar == short_sl_bar:
                # Одновременный пробой - считаем это SL (пессимизм)
                short_valid = False
            # else: short_tp_bar > short_sl_bar - SL раньше, не валидно
            
        # Если оба направления дали профит (такое бывает при высокой волатильности и широких движениях)
        # берем то, что произошло раньше по времени.
        if long_valid and short_valid:
            if long_tp_bar < short_tp_bar:
                label = 1
            elif short_tp_bar < long_tp_bar:
                label = -1
            else:
                # Одновременный пробой обоих TP - нейтрально (крайне редкий случай)
                label = 0
        elif long_valid:
            label = 1
        elif short_valid:
            label = -1
        
        labels[i] = label
        
        # MFE / MAE Logic
        # ИСПРАВЛЕНИЕ: Корректная логика для MFE/MAE
        if label == 1:
            # LONG: MFE это движение вверх, MAE это движение вниз
            mfe[i] = max_up
            mae[i] = max_down  # max_down всегда <= 0
        elif label == -1:
            # SHORT: MFE это движение вниз (в абсолютном значении), MAE это движение вверх
            mfe[i] = abs(max_down)
            mae[i] = max_up
        else:
            # NEUTRAL: MFE = 0 (нет профита), MAE оставляем как есть (реальная просадка)
            mfe[i] = 0.0
            mae[i] = max_down  # Сохраняем реальное движение вниз

    return labels, mfe, mae


# ================= FEATURES ====================
def add_features(df):
    # 1. Доходности и Относительная волатильность
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    
    # === Относительный ATR (для динамических барьеров) ===
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs()
    ], axis=1).max(axis=1)
    
    # ATR за 14 свечей -> ТОЛЬКО ДЛЯ БАРЬЕРОВ
    atr_14 = tr.rolling(14).mean()
    # Относительный ATR (в % от цены)
    df['atr_rel_barrier'] = atr_14 / df['close']
    # Абсолютный ATR (нужен для bt.py, но исключается из обучения)
    df['atr'] = atr_14

    # ATR за 21 свечу -> ТОЛЬКО КАК ФИЧА
    atr_21 = tr.rolling(21).mean()
    df['atr_rel_feat'] = atr_21 / df['close']
    
    # === Относительный объем ===
    # vol_rel = volume / SMA(volume, 50)
    df['vol_rel'] = df['volume'] / (df['volume'].rolling(50).mean() + 1e-9)

    # Относительная "нервозность" рынка
    df['volatility_rel'] = df['log_ret'].rolling(20).std() / (df['log_ret'].abs().rolling(20).mean() + 1e-9)

    # 2. Rolling CVD
    delta = df['taker_buy_vol'] - (df['volume'] - df['taker_buy_vol'])
    df['cvd_50'] = delta.rolling(50).sum() / (df['volume'].rolling(50).sum() + 1e-9)
    df['cvd_200'] = delta.rolling(200).sum() / (df['volume'].rolling(200).sum() + 1e-9)
    df['cvd_momentum'] = df['cvd_50'] - df['cvd_200']

    # 3. Скорость RSI (нормализованная)
    diff = df['close'].diff()
    gain = diff.clip(lower=0).rolling(14).mean()
    loss = (-diff.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain/(loss + 1e-9)))
    df['RSI_slope'] = rsi.diff(3) / 100.0

    # 4. Циклическое время
    dt = pd.to_datetime(df['open_time'], unit='ms')
    df['hour_sin'] = np.sin(2 * np.pi * dt.dt.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * dt.dt.hour / 24)
    df['dow_sin'] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    df['dow_cos'] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)

    # Удаляем NaN перед расчетом Numba, так как нам нужны чистые массивы
    # Но для сохранения индексов лучше заполнить 0 и потом дропнуть
    df_calc = df.dropna().copy()
    
    close_arr = df_calc['close'].values
    high_arr = df_calc['high'].values
    low_arr = df_calc['low'].values
    atr_barrier_arr = df_calc['atr_rel_barrier'].values
    
    # Динамические барьеры (синхронизированы с bt.py)
    # TP = min(ATR*TP_CAP_ATR_MULT / price, TP_MAX_PCT)
    # SL = фиксированный процент SL_PCT
    tp_from_atr = (atr_barrier_arr * TP_CAP_ATR_MULT)
    tp_arr = np.minimum(tp_from_atr, TP_MAX_PCT)
    sl_arr = np.full_like(tp_arr, SL_PCT)
    
    labels, mfe, mae = compute_triple_barrier_numba(
        close_arr, high_arr, low_arr, 
        HORIZON, tp_arr, sl_arr
    )
    
    df_calc['target_mfe'] = mfe
    df_calc['target_mae'] = mae
    df_calc['target_label'] = labels.astype(int)
    
    # Регрессионный таргет: теперь это target_mfe (потенциал движения)
    # Удаляем вспомогательный atr_rel_barrier, оставляем atr_rel_feat
    if 'atr_rel_barrier' in df_calc.columns:
        df_calc.drop(columns=['atr_rel_barrier'], inplace=True)
        
    # Также удалим atr_rel если он остался (хотя мы его переименовали в коде выше, но проверим)
    if 'atr_rel' in df_calc.columns:
        df_calc.drop(columns=['atr_rel'], inplace=True)

    df_calc['target_return'] = df_calc['target_mfe']

    return df_calc

# ================= HTF =========================
def compute_htf_trend(htf_df):
    """
    ИСПРАВЛЕНИЕ: Устранен look-ahead bias
    Теперь сначала сдвигаем close, затем считаем EMA на сдвинутых данных
    """
    # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: сдвигаем close ПЕРЕД расчетом EMA
    shifted_close = htf_df['close'].shift(1)
    
    ema50 = shifted_close.ewm(span=50).mean()
    ema200 = shifted_close.ewm(span=200).mean()
    
    htf_df['HTF_trend'] = np.sign(ema50 - ema200)
    htf_df['HTF_strength'] = (ema50 - ema200) / (shifted_close + 1e-9)
    
    # Теперь дополнительный shift не нужен, т.к. мы уже сдвинули close
    result = htf_df[['open_time', 'HTF_trend', 'HTF_strength']].copy()
    
    return result

# ================= PIPELINE ====================
def build_dataset(conn, symbol):
    base = pd.read_sql("SELECT * FROM candles WHERE symbol=? AND timeframe=? ORDER BY open_time", conn, params=(symbol, BASE_TF))
    htf = pd.read_sql("SELECT * FROM candles WHERE symbol=? AND timeframe=? ORDER BY open_time", conn, params=(symbol, HTF))

    if base.empty or htf.empty:
        logger.warning(f"Нет данных для {symbol}")
        return pd.DataFrame()

    base = add_features(base)
    
    if base.empty:
        logger.warning(f"После add_features нет данных для {symbol}")
        return pd.DataFrame()
    
    htf_data = compute_htf_trend(htf)

    merged = pd.merge_asof(
        base.sort_values('open_time'),
        htf_data.sort_values('open_time'),
        on='open_time',
        direction='backward'
    )
    
    result = merged.dropna()
    logger.info(f"[{symbol}] Подготовлено {len(result)} строк")
    return result

# ================= MAIN ========================
def main():
    conn = get_conn()
    init_db(conn)

    logger.info("=" * 40)
    logger.info("Начало синхронизации данных с Binance")
    logger.info("=" * 40)

    # Фаза 1: Загрузка новых данных
    for s in SYMBOLS:
        logger.info(f">>> Синхронизация {s}...")
        loaded_base = load_symbol_tf(conn, s, BASE_TF)
        loaded_htf = load_symbol_tf(conn, s, HTF)
        logger.info(f"[{s}] Загружено: {loaded_base} свечей {BASE_TF}, {loaded_htf} свечей {HTF}")
    
    # Фаза 2: Валидация целостности данных
    logger.info("=" * 40)
    logger.info("Проверка целостности таймстампов")
    logger.info("=" * 40)
    
    validation_issues = []
    for s in SYMBOLS:
        for tf in [BASE_TF, HTF]:
            is_valid, gaps_count, details = validate_timestamps(conn, s, tf)
            if is_valid:
                logger.info(f"[{s}-{tf}] ✓ Данные валидны")
            else:
                logger.warning(f"[{s}-{tf}] ✗ Обнаружены проблемы:\n{details}")
                validation_issues.append((s, tf, gaps_count))
    
    # Фаза 3: Заполнение пропусков (если есть)
    if validation_issues:
        logger.info("=" * 40)
        logger.info("Попытка заполнить пропуски")
        logger.info("=" * 40)
        
        for s, tf, _ in validation_issues:
            filled = fill_gaps(conn, s, tf)
            if filled > 0:
                logger.info(f"[{s}-{tf}] Заполнено {filled} свечей")
        
        # Повторная валидация
        logger.info("=" * 40)
        logger.info("Повторная проверка после заполнения")
        logger.info("=" * 40)
        
        for s in SYMBOLS:
            for tf in [BASE_TF, HTF]:
                is_valid, gaps_count, details = validate_timestamps(conn, s, tf)
                if is_valid:
                    logger.info(f"[{s}-{tf}] ✓ Данные валидны")
                else:
                    logger.error(f"[{s}-{tf}] ✗ Остались проблемы:\n{details}")

    all_data = []
    for s in SYMBOLS:
        logger.info(f">>> Обработка {s}...")
        df = build_dataset(conn, s)
        if not df.empty:
            df['symbol_code'] = SYMBOL_MAP[s]
            all_data.append(df)

    if all_data:
        dataset = pd.concat(all_data, ignore_index=True)
        output_file = "ml_dataset_v3_mfe.csv"
        dataset.to_csv(output_file, index=False)
        
        logger.info("=" * 40)
        logger.info("УСПЕХ!")
        logger.info(f"Сохранено {len(dataset)} строк в {output_file}")
        logger.info(f"Признаков: {dataset.shape[1]}")
        logger.info(f"Распределение target_label:")
        logger.info(f"  LONG (1):  {(dataset['target_label'] == 1).sum()}")
        logger.info(f"  SHORT(-1): {(dataset['target_label'] == -1).sum()}")
        logger.info(f"  NEUTRAL:   {(dataset['target_label'] == 0).sum()}")
        logger.info("=" * 40)
    else:
        logger.error("Нет данных для сохранения!")

    conn.close()

if __name__ == '__main__':
    main()