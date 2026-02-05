import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional

# ==================== ПАРАМЕТРЫ ====================
# Модель
THRESHOLD = 0.70
USE_BINARY_MODELS = False
USE_EV_FILTER = False
USE_MFE_FILTER = False

# Диагностика стабильности (не влияет на торговую логику)
USE_ROLLING_WINDOWS = True
ROLLING_DAYS = 60
ROLLING_STEP_DAYS = 30
MAX_WINDOWS = 6
RUN_THRESHOLD_GRID = False
THRESHOLD_GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# Торговля
# БЫЛО: SL_PCT = 0.003
# СТАЛО:
SL_PCT = 0.01        # Stop Loss 1% (даем цене дышать)
HORIZON = 32         

# Новые параметры
TP_CAP_ATR_MULT = 4
TP_MAX_PCT = 0.05    # Абсолютный потолок TP (5%), чтобы не ждать луны

# Риск-менеджмент
INITIAL_BALANCE = 100
RISK_PER_TRADE = 0.01    # 1% баланса на сделку
MAX_CONCURRENT_TRADES = 2  # Макс одновременных позиций
LEVERAGE = 3            # Плечо

# Комиссии (Binance Futures)
MAKER_FEE = 0.0002   # 0.02%
TAKER_FEE = 0.0004   # 0.04%
SLIPPAGE = 0.0001    # 0.01%

# Ликвидация
MAINTENANCE_MARGIN = 0.005  # 0.5%

# ==================== НАСТРОЙКИ ДАТ ====================
# Если указать даты, бектест будет ТОЛЬКО за этот период (игнорируя split 85/15)
# Формат: "YYYY-MM-DD" или None
SIM_START_DATE = "2025-10-01"  # Пример: "2025-10-01"
SIM_END_DATE = "2025-11-01"    # Пример: "2025-11-01"



# ==================== СТРУКТУРЫ ====================
@dataclass
class Position:
    """Активная позиция"""
    entry_idx: int
    entry_price: float
    signal: int  # 1=LONG, -1=SHORT
    size_usd: float
    tp_price: float
    sl_price: float
    liq_price: float
    entry_bar: int  # номер свечи входа для подсчета времени
    
    # --- Новые поля для логирования ---
    predicted_mfe: float
    ev: float
    size_multiplier: float


@dataclass
class TradeResult:
    """Результат закрытой сделки"""
    entry_idx: int
    exit_idx: int
    signal: int
    entry_price: float
    exit_price: float
    size_usd: float
    pnl_usd: float
    pnl_pct: float
    exit_type: str  # 'tp', 'sl', 'timeout', 'liquidation', 'end_of_data'
    bars_held: int
    
    # --- Новые поля для анализа (Calibration) ---
    predicted_mfe: float
    ev: float
    size_multiplier: float
    tp_sl_ratio: float


# ==================== ФУНКЦИИ ====================
def calculate_liquidation_price(entry_price: float, signal: int, leverage: int) -> float:
    """Расчет цены ликвидации."""
    if signal == 1:  # LONG
        liq_price = entry_price * (1 - 1/leverage + MAINTENANCE_MARGIN)
    else:  # SHORT
        liq_price = entry_price * (1 + 1/leverage - MAINTENANCE_MARGIN)
    return liq_price


def calculate_position_size(balance: float, sl_pct: float, leverage: int) -> float:
    """Расчет БАЗОВОГО размера позиции на основе риска."""
    risk_amount = balance * RISK_PER_TRADE
    max_margin = balance / MAX_CONCURRENT_TRADES
    # Ограничиваем размером маржи
    position_size = min(risk_amount / sl_pct, max_margin) * leverage
    return position_size


def calculate_fees(size_usd: float) -> float:
    """Комиссия на вход + выход"""
    entry_fee = size_usd * (TAKER_FEE + SLIPPAGE)
    exit_fee = size_usd * (TAKER_FEE + SLIPPAGE)
    return entry_fee + exit_fee


def simulate_candle(pos: Position, candle: pd.Series, current_idx: int) -> Optional[TradeResult]:
    """
    Проверяет одну свечу для позиции.
    ВАЖНО: SL проверяется ПЕРВЫМ!
    """
    high = candle['high']
    low = candle['low']
    close = candle['close']
    bars_held = current_idx - pos.entry_idx
    
    # Вспомогательная функция для создания результата, чтобы не дублировать код
    def create_result(exit_price, exit_type):
        if pos.signal == 1:
            pnl_pct_raw = (exit_price - pos.entry_price) / pos.entry_price
        else:
            pnl_pct_raw = (pos.entry_price - exit_price) / pos.entry_price
            
        pnl_pct = pnl_pct_raw * LEVERAGE # Фактический PnL позиции (но обычно считают без плеча в %, здесь оставим логику PnL USD)
        # В оригинале: pnl_pct фиксированный (TP_PCT / SL_PCT), скорректируем под фактическую цену
        
        # Пересчитываем точно как в ТЗ оригинального кода
        if exit_type == 'tp':
             # Динамический TP (хранится в ценах pos.tp_price)
             pnl_raw = abs(pos.tp_price - pos.entry_price) / pos.entry_price
             pnl_pct = pnl_raw if pos.signal == 1 else pnl_raw # Положительный
        elif exit_type == 'sl':
             pnl_pct = -SL_PCT
        elif exit_type == 'liquidation':
             pnl_pct = -1 / LEVERAGE
        else:
             pnl_pct = (exit_price - pos.entry_price) / pos.entry_price * pos.signal

        pnl_usd = pos.size_usd * pnl_pct - calculate_fees(pos.size_usd)
        
        return TradeResult(
            entry_idx=pos.entry_idx,
            exit_idx=current_idx,
            signal=pos.signal,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size_usd=pos.size_usd,
            pnl_usd=pnl_usd,
            pnl_pct=pnl_pct,
            exit_type=exit_type,
            bars_held=bars_held,
            # Новые поля
            predicted_mfe=pos.predicted_mfe,
            ev=pos.ev,
            size_multiplier=pos.size_multiplier,
            tp_sl_ratio=abs(pos.tp_price - pos.entry_price) / abs(pos.sl_price - pos.entry_price)
        )

    if pos.signal == 1:  # LONG
        # 1. Ликвидация
        if low <= pos.liq_price:
            return create_result(pos.liq_price, 'liquidation')
        
        # 2. SL (ПЕРВЫМ!)
        if low <= pos.sl_price:
            return create_result(pos.sl_price, 'sl')
        
        # 3. TP
        if high >= pos.tp_price:
            return create_result(pos.tp_price, 'tp')
    
    else:  # SHORT
        # 1. Ликвидация
        if high >= pos.liq_price:
            return create_result(pos.liq_price, 'liquidation')
        
        # 2. SL (ПЕРВЫМ!)
        if high >= pos.sl_price:
            return create_result(pos.sl_price, 'sl')
        
        # 3. TP
        if low <= pos.tp_price:
            return create_result(pos.tp_price, 'tp')
    
    # Проверяем таймаут
    if bars_held >= HORIZON:
        return create_result(close, 'timeout')
    
    return None


def run_backtest(
    df: pd.DataFrame,
    prob_long: np.ndarray,
    prob_short: np.ndarray,
    pred_mfe: np.ndarray,
    threshold_long: float,
    threshold_short: float,
    use_ev_filter: bool,
    use_mfe_filter: bool
) -> Tuple[List[TradeResult], List[float]]:
    """
    Запуск бектеста.
    
    Args:
        df: DataFrame OHLC + ATR
        probs: Вероятности классификатора
        pred_mfe: Предсказания регрессора (ожидаемое MFE в долях, напр 0.01)
    """
    balance = INITIAL_BALANCE
    balance_history = [balance]
    trades: List[TradeResult] = []
    active_positions: List[Position] = []
    
    # Предрасчет комиссии в % для EV (вход + выход)
    comm_pct = (TAKER_FEE + SLIPPAGE) * 2
    
    for i in range(len(df) - HORIZON - 1):
        current_candle = df.iloc[i]
        
        # 1. Обновляем активные позиции
        still_open = []
        for pos in active_positions:
            if i > pos.entry_idx:
                result = simulate_candle(pos, current_candle, i)
                if result:
                    trades.append(result)
                    balance += result.pnl_usd
                    balance_history.append(balance)
                else:
                    still_open.append(pos)
            else:
                still_open.append(pos)
        active_positions = still_open
        
        # 2. Проверяем сигнал
        if len(active_positions) >= MAX_CONCURRENT_TRADES:
            continue
        
        p_short = prob_short[i]
        p_long = prob_long[i]
        
        signal = 0
        if p_long > threshold_long:
            signal = 1
        elif p_short > threshold_short:
            signal = -1
        
        if signal == 0:
            continue
            
        # ==================== НОВАЯ ЛОГИКА ВХОДА (NO LOOKAHEAD) ====================
        
        # A. Данные
        mfe_prediction = pred_mfe[i]  # ⚠️ Только для фильтрации и логов!
        atr = current_candle['atr']
        close_price = current_candle['close']
        
        # B. Honest Take Profit
        # TP теперь зависит ТОЛЬКО от ATR и текущей цены (без подглядывания в будущее)
        tp_from_atr = (atr * TP_CAP_ATR_MULT) / close_price
        
        # TP = min(ATR_Target, Fixed_Cap)
        dynamic_tp_pct = min(tp_from_atr, TP_MAX_PCT)
        
        # Защита: TP должен окупать комиссии
        if dynamic_tp_pct < comm_pct * 2.0:
            dynamic_tp_pct = comm_pct * 2.0

        # C. Filters (Quality + EV)
        
        # 1. Quality Filter (разрешено использовать ml-прогноз для отказа от сделки)
        # Если модель предсказывает MFE меньше стопа - лучше не входить
        if use_mfe_filter and mfe_prediction < SL_PCT:
            continue 

        # 2. EV Filter
        p_win = p_long if signal == 1 else p_short
        p_loss = 1.0 - p_win
        
        # Считаем EV используя РЕАЛЬНЫЙ (честный) TP
        ev_pct = (p_win * dynamic_tp_pct) - (p_loss * SL_PCT) - comm_pct
        
        if use_ev_filter and ev_pct <= 0:
            continue
            
        # D. Honest Position Sizing
        # Размер зависит ТОЛЬКО от уверенности классификатора (p_win)
        # Logic: base_size * (p_win * 2). Example: p=0.5 -> 1.0x, p=0.75 -> 1.5x
        conf_multiplier = np.clip(p_win * 2.0, 0.5, 1.5)
        
        base_size = calculate_position_size(balance, SL_PCT, LEVERAGE)
        final_size_usd = base_size * conf_multiplier
        
        if final_size_usd <= 0 or balance <= 0:
            continue

        # ==================== ОТКРЫТИЕ ПОЗИЦИИ ====================
        
        # Вход на следующем баре по Open
        entry_price = df.iloc[i + 1]['open']
        
        if signal == 1:  # LONG
            tp_price = entry_price * (1 + dynamic_tp_pct)
            sl_price = entry_price * (1 - SL_PCT)
        else:  # SHORT
            tp_price = entry_price * (1 - dynamic_tp_pct)
            sl_price = entry_price * (1 + SL_PCT)
        
        liq_price = calculate_liquidation_price(entry_price, signal, LEVERAGE)
        
        pos = Position(
            entry_idx=i + 1,
            entry_price=entry_price,
            signal=signal,
            size_usd=final_size_usd,
            tp_price=tp_price,
            sl_price=sl_price,
            liq_price=liq_price,
            entry_bar=i + 1,
            # Сохраняем метрики
            predicted_mfe=mfe_prediction,
            ev=ev_pct,
            size_multiplier=conf_multiplier
        )
        active_positions.append(pos)
    
    # Закрываем оставшиеся позиции в конце
    last_candle = df.iloc[-1]
    for pos in active_positions:
        pnl_pct = (last_candle['close'] - pos.entry_price) / pos.entry_price * pos.signal
        pnl_usd = pos.size_usd * pnl_pct - calculate_fees(pos.size_usd)
        
        # Для end_of_data считаем как timeout
        trades.append(TradeResult(
            entry_idx=pos.entry_idx,
            exit_idx=len(df) - 1,
            signal=pos.signal,
            entry_price=pos.entry_price,
            exit_price=last_candle['close'],
            size_usd=pos.size_usd,
            pnl_usd=pnl_usd,
            pnl_pct=pnl_pct,
            exit_type='end_of_data',
            bars_held=len(df) - 1 - pos.entry_idx,
            predicted_mfe=pos.predicted_mfe,
            ev=pos.ev,
            size_multiplier=pos.size_multiplier,
            tp_sl_ratio=abs(pos.tp_price - pos.entry_price) / abs(pos.sl_price - pos.entry_price)
        ))
        balance += pnl_usd
        balance_history.append(balance)
    
    return trades, balance_history


def summarize_results(trades: List[TradeResult], balance_history: List[float]) -> dict:
    """Сводные метрики бектеста"""
    if not trades:
        return {
            'total_trades': 0,
            'win_rate': 0.0,
            'total_pnl': 0.0,
            'final_balance': balance_history[-1] if balance_history else INITIAL_BALANCE,
        }
    
    wins = sum(1 for t in trades if t.pnl_usd > 0)
    total = len(trades)
    total_pnl = sum(t.pnl_usd for t in trades)
    
    return {
        'total_trades': total,
        'win_rate': wins / total if total > 0 else 0.0,
        'total_pnl': total_pnl,
        'final_balance': balance_history[-1] if balance_history else INITIAL_BALANCE,
    }


def print_results(
    trades: List[TradeResult],
    balance_history: List[float],
    threshold_long: float,
    threshold_short: float
):
    """Выводит результаты бектеста"""
    if not trades:
        print("Нет сделок! Возможно, EV фильтр слишком строгий или порог высок.")
        return
    
    exits = {'tp': 0, 'sl': 0, 'timeout': 0, 'liquidation': 0, 'end_of_data': 0}
    for t in trades:
        exits[t.exit_type] += 1
    
    wins = sum(1 for t in trades if t.pnl_usd > 0)
    losses = sum(1 for t in trades if t.pnl_usd <= 0)
    total = len(trades)
    
    total_pnl = sum(t.pnl_usd for t in trades)
    
    # Дополнительная статистика
    avg_ev = np.mean([t.ev for t in trades])
    avg_mfe_pred = np.mean([t.predicted_mfe for t in trades])
    avg_multiplier = np.mean([t.size_multiplier for t in trades])
    avg_tp_sl = np.mean([t.tp_sl_ratio for t in trades])
    
    print("=" * 50)
    print(f"РЕЗУЛЬТАТЫ БЕКТЕСТА (ML Enhanced)")
    print("=" * 50)
    print(f"\n📊 ПАРАМЕТРЫ:")
    print(f"   Dynamic TP Cap: {TP_CAP_ATR_MULT} ATR")
    print(f"   Фиксированный SL: {SL_PCT*100:.1f}%")
    print(f"   EV Filter: {'ON' if USE_EV_FILTER else 'OFF'}")
    print(f"   MFE Filter: {'ON' if USE_MFE_FILTER else 'OFF'}")
    print(f"   Threshold LONG:  {threshold_long:.2f}")
    print(f"   Threshold SHORT: {threshold_short:.2f}")
    
    print(f"\n📈 СТАТИСТИКА:")
    print(f"   Всего сделок: {total}")
    print(f"   Win Rate: {wins/total*100:.1f}%")
    print(f"   Avg EV (predicted): {avg_ev*100:.2f}%")
    print(f"   Avg MFE (predicted): {avg_mfe_pred*100:.2f}%")
    print(f"   Avg Size Multiplier: {avg_multiplier:.2f}x")
    print(f"   Avg TP/SL Ratio: {avg_tp_sl:.2f}")

    print(f"\n💰 P&L:")
    print(f"   Начальный баланс: ${INITIAL_BALANCE:.2f}")
    print(f"   Конечный баланс: ${balance_history[-1]:.2f}")
    print(f"   Общий P&L: ${total_pnl:.2f} ({total_pnl/INITIAL_BALANCE*100:.1f}%)")
    
    print(f"\n🎯 ТИПЫ ВЫХОДА:")
    for k, v in exits.items():
        if v > 0:
            print(f"   {k.upper()}: {v} ({v/total*100:.1f}%)")
    
    print("=" * 50)


# ==================== MAIN ====================
def main():
    print("=== ЗАПУСК НА РЕАЛЬНЫХ ДАННЫХ ===")
    
    # 1. Загрузка данных
    # Убедитесь, что файл лежит рядом со скриптом
    filename = "ml_dataset_v3_mfe.csv" 
    print(f"Загрузка данных из {filename}...")
    
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"❌ Ошибка: Файл {filename} не найден!")
        return

    # 2. Подготовка ATR (если его нет в CSV)
    if 'atr' not in df.columns:
        print("Расчет ATR...")
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean().bfill()

    # 3. Подготовка тестовой выборки (последние 15%)
    split_idx = int(len(df) * 0.85)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    
    # Подготовка фичей для модели (исключаем лишнее)
    EXCLUDE = ['symbol', 'timeframe', 'open_time', 'open', 'high', 'low', 'close', 
               'volume', 'taker_buy_vol', 'target_mfe', 'target_mae', 'target_label', 
               'target_return', 'atr'] # atr тоже исключаем из фичей, если модель на нем не училась
    
    features = [c for c in df.columns if c not in EXCLUDE]
    X_test = test_df[features]
    
    # Обработка категориальных признаков (если есть)
    if 'symbol_code' in X_test.columns:
        X_test = X_test.copy()
        X_test['symbol_code'] = X_test['symbol_code'].astype('category')

    # 3.1 Фильтрация по датам (если заданы)
    if SIM_START_DATE and not USE_ROLLING_WINDOWS:
        print(f"Применяем фильтр по дате: {SIM_START_DATE} -> {SIM_END_DATE if SIM_END_DATE else 'Kind of Magic'}")
        
        # Конвертируем open_time в datetime для удобства фильтрации
        # Мы делаем это на копии чтобы не ломать индексы/типы если они важны
        # но test_df это уже копия.
        
        # В dataset.py open_time это ms timestamp
        dt_series = pd.to_datetime(test_df['open_time'], unit='ms')
        
        start_dt = pd.Timestamp(SIM_START_DATE)
        mask = dt_series >= start_dt
        
        if SIM_END_DATE:
            end_dt = pd.Timestamp(SIM_END_DATE)
            mask = mask & (dt_series < end_dt)
            
        test_df = test_df[mask].reset_index(drop=True)
        
        if len(test_df) == 0:
            print("❌ Ошибка: В выбранном периоде нет данных!")
            return
            
        # Обновляем X_test соответственно
        X_test = test_df[features]
        if 'symbol_code' in X_test.columns:
            X_test = X_test.copy()
            X_test['symbol_code'] = X_test['symbol_code'].astype('category')
            
        print(f"Выбрано {len(test_df)} свечей для тестирования.")

    # 4. Загрузка моделей и предсказание
    print("Загрузка моделей...")
    try:
        models_dir = Path("models")
        meta_path = models_dir / "metadata_latest.json"
        meta = None
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        
        # Загрузка регрессора
        with open(models_dir / "regressor_latest.pkl", "rb") as f:
            reg = pickle.load(f)
        
        # Бинарные модели, если доступны
        use_binary = False
        thr_long = THRESHOLD
        thr_short = THRESHOLD
        if USE_BINARY_MODELS:
            long_path = models_dir / "classifier_long_latest.pkl"
            short_path = models_dir / "classifier_short_latest.pkl"
            if long_path.exists() and short_path.exists() and meta and meta.get('binary_metrics'):
                with open(long_path, "rb") as f:
                    clf_long = pickle.load(f)
                with open(short_path, "rb") as f:
                    clf_short = pickle.load(f)
                use_binary = True
                thr_long = meta['binary_metrics'].get('long', {}).get('threshold', THRESHOLD)
                thr_short = meta['binary_metrics'].get('short', {}).get('threshold', THRESHOLD)
            else:
                use_binary = False
        
        if not use_binary:
            # Загрузка мультиклассового классификатора
            with open(models_dir / "classifier_latest.pkl", "rb") as f:
                clf = pickle.load(f)
        
        print("Генерация прогнозов...")
        if use_binary:
            prob_long = clf_long.predict_proba(X_test)[:, 1]
            prob_short = clf_short.predict_proba(X_test)[:, 1]
        else:
            probs = clf.predict_proba(X_test)
            prob_short = probs[:, 0]
            prob_long = probs[:, 2]
        
        # MFE (N,) -> Ожидаемое движение в долях (напр. 0.012)
        pred_mfe = reg.predict(X_test)
        if hasattr(pred_mfe, 'flatten'):
            pred_mfe = pred_mfe.flatten()
            
    except FileNotFoundError as e:
        print(f"❌ Ошибка загрузки моделей: {e}")
        print("Убедитесь, что папка models/ существует и содержит .pkl файлы")
        return

    # 5. Запуск бектеста
    if USE_ROLLING_WINDOWS:
        print("Режим rolling windows включен")
        dt_series = pd.to_datetime(test_df['open_time'], unit='ms')
        start_dt = dt_series.min()
        end_dt = dt_series.max()
        
        windows = []
        cur_start = start_dt
        while cur_start + pd.Timedelta(days=ROLLING_DAYS) <= end_dt and len(windows) < MAX_WINDOWS:
            cur_end = cur_start + pd.Timedelta(days=ROLLING_DAYS)
            windows.append((cur_start, cur_end))
            cur_start = cur_start + pd.Timedelta(days=ROLLING_STEP_DAYS)
        
        if not windows:
            print("❌ Недостаточно данных для rolling windows")
            return
        
        for ws, we in windows:
            mask = (dt_series >= ws) & (dt_series < we)
            window_df = test_df[mask].reset_index(drop=True)
            if len(window_df) < HORIZON + 2:
                continue
            
            print(f"\n--- Период: {ws.date()} -> {we.date()} | {len(window_df)} свечей ---")
            
            if RUN_THRESHOLD_GRID:
                best = None
                for thr in THRESHOLD_GRID:
                    trades, balance_history = run_backtest(
                        window_df, prob_long[mask], prob_short[mask], pred_mfe[mask],
                        thr, thr, USE_EV_FILTER, USE_MFE_FILTER
                    )
                    stats = summarize_results(trades, balance_history)
                    if best is None or stats['total_pnl'] > best['total_pnl']:
                        best = {**stats, 'threshold': thr}
                
                print(f"Лучший threshold: {best['threshold']:.2f} | "
                      f"PnL: {best['total_pnl']:.2f} | "
                      f"WinRate: {best['win_rate']*100:.1f}% | "
                      f"Trades: {best['total_trades']}")
            else:
                trades, balance_history = run_backtest(
                    window_df, prob_long[mask], prob_short[mask], pred_mfe[mask],
                    thr_long, thr_short, USE_EV_FILTER, USE_MFE_FILTER
                )
                stats = summarize_results(trades, balance_history)
                print(f"Threshold {THRESHOLD:.2f} | "
                      f"PnL: {stats['total_pnl']:.2f} | "
                      f"WinRate: {stats['win_rate']*100:.1f}% | "
                      f"Trades: {stats['total_trades']}")
    else:
        print(f"Старт симуляции на {len(test_df)} свечах...")
        trades, balance_history = run_backtest(
            test_df, prob_long, prob_short, pred_mfe,
            thr_long, thr_short, USE_EV_FILTER, USE_MFE_FILTER
        )
        
        print_results(trades, balance_history, thr_long, thr_short)
if __name__ == "__main__":
    main()