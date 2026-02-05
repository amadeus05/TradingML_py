"""
LightGBM Training Pipeline для торговой стратегии
- Классификатор: предсказание target_label (1=LONG, 0=NEUTRAL, -1=SHORT)
- Регрессор: предсказание target_return (log return на следующей свече)

ИСПРАВЛЕНИЯ:
1. Добавлен SMOTE для балансировки классов
2. Улучшена стратегия валидации
3. Добавлена возможность двухэтапного обучения (опционально)
"""

import logging
import pickle
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score,
    mean_squared_error, mean_absolute_error, r2_score
)
import optuna

# ИСПРАВЛЕНИЕ: Добавлен импорт SMOTE
from imblearn.over_sampling import SMOTE

# ================= LOGGING =====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ================= CONFIG ======================
DATASET_PATH = "ml_dataset_v3_mfe.csv"
MODELS_DIR = Path("models")
RANDOM_STATE = 42

# ИСПРАВЛЕНИЕ: SMOTE отключен по умолчанию для time-series
USE_SMOTE = False
SMOTE_STRATEGY = 'not majority'  # Увеличиваем только LONG и SHORT, не трогая NEUTRAL

# Бинарные модели (LONG/SHORT отдельно)
USE_BINARY_CLASSIFIERS = True
BINARY_THRESHOLD_METRIC = 'f1'  # 'f1' или 'precision'
BINARY_THRESHOLD_MIN_POS_RATIO = 0.01
BINARY_THRESHOLD_GRID = np.linspace(0.30, 0.70, 41)

# Признаки для обучения (исключаем таргеты и служебные колонки)
EXCLUDE_COLS = [
    'symbol', 'timeframe', 'open_time', 'open', 'high', 'low', 'close', 'volume', 'taker_buy_vol',
    'target_mfe', 'target_mae', 'target_label', 'target_return', 'atr'
]

# Параметры валидации
N_SPLITS = 5
TEST_SIZE_RATIO = 0.15  # 15% данных на финальный тест

# Optuna
N_TRIALS = 50
OPTUNA_TIMEOUT = 600  # 10 минут максимум

# ================= DATA LOADING ================
def load_data(path: str) -> pd.DataFrame:
    """Загрузка и базовая валидация данных"""
    logger.info(f"Загрузка данных из {path}...")
    df = pd.read_csv(path)
    
    logger.info(f"Загружено {len(df)} строк, {df.shape[1]} колонок")
    if not df.empty:
        logger.info(f"Период: {pd.to_datetime(df['open_time'].min(), unit='ms')} - {pd.to_datetime(df['open_time'].max(), unit='ms')}")
        if 'symbol_code' in df.columns:
            logger.info(f"Символы: {df['symbol_code'].unique()}")
    
    # Сортировка по времени (критично для time-series split)
    df = df.sort_values('open_time').reset_index(drop=True)
    
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Подготовка признаков"""
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    logger.info(f"Используемые признаки ({len(feature_cols)}): {feature_cols}")
    
    X = df[feature_cols].copy()
    
    # === ИСПРАВЛЕНИЕ: Явное указание категориальных признаков ===
    if 'symbol_code' in X.columns:
        X['symbol_code'] = X['symbol_code'].astype('category')
        logger.info("Колонка symbol_code приведена к типу category")
    
    # Проверка на NaN/Inf
    if X.isnull().any().any():
        nan_cols = X.columns[X.isnull().any()].tolist()
        logger.warning(f"Обнаружены NaN в колонках: {nan_cols}")
        X = X.fillna(0)
    
    if np.isinf(X.values).any():
        logger.warning("Обнаружены Inf значения, заменяем на 0")
        X = X.replace([np.inf, -np.inf], 0)
    
    return X, feature_cols


# ================= SMOTE HELPER ================
def apply_smote(X, y, strategy='not majority'):
    """
    ИСПРАВЛЕНИЕ: Применение SMOTE для балансировки классов
    
    Args:
        X: признаки
        y: метки (должны быть 0, 1, 2)
        strategy: стратегия передискретизации
            'not majority' - увеличивает только миноритарные классы
            'all' - делает все классы равными по размеру
    """
    logger.info("Применение SMOTE для балансировки классов...")
    
    # Проверяем распределение ДО SMOTE
    unique, counts = np.unique(y, return_counts=True)
    logger.info(f"Распределение классов ДО SMOTE: {dict(zip(unique, counts))}")
    
    # SMOTE работает только с числовыми данными, поэтому преобразуем категориальные
    X_numeric = X.copy()
    if 'symbol_code' in X_numeric.columns:
        X_numeric['symbol_code'] = X_numeric['symbol_code'].cat.codes
    
    # Применяем SMOTE
    smote = SMOTE(sampling_strategy=strategy, random_state=RANDOM_STATE, k_neighbors=5)
    
    try:
        X_resampled, y_resampled = smote.fit_resample(X_numeric, y)
        
        # Восстанавливаем категориальный тип для symbol_code
        if 'symbol_code' in X.columns:
            X_resampled['symbol_code'] = pd.Categorical.from_codes(
                X_resampled['symbol_code'].astype(int),
                categories=X['symbol_code'].cat.categories
            )
        
        # Проверяем распределение ПОСЛЕ SMOTE
        unique, counts = np.unique(y_resampled, return_counts=True)
        logger.info(f"Распределение классов ПОСЛЕ SMOTE: {dict(zip(unique, counts))}")
        
        # Преобразуем обратно в DataFrame/Series для совместимости
        X_resampled = pd.DataFrame(X_resampled, columns=X.columns)
        y_resampled = pd.Series(y_resampled)
        
        return X_resampled, y_resampled
        
    except Exception as e:
        logger.warning(f"SMOTE не применен: {e}")
        logger.warning("Продолжаем без SMOTE...")
        return X, y


# ================= THRESHOLD CALIBRATION =========
def calibrate_threshold(y_true, prob, metric='f1', min_pos_ratio=BINARY_THRESHOLD_MIN_POS_RATIO):
    """Подбор порога по валидации для бинарной модели"""
    min_pos = max(1, int(len(y_true) * min_pos_ratio))
    best_thr = 0.5
    best_score = -1.0
    best_stats = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'pos': 0}
    
    for thr in BINARY_THRESHOLD_GRID:
        y_pred = (prob >= thr).astype(int)
        pos = int(y_pred.sum())
        if pos < min_pos:
            continue
        
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        score = f1 if metric == 'f1' else precision
        if score > best_score:
            best_score = score
            best_thr = float(thr)
            best_stats = {'precision': precision, 'recall': recall, 'f1': f1, 'pos': pos}
    
    return best_thr, best_stats


# ================= OPTUNA OPTIMIZATION =========
def optimize_classifier(X_train, y_train, use_smote=USE_SMOTE, n_trials: int = N_TRIALS) -> dict:
    """Оптимизация гиперпараметров классификатора"""
    
    def objective(trial):
        params = {
            'objective': 'multiclass',
            'num_class': 3,
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': RANDOM_STATE,
            
            # === ЖЕСТКО УСТАНОВЛЕНО: 'class_weight': 'balanced' ===
            'class_weight': 'balanced',
            
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }
        
        # Увеличили early_stopping_rounds
        early_stopping_rounds = 100
        
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            # ИСПРАВЛЕНИЕ: Применяем SMOTE только на train, не на validation
            if use_smote:
                X_tr, y_tr = apply_smote(X_tr, y_tr, strategy=SMOTE_STRATEGY)
            
            model = lgb.LGBMClassifier(**params)
            
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds, verbose=False)
                ]
            )
            
            y_pred = model.predict(X_val)
            # === ОПТИМИЗИРУЕМ F1 MACRO (для редких классов) ===
            score = f1_score(y_val, y_pred, average='macro')
            scores.append(score)
        
        return np.mean(scores)
    
    logger.info("Запуск оптимизации классификатора (F1 Macro, Balanced)...")
    study = optuna.create_study(direction='maximize', study_name='classifier')
    study.optimize(objective, n_trials=n_trials, timeout=OPTUNA_TIMEOUT, show_progress_bar=True)
    
    logger.info(f"Лучший F1 Macro: {study.best_value:.4f}")
    logger.info(f"Лучшие параметры: {study.best_params}")
    
    # Добавляем принудительно balanced в лучшие параметры
    best_params = study.best_params.copy()
    best_params['class_weight'] = 'balanced'
    
    return best_params


def optimize_regressor(X_train, y_train, n_trials: int = N_TRIALS) -> dict:
    """Оптимизация гиперпараметров регрессора"""
    
    def objective(trial):
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': RANDOM_STATE,
            
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        }
        
        tscv = TimeSeriesSplit(n_splits=3)
        scores = []
        
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            model = lgb.LGBMRegressor(**params)
            
            # === ИСПРАВЛЕНИЕ: Убран LightGBMPruningCallback ===
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[
                    lgb.early_stopping(50, verbose=False)
                ]
            )
            
            y_pred = model.predict(X_val)
            # Используем отрицательный RMSE (чтобы максимизировать)
            score = -np.sqrt(mean_squared_error(y_val, y_pred))
            scores.append(score)
        
        return np.mean(scores)
    
    logger.info("Запуск оптимизации регрессора...")
    study = optuna.create_study(direction='maximize', study_name='regressor')
    study.optimize(objective, n_trials=n_trials, timeout=OPTUNA_TIMEOUT, show_progress_bar=True)
    
    logger.info(f"Лучший RMSE: {-study.best_value:.6f}")
    logger.info(f"Лучшие параметры: {study.best_params}")
    
    return study.best_params


# ================= TRAINING ====================
def train_classifier(X_train, y_train, X_test, y_test, params: dict = None, use_smote=USE_SMOTE):
    """Обучение финальной модели классификатора"""
    
    base_params = {
        'objective': 'multiclass',
        'num_class': 3,
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'random_state': RANDOM_STATE,
        'n_estimators': 1000, # Увеличили для Early Stopping
        'learning_rate': 0.05,
        'max_depth': 8,
        'num_leaves': 64,
    }
    
    if params:
        base_params.update(params)
    
    logger.info("Обучение классификатора...")
    
    # Разбиваем train на train/val для early stopping (чтобы не переобучиться на всем train)
    split_idx = int(len(X_train) * 0.90) # 90% train, 10% val внутри train
    X_tr, X_val = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
    y_tr, y_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]
    
    # ИСПРАВЛЕНИЕ: Применяем SMOTE только на train части
    if use_smote:
        X_tr, y_tr = apply_smote(X_tr, y_tr, strategy=SMOTE_STRATEGY)
    
    model = lgb.LGBMClassifier(**base_params)
    
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )
    
    # Метрики на отложенном тесте (Test Set)
    y_pred = model.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
    }
    
    logger.info("=" * 50)
    logger.info("КЛАССИФИКАТОР - Результаты на тесте:")
    logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    logger.info(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    logger.info("=" * 50)
    
    logger.info("\nClassification Report:")
    # Помним, что метки 0, 1, 2. После маппинга: 0=SHORT, 1=NEUTRAL, 2=LONG
    print(classification_report(y_test, y_pred, target_names=['SHORT (-1)', 'NEUTRAL (0)', 'LONG (1)'], zero_division=0))
    
    # ИСПРАВЛЕНИЕ: Добавлена матрица ошибок для лучшего анализа
    logger.info("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"\n{cm}")
    logger.info("Строки - истинные классы, Столбцы - предсказанные")
    logger.info("Порядок: SHORT (0), NEUTRAL (1), LONG (2)")
    
    return model, metrics


def train_binary_classifier(
    X_train,
    y_train,
    X_test,
    y_test,
    label_name: str,
    params: dict = None
):
    """Обучение бинарной модели (LONG/SHORT) + автокалибровка порога"""
    base_params = {
        'objective': 'binary',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'random_state': RANDOM_STATE,
        'n_estimators': 1000,
        'learning_rate': 0.05,
        'max_depth': 8,
        'num_leaves': 64,
        'class_weight': 'balanced'
    }
    
    if params:
        base_params.update(params)
    
    logger.info(f"Обучение бинарного классификатора ({label_name})...")
    
    split_idx = int(len(X_train) * 0.90)
    X_tr, X_val = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
    y_tr, y_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]
    
    model = lgb.LGBMClassifier(**base_params)
    
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )
    
    # Калибруем порог на валидации
    val_prob = model.predict_proba(X_val)[:, 1]
    best_thr, thr_stats = calibrate_threshold(
        y_val, val_prob, metric=BINARY_THRESHOLD_METRIC
    )
    
    # Метрики на тесте
    test_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (test_prob >= best_thr).astype(int)
    
    metrics = {
        'threshold': best_thr,
        'threshold_metric': BINARY_THRESHOLD_METRIC,
        'threshold_stats': thr_stats,
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'pos_predicted': int(y_pred.sum()),
        'pos_support': int(y_test.sum())
    }
    
    logger.info("=" * 50)
    logger.info(f"БИНАРНЫЙ КЛАССИФИКАТОР ({label_name}) - Результаты на тесте:")
    logger.info(f"  Threshold: {best_thr:.3f} (metric={BINARY_THRESHOLD_METRIC})")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  F1:        {metrics['f1']:.4f}")
    logger.info("=" * 50)
    
    return model, metrics


def train_regressor(X_train, y_train, X_test, y_test, params: dict = None):
    """Обучение финальной модели регрессора"""
    
    base_params = {
        'objective': 'regression',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'random_state': RANDOM_STATE,
        'n_estimators': 1000,
        'learning_rate': 0.05,
        'max_depth': 8,
        'num_leaves': 64,
    }
    
    if params:
        base_params.update(params)
    
    logger.info("Обучение регрессора...")
    model = lgb.LGBMRegressor(**base_params)
    
    # Разбиваем train на train/val
    split_idx = int(len(X_train) * 0.90)
    X_tr, X_val = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
    y_tr, y_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]
    
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )
    
    y_pred = model.predict(X_test)
    
    metrics = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred),
    }
    
    logger.info("=" * 50)
    logger.info("РЕГРЕССОР - Результаты на тесте:")
    logger.info(f"  RMSE: {metrics['rmse']:.6f}")
    logger.info(f"  MAE:  {metrics['mae']:.6f}")
    logger.info(f"  R²:   {metrics['r2']:.4f}")
    logger.info("=" * 50)
    
    # ИСПРАВЛЕНИЕ: Добавлена дополнительная статистика для регрессора
    logger.info("\nДополнительная статистика регрессора:")
    logger.info(f"  Средняя ошибка (bias): {np.mean(y_pred - y_test):.6f}")
    logger.info(f"  Median Absolute Error: {np.median(np.abs(y_pred - y_test)):.6f}")
    logger.info(f"  95-й процентиль ошибки: {np.percentile(np.abs(y_pred - y_test), 95):.6f}")
    
    return model, metrics


# ================= FEATURE IMPORTANCE ==========
def analyze_feature_importance(model, feature_names: list, model_name: str):
    """Анализ важности признаков"""
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    logger.info(f"\n{model_name} - Топ-10 признаков по важности:")
    for i, row in importance.head(10).iterrows():
        logger.info(f"  {row['feature']}: {row['importance']}")
    
    return importance


# ================= SAVE/LOAD ===================
def save_models(
    classifier,
    regressor,
    feature_cols: list,
    clf_metrics: dict,
    reg_metrics: dict,
    binary_models: dict | None = None,
    binary_metrics: dict | None = None
):
    """Сохранение моделей и метаданных"""
    MODELS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Сохраняем модели
    clf_path = MODELS_DIR / f"classifier_{timestamp}.pkl"
    reg_path = MODELS_DIR / f"regressor_{timestamp}.pkl"
    
    with open(clf_path, 'wb') as f:
        pickle.dump(classifier, f)
    with open(reg_path, 'wb') as f:
        pickle.dump(regressor, f)
    
    binary_paths = {}
    if binary_models:
        for name, model in binary_models.items():
            path = MODELS_DIR / f"{name}_{timestamp}.pkl"
            with open(path, 'wb') as f:
                pickle.dump(model, f)
            binary_paths[name] = str(path)
    
    # Сохраняем метаданные
    metadata = {
        'timestamp': timestamp,
        'feature_cols': feature_cols,
        # === ВАЖНО: Карта классов для бота ===
        'label_mapping': {
            '0': 'SHORT',
            '1': 'NEUTRAL',
            '2': 'LONG'
        },
        'classifier_metrics': clf_metrics,
        'regressor_metrics': reg_metrics,
        'classifier_path': str(clf_path),
        'regressor_path': str(reg_path),
        'binary_models': binary_paths if binary_paths else None,
        'binary_metrics': binary_metrics,
        # ИСПРАВЛЕНИЕ: Добавляем информацию о настройках обучения
        'training_config': {
            'use_smote': USE_SMOTE,
            'smote_strategy': SMOTE_STRATEGY if USE_SMOTE else None,
            'use_binary_classifiers': USE_BINARY_CLASSIFIERS,
            'binary_threshold_metric': BINARY_THRESHOLD_METRIC if USE_BINARY_CLASSIFIERS else None,
            'test_size_ratio': TEST_SIZE_RATIO,
            'n_trials': N_TRIALS,
            'random_state': RANDOM_STATE
        }
    }
    
    meta_path = MODELS_DIR / f"metadata_{timestamp}.json"
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    # Сохраняем "latest" ссылки
    with open(MODELS_DIR / "classifier_latest.pkl", 'wb') as f:
        pickle.dump(classifier, f)
    with open(MODELS_DIR / "regressor_latest.pkl", 'wb') as f:
        pickle.dump(regressor, f)
    
    if binary_models:
        for name, model in binary_models.items():
            with open(MODELS_DIR / f"{name}_latest.pkl", 'wb') as f:
                pickle.dump(model, f)
    with open(MODELS_DIR / "metadata_latest.json", 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Модели сохранены в {MODELS_DIR}/")
    logger.info(f"  Классификатор: {clf_path}")
    logger.info(f"  Регрессор: {reg_path}")
    logger.info(f"  Метаданные: {meta_path}")


# ================= MAIN ========================
def main(optimize: bool = True, use_smote: bool = USE_SMOTE):
    """
    Основной пайплайн обучения
    
    Args:
        optimize: Запускать ли оптимизацию Optuna (долго, но лучше результаты)
        use_smote: Использовать ли SMOTE для балансировки классов
    """
    # 1. Загрузка данных
    df = load_data(DATASET_PATH)
    
    # 2. Подготовка признаков
    X, feature_cols = prepare_features(df)
    y_label = df['target_label'].copy()
    
    # === ИСПРАВЛЕНИЕ: Регрессор теперь учим на target_mfe (потенциал движения) ===
    # Если в dataset.py мы его уже присвоили в target_return, то ок.
    # Но для надежности берем target_mfe, если он есть
    if 'target_mfe' in df.columns:
        y_return = df['target_mfe'].copy()
        logger.info("Регрессор будет обучаться на target_mfe (Maximum Favorable Excursion)")
    else:
        y_return = df['target_return'].copy()
        logger.warning("target_mfe не найден! Используется target_return.")
    
    # Важно: приводим метки к 0, 1, 2 для LightGBM
    # Исходные: -1 (Short), 0 (Neutral), 1 (Long)
    # Станут: 0 (Short), 1 (Neutral), 2 (Long)
    y_label_mapped = y_label + 1
    
    # ИСПРАВЛЕНИЕ: Логируем распределение классов ДО разделения
    logger.info("\nРаспределение классов в полном датасете:")
    unique, counts = np.unique(y_label_mapped, return_counts=True)
    for cls, cnt in zip(unique, counts):
        cls_name = ['SHORT', 'NEUTRAL', 'LONG'][cls]
        logger.info(f"  {cls_name} ({cls}): {cnt} ({cnt/len(y_label_mapped)*100:.1f}%)")
    
    # 3. Разделение на train/test (по времени!)
    split_idx = int(len(X) * (1 - TEST_SIZE_RATIO))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_label_train, y_label_test = y_label_mapped.iloc[:split_idx], y_label_mapped.iloc[split_idx:]
    y_return_train, y_return_test = y_return.iloc[:split_idx], y_return.iloc[split_idx:]
    
    logger.info(f"\nTrain: {len(X_train)} строк, Test: {len(X_test)} строк")
    logger.info(f"Train период: до {pd.to_datetime(df['open_time'].iloc[split_idx], unit='ms')}")
    logger.info(f"Test период: с {pd.to_datetime(df['open_time'].iloc[split_idx], unit='ms')}")
    
    # ИСПРАВЛЕНИЕ: Логируем распределение в train и test
    logger.info("\nРаспределение классов в Train:")
    unique, counts = np.unique(y_label_train, return_counts=True)
    for cls, cnt in zip(unique, counts):
        cls_name = ['SHORT', 'NEUTRAL', 'LONG'][cls]
        logger.info(f"  {cls_name} ({cls}): {cnt} ({cnt/len(y_label_train)*100:.1f}%)")
    
    logger.info("\nРаспределение классов в Test:")
    unique, counts = np.unique(y_label_test, return_counts=True)
    for cls, cnt in zip(unique, counts):
        cls_name = ['SHORT', 'NEUTRAL', 'LONG'][cls]
        logger.info(f"  {cls_name} ({cls}): {cnt} ({cnt/len(y_label_test)*100:.1f}%)")
    
    # 4. Оптимизация (опционально)
    clf_params = None
    reg_params = None
    
    if optimize:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        clf_params = optimize_classifier(X_train, y_label_train, use_smote=use_smote, n_trials=N_TRIALS)
        
        # Для оптимизации регрессора тоже используем фильтрованные данные
        train_mask = y_label_train != 1 # 1 is Neutral
        X_train_reg_opt = X_train[train_mask]
        y_return_train_opt = y_return_train[train_mask]
        
        reg_params = optimize_regressor(X_train_reg_opt, y_return_train_opt, n_trials=N_TRIALS)
    
    # 5. Обучение финальных моделей
    classifier, clf_metrics = train_classifier(
        X_train, y_label_train, X_test, y_label_test, clf_params, use_smote=use_smote
    )

    # 5.1 Бинарные модели (LONG/SHORT отдельно)
    binary_models = None
    binary_metrics = None
    if USE_BINARY_CLASSIFIERS:
        y_long = (y_label == 1).astype(int)
        y_short = (y_label == -1).astype(int)
        
        y_long_train, y_long_test = y_long.iloc[:split_idx], y_long.iloc[split_idx:]
        y_short_train, y_short_test = y_short.iloc[:split_idx], y_short.iloc[split_idx:]
        
        clf_long, metrics_long = train_binary_classifier(
            X_train, y_long_train, X_test, y_long_test, label_name='LONG'
        )
        clf_short, metrics_short = train_binary_classifier(
            X_train, y_short_train, X_test, y_short_test, label_name='SHORT'
        )
        
        binary_models = {
            'classifier_long': clf_long,
            'classifier_short': clf_short
        }
        binary_metrics = {
            'long': metrics_long,
            'short': metrics_short
        }
    
    # === ФИЛЬТРАЦИЯ ДЛЯ РЕГРЕССОРА (Только движения) ===
    # Обучаем только на тех примерах, где был вход (label != 0)
    train_mask = y_label_train != 1 # 1 is Neutral (mapped from 0)
    
    X_train_reg = X_train[train_mask]
    y_return_train_reg = y_return_train[train_mask]
    
    # === ВАЖНО: ТЕСТОВЫЙ НАБОР ТОЖЕ ФИЛЬТРУЕМ ===
    test_mask = y_label_test != 1
    X_test_reg = X_test[test_mask]
    y_return_test_reg = y_return_test[test_mask]
    
    logger.info(f"\nРегрессор: Train {len(X_train_reg)}, Test {len(X_test_reg)} (исключены NEUTRAL)")
    
    regressor, reg_metrics = train_regressor(
        X_train_reg, y_return_train_reg, X_test_reg, y_return_test_reg, reg_params
    )
    
    # 6. Анализ важности признаков
    clf_importance = analyze_feature_importance(classifier, feature_cols, "Классификатор")
    reg_importance = analyze_feature_importance(regressor, feature_cols, "Регрессор")
    
    # 7. Сохранение
    save_models(
        classifier,
        regressor,
        feature_cols,
        clf_metrics,
        reg_metrics,
        binary_models=binary_models,
        binary_metrics=binary_metrics
    )
    
    logger.info("\n" + "=" * 50)
    logger.info("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    logger.info("=" * 50)
    
    return classifier, regressor


# ================= CLI =========================
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='LightGBM Training Pipeline')
    parser.add_argument('--no-optimize', action='store_true', 
                        help='Пропустить оптимизацию Optuna (быстрее, но хуже результаты)')
    parser.add_argument('--trials', type=int, default=N_TRIALS,
                        help=f'Количество trials для Optuna (default: {N_TRIALS})')
    parser.add_argument('--no-smote', action='store_true',
                        help='Отключить SMOTE балансировку классов')
    
    args = parser.parse_args()
    
    if args.trials != N_TRIALS:
        N_TRIALS = args.trials
    
    use_smote_flag = not args.no_smote
    
    main(optimize=not args.no_optimize, use_smote=use_smote_flag)