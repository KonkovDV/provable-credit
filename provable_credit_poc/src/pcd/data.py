"""Загрузка и очистка GiveMeSomeCredit (OpenML 46929, Kaggle 2011)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RENAME = {
    "RevolvingUtilizationOfUnsecuredLines": "util",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "dpd30",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "income",
    "NumberOfOpenCreditLinesAndLoans": "open_lines",
    "NumberOfTimes90DaysLate": "dpd90",
    "NumberRealEstateLoansOrLines": "re_lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "dpd60",
    "NumberOfDependents": "dependents",
}
TARGET_RAW = "FinancialDistressNextTwoYears"
FEATURES = ["util", "age", "dpd30", "dpd60", "dpd90", "debt_ratio", "income",
            "open_lines", "re_lines", "dependents"]

# Экономическая логика (направление риска): +1 риск растёт с признаком, -1 убывает,
# 0 -- без ограничения (у числа кредитных линий и ипотек U-образная связь с риском).
MONOTONE = {"util": 1, "age": -1, "dpd30": 1, "dpd60": 1, "dpd90": 1,
            "debt_ratio": 1, "income": -1, "open_lines": 0, "re_lines": 0,
            "dependents": 0}

RU_NAMES = {
    "util": "утилизация возобновляемых лимитов",
    "age": "возраст",
    "dpd30": "число просрочек 30-59 дней",
    "dpd60": "число просрочек 60-89 дней",
    "dpd90": "число просрочек 90+ дней",
    "debt_ratio": "долговая нагрузка (аналог ПДН)",
    "income": "ежемесячный доход",
    "open_lines": "число открытых кредитов и карт",
    "re_lines": "число ипотек и залоговых кредитов",
    "dependents": "число иждивенцев",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gmsc(path: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    df = pd.read_parquet(path)
    y = (df[TARGET_RAW].astype(str) == "Yes").astype(int).to_numpy()
    X = df.rename(columns=RENAME)[FEATURES].astype(float).copy()
    notes = {}
    # 96/98 -- служебные коды, а не реальные счётчики просрочек
    special = (X["dpd30"] >= 90) | (X["dpd60"] >= 90) | (X["dpd90"] >= 90)
    notes["dpd_special_codes_rows"] = int(special.sum())
    for c in ("dpd30", "dpd60", "dpd90"):
        X.loc[X[c] >= 90, c] = np.nan
    # утилизация выше 1000% -- ошибки данных
    bad_util = X["util"] > 10
    notes["util_gt_10_rows"] = int(bad_util.sum())
    X.loc[bad_util, "util"] = np.nan
    # без дохода поле DebtRatio в исходнике содержит сумму долга, а не отношение
    no_income = X["income"].isna() | (X["income"] <= 1)
    notes["debt_ratio_without_income_rows"] = int(no_income.sum())
    X.loc[no_income, "debt_ratio"] = np.nan
    X["debt_ratio"] = X["debt_ratio"].clip(upper=10)
    X.loc[X["age"] < 18, "age"] = np.nan
    notes["rows"] = int(len(X))
    notes["default_rate"] = float(y.mean())
    return X, y, notes


def split(y: np.ndarray, seed: int = 42):
    """60/20/20: обучение, валидация (early stopping и калибровка), тест."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)
