"""
preprocess.py
-------------
Loads cs-training.csv, applies median imputation (fit on train only),
winsorizes at the 99th percentile (fit on train only), standard-scales,
and produces stratified 70 / 15 / 15 splits.

Two feature orderings are produced for the CNN ablation:
  SEMANTIC_ORDER : features clustered by domain (payment, leverage, exposure, demographics)
  RANDOM_ORDER   : deterministically shuffled at seed=0
"""

import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
TARGET = "SeriousDlqin2yrs"

FEATURE_NAMES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

# Semantic grouping: payment behaviour -> leverage -> credit exposure -> demographics
SEMANTIC_ORDER = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
    "age",
    "MonthlyIncome",
]

# Fixed random ordering for Ablation 1 (seed=0)
RANDOM_ORDER = [
    "MonthlyIncome",
    "NumberOfDependents",
    "age",
    "NumberRealEstateLoansOrLines",
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTimes90DaysLate",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTime30-59DaysPastDueNotWorse",
]


# ---------------------------------------------------------------------------
def load_and_split(csv_path: str, seed: int = 42):
    """Return (train_df, val_df, test_df) with stratified 70/15/15 split."""
    df = pd.read_csv(csv_path)
    # Drop unnamed index column that Kaggle adds
    unnamed = [c for c in df.columns if "unnamed" in c.lower()]
    if unnamed:
        df = df.drop(columns=unnamed)

    y = df[TARGET]
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=y, random_state=seed)
    val_df, test_df  = train_test_split(temp_df, test_size=0.50,
                                        stratify=temp_df[TARGET], random_state=seed)

    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"  {name}: {len(d):,} rows  |  positive rate = {d[TARGET].mean():.4f}")

    return (train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


# ---------------------------------------------------------------------------
class Preprocessor:
    """
    Fit on training data only to prevent data leakage.
    Pipeline: median imputation -> 99th-percentile winsorization -> StandardScaler.
    `feature_order` controls which permutation of FEATURE_NAMES is returned.
    """

    def __init__(self, feature_order: list = None):
        self.feature_order = feature_order if feature_order is not None else FEATURE_NAMES
        self.medians_:      dict = {}
        self.winsor_upper_: dict = {}
        self.scaler_ = StandardScaler()

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        X = df[FEATURE_NAMES].copy()
        for col in ["MonthlyIncome", "NumberOfDependents"]:
            self.medians_[col] = float(X[col].median())
        X = self._impute(X)
        for col in FEATURE_NAMES:
            self.winsor_upper_[col] = float(X[col].quantile(0.99))
        X = self._winsorize(X)
        self.scaler_.fit(X[self.feature_order])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURE_NAMES].copy()
        X = self._impute(X)
        X = self._winsorize(X)
        return self.scaler_.transform(X[self.feature_order]).astype(np.float32)

    def _impute(self, X):
        for col, med in self.medians_.items():
            X[col] = X[col].fillna(med)
        return X

    def _winsorize(self, X):
        for col, upper in self.winsor_upper_.items():
            X[col] = X[col].clip(upper=upper)
        return X

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Preprocessor":
        with open(path, "rb") as f:
            return pickle.load(f)


def get_xy(df: pd.DataFrame, prep: Preprocessor):
    """Return (X float32 ndarray, y float32 ndarray)."""
    return prep.transform(df), df[TARGET].values.astype(np.float32)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/cs-training.csv"
    root = Path(__file__).parent.parent

    print("Splitting data …")
    train_df, val_df, test_df = load_and_split(csv_path)

    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    train_df.to_csv(data_dir / "train.csv", index=False)
    val_df.to_csv(data_dir / "val.csv",   index=False)
    test_df.to_csv(data_dir / "test.csv",  index=False)
    print(f"  Splits saved to {data_dir}/")

    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    for name, order in [("semantic", SEMANTIC_ORDER), ("random", RANDOM_ORDER)]:
        p = Preprocessor(feature_order=order).fit(train_df)
        p.save(str(models_dir / f"preprocessor_{name}.pkl"))
        print(f"  Saved preprocessor_{name}.pkl")
