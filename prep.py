import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TARGET = 'health_condition'
ID = 'id'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}
N_FOLDS = 5
SEED = 42

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

y = train[TARGET].map(CLASS_MAP)
train_id = train[ID]
test_id = test[ID]
X = train.drop(columns=[ID, TARGET])
X_test = test.drop(columns=[ID])

cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()


def engineer_features(df):
    df = df.copy()
    for c in num_cols:
        if df[c].isna().any():
            df[f"{c}_isna"] = df[c].isna().astype('int8')
    for c in cat_cols:
        if df[c].isna().any():
            df[f"{c}_isna"] = df[c].isna().astype('int8')
    isna_cols = [c for c in df.columns if c.endswith('_isna')]
    df['missing_count'] = df[isna_cols].sum(axis=1) if isna_cols else 0

    df['cal_per_step'] = df['calorie_expenditure'] / (df['step_count'] + 1)
    df['hr_bmi'] = df['heart_rate'] / (df['bmi'] + 1e-3)
    df['exercise_per_step'] = df['exercise_duration'] / (df['step_count'] + 1)
    df['water_per_bmi'] = df['water_intake'] / (df['bmi'] + 1e-3)
    df['sleep_hr'] = df['sleep_duration'] * df['heart_rate']
    df['cal_per_exercise'] = df['calorie_expenditure'] / (df['exercise_duration'] + 1)
    return df


X = engineer_features(X)
X_test = engineer_features(X_test)

for c in cat_cols:
    all_cats = sorted(set(X[c].dropna().unique()) | set(X_test[c].dropna().unique()))
    X[c] = pd.Categorical(X[c], categories=all_cats)
    X_test[c] = pd.Categorical(X_test[c], categories=all_cats)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))

with open('prep_data.pkl', 'wb') as f:
    pickle.dump({
        'X': X, 'X_test': X_test, 'y': y,
        'train_id': train_id, 'test_id': test_id,
        'cat_cols': cat_cols, 'num_cols': num_cols,
        'folds': folds, 'N_FOLDS': N_FOLDS, 'SEED': SEED,
        'CLASS_MAP': CLASS_MAP,
    }, f)

print("Saved prep_data.pkl")
print("X shape:", X.shape, "X_test shape:", X_test.shape)
print("Folds:", N_FOLDS, "fold sizes:", [len(v) for _, v in folds])
