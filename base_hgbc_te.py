"""
Replicates gdataranger's v0.7 finding from the competition Discussion tab (topic 719199): exact-
value target encoding of ALL 13 raw columns (numerics cast to string, not binned -- with 690k
rows each distinct numeric value repeats hundreds of times, so per-value label rate is a real
signal HistGradientBoostingClassifier's <=255 histogram bins can't resolve alone) concatenated
onto the base features, fed to sklearn's HistGradientBoostingClassifier. Reported nested-CV-
validated +0.0009 OOF over a CatBoost baseline, confirmed by a matching LB jump with no CV/LB
haircut -- the only technique found on the discussion boards that reproducibly moved the number.
Hyperparameters reused as published (this run is about testing the TE+HGBC combination on our own
fold convention, not re-tuning).
"""
import pickle, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import balanced_accuracy_score

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
y = d['y'].values
test_id = d['test_id']
CLASS_MAP = d['CLASS_MAP']
folds = d['folds']

train_raw = pd.read_csv('train.csv')
test_raw = pd.read_csv('test.csv')

NUMERIC_COLS = ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure',
                'step_count', 'exercise_duration', 'water_intake']
CATEGORICAL_COLS = ['diet_type', 'stress_level', 'sleep_quality',
                     'physical_activity_level', 'smoking_alcohol', 'gender']
BASE_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS
RAW_COLS = NUMERIC_COLS + CATEGORICAL_COLS

train_model = train_raw[BASE_FEATURES].copy()
test_model = test_raw[BASE_FEATURES].copy()
for col in CATEGORICAL_COLS:
    categories = sorted(set(train_model[col].dropna().unique()) | set(test_model[col].dropna().unique()))
    train_model[col] = pd.Categorical(train_model[col], categories=categories)
    test_model[col] = pd.Categorical(test_model[col], categories=categories)

train_te_str = train_raw[RAW_COLS].astype(str).fillna('na')
test_te_str = test_raw[RAW_COLS].astype(str).fillna('na')

HGBC_CONFIG = dict(
    learning_rate=0.0627037115235577,
    max_iter=300,
    max_leaf_nodes=33,
    min_samples_leaf=298,
    l2_regularization=0.028912644384523085,
    max_bins=237,
    max_features=0.820265066682815,
    early_stopping=True,
    categorical_features='from_dtype',
    class_weight='balanced',
    random_state=42,
)

n_classes = 3
te_names = [f'te_{c}_{k}' for c in RAW_COLS for k in range(n_classes)]
oof_proba = np.zeros((len(train_model), n_classes))
test_proba = np.zeros((len(test_model), n_classes))

t0 = time.time()
for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    ft0 = time.time()
    enc = TargetEncoder(cv=5, smooth='auto', target_type='multiclass')
    te_tr = enc.fit_transform(train_te_str.iloc[tr_idx], y[tr_idx])
    te_val = enc.transform(train_te_str.iloc[val_idx])
    te_test = enc.transform(test_te_str)

    X_tr = pd.concat([train_model.iloc[tr_idx].reset_index(drop=True),
                       pd.DataFrame(te_tr, columns=te_names)], axis=1)
    X_val = pd.concat([train_model.iloc[val_idx].reset_index(drop=True),
                        pd.DataFrame(te_val, columns=te_names)], axis=1)
    X_test = pd.concat([test_model.reset_index(drop=True),
                         pd.DataFrame(te_test, columns=te_names)], axis=1)
    y_tr, y_val = y[tr_idx], y[val_idx]

    model = HistGradientBoostingClassifier(**HGBC_CONFIG)
    model.fit(X_tr, y_tr)
    oof_proba[val_idx] = model.predict_proba(X_val)
    val_pred = oof_proba[val_idx].argmax(axis=1)
    fold_score = balanced_accuracy_score(y_val, val_pred)
    print(f'fold {fold}/{len(folds)}: balanced accuracy = {fold_score:.5f} (n_iter={model.n_iter_}) time={time.time()-ft0:.1f}s', flush=True)
    test_proba += model.predict_proba(X_test) / len(folds)

oof_pred = oof_proba.argmax(axis=1)
oof_score = balanced_accuracy_score(y, oof_pred)
print(f'\n[HGBC-TE] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t0:.1f}s')
print('published result (different fold split): OOF ~0.9502, LB 0.95036')

np.save('oof_hgbc_te.npy', oof_proba)
np.save('test_hgbc_te.npy', test_proba)

INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}
sub = pd.DataFrame({'id': test_id, 'health_condition': np.argmax(test_proba, axis=1)})
sub['health_condition'] = sub['health_condition'].map(INV_CLASS_MAP)
sub.to_csv('submission_hgbc_te.csv', index=False)
print(sub.head())
