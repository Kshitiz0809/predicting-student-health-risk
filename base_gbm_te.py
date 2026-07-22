"""
The exact-value numeric target-encoding trick validated in base_hgbc_te.py (+0.0009 OOF for
HistGradientBoostingClassifier, independently confirmed at 0.95013 OOF here) has never been tested
on our other GBMs. Same underlying mechanism (histogram-based split-finding loses precision that
exact-value target encoding recovers) should plausibly transfer to XGBoost, LightGBM, and CatBoost
too -- they're the same fundamental model family. Test all three with the identical TE feature set
used for HGBC-TE (13 base features + 39 target-encoded columns), same folds, to isolate whether
the win is HGBC-specific or a general GBM+TE effect.
"""
import pickle, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
y = d['y'].values
test_id = d['test_id']
CLASS_MAP = d['CLASS_MAP']
folds = d['folds']
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

train_raw = pd.read_csv('train.csv')
test_raw = pd.read_csv('test.csv')

NUMERIC_COLS = ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure',
                'step_count', 'exercise_duration', 'water_intake']
CATEGORICAL_COLS = ['diet_type', 'stress_level', 'sleep_quality',
                     'physical_activity_level', 'smoking_alcohol', 'gender']
BASE_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS
RAW_COLS = NUMERIC_COLS + CATEGORICAL_COLS
n_classes = 3

train_model = train_raw[BASE_FEATURES].copy()
test_model = test_raw[BASE_FEATURES].copy()
for col in CATEGORICAL_COLS:
    categories = sorted(set(train_model[col].dropna().unique()) | set(test_model[col].dropna().unique()))
    train_model[col] = pd.Categorical(train_model[col], categories=categories)
    test_model[col] = pd.Categorical(test_model[col], categories=categories)

train_te_str = train_raw[RAW_COLS].astype(str).fillna('na')
test_te_str = test_raw[RAW_COLS].astype(str).fillna('na')
te_names = [f'te_{c}_{k}' for c in RAW_COLS for k in range(n_classes)]


def bal_acc_metric(y_true, y_pred):
    return balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1))
bal_acc_metric.__name__ = 'bal_acc'


def build_fold_features(tr_idx, val_idx):
    enc = TargetEncoder(cv=5, smooth='auto', target_type='multiclass')
    te_tr = enc.fit_transform(train_te_str.iloc[tr_idx], y[tr_idx])
    te_val = enc.transform(train_te_str.iloc[val_idx])
    te_test = enc.transform(test_te_str)
    X_tr = pd.concat([train_model.iloc[tr_idx].reset_index(drop=True), pd.DataFrame(te_tr, columns=te_names)], axis=1)
    X_val = pd.concat([train_model.iloc[val_idx].reset_index(drop=True), pd.DataFrame(te_val, columns=te_names)], axis=1)
    X_test = pd.concat([test_model.reset_index(drop=True), pd.DataFrame(te_test, columns=te_names)], axis=1)
    return X_tr, X_val, X_test


def train_xgb_te():
    t0 = time.time()
    oof = np.zeros((len(train_model), n_classes)); test_pred = np.zeros((len(test_model), n_classes))
    for fold, (tr_idx, val_idx) in enumerate(folds, 1):
        ft0 = time.time()
        X_tr, X_val, X_test = build_fold_features(tr_idx, val_idx)
        y_tr, y_val = y[tr_idx], y[val_idx]
        sw = compute_sample_weight('balanced', y_tr)
        es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
        clf = xgb.XGBClassifier(objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
                                 max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42,
                                 enable_categorical=True, tree_method='hist', eval_metric=bal_acc_metric,
                                 n_jobs=8, callbacks=[es])
        clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)
        oof[val_idx] = clf.predict_proba(X_val)
        test_pred += clf.predict_proba(X_test) / len(folds)
        print(f'  [xgb_te] fold {fold}/{len(folds)} score={balanced_accuracy_score(y_val, oof[val_idx].argmax(1)):.5f} time={time.time()-ft0:.1f}s', flush=True)
    score = balanced_accuracy_score(y, oof.argmax(1))
    print(f'[xgb_te] OOF balanced accuracy: {score:.5f}  time={time.time()-t0:.1f}s', flush=True)
    np.save('oof_xgb_te.npy', oof); np.save('test_xgb_te.npy', test_pred)
    return score


def train_lgbm_te():
    t0 = time.time()
    oof = np.zeros((len(train_model), n_classes)); test_pred = np.zeros((len(test_model), n_classes))
    for fold, (tr_idx, val_idx) in enumerate(folds, 1):
        ft0 = time.time()
        X_tr, X_val, X_test = build_fold_features(tr_idx, val_idx)
        y_tr, y_val = y[tr_idx], y[val_idx]
        sw = compute_sample_weight('balanced', y_tr)

        def lgb_bal_acc(y_true, y_pred):
            y_pred = y_pred.reshape(3, -1).T
            return 'bal_acc', balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1)), True

        clf = lgb.LGBMClassifier(objective='multiclass', num_class=3, n_estimators=2000, learning_rate=0.05,
                                  max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=8,
                                  verbosity=-1)
        clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], eval_metric=lgb_bal_acc,
                callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[val_idx] = clf.predict_proba(X_val)
        test_pred += clf.predict_proba(X_test) / len(folds)
        print(f'  [lgbm_te] fold {fold}/{len(folds)} score={balanced_accuracy_score(y_val, oof[val_idx].argmax(1)):.5f} time={time.time()-ft0:.1f}s', flush=True)
    score = balanced_accuracy_score(y, oof.argmax(1))
    print(f'[lgbm_te] OOF balanced accuracy: {score:.5f}  time={time.time()-t0:.1f}s', flush=True)
    np.save('oof_lgbm_te.npy', oof); np.save('test_lgbm_te.npy', test_pred)
    return score


def train_cat_te():
    t0 = time.time()
    oof = np.zeros((len(train_model), n_classes)); test_pred = np.zeros((len(test_model), n_classes))
    cat_idx = [BASE_FEATURES.index(c) for c in CATEGORICAL_COLS]
    for fold, (tr_idx, val_idx) in enumerate(folds, 1):
        ft0 = time.time()
        X_tr, X_val, X_test = build_fold_features(tr_idx, val_idx)
        for c in CATEGORICAL_COLS:
            X_tr[c] = X_tr[c].astype(str); X_val[c] = X_val[c].astype(str); X_test[c] = X_test[c].astype(str)
        y_tr, y_val = y[tr_idx], y[val_idx]
        clf = CatBoostClassifier(loss_function='MultiClass', iterations=2000, learning_rate=0.05, depth=6,
                                  auto_class_weights='Balanced', random_seed=42, cat_features=cat_idx,
                                  early_stopping_rounds=100, verbose=False)
        clf.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
        oof[val_idx] = clf.predict_proba(X_val)
        test_pred += clf.predict_proba(X_test) / len(folds)
        print(f'  [cat_te] fold {fold}/{len(folds)} score={balanced_accuracy_score(y_val, oof[val_idx].argmax(1)):.5f} time={time.time()-ft0:.1f}s', flush=True)
    score = balanced_accuracy_score(y, oof.argmax(1))
    print(f'[cat_te] OOF balanced accuracy: {score:.5f}  time={time.time()-t0:.1f}s', flush=True)
    np.save('oof_cat_te.npy', oof); np.save('test_cat_te.npy', test_pred)
    return score


print("baseline (no TE) for comparison: xgb=0.94990 lgbm=0.94943 cat=0.94924 (from prep.py features)", flush=True)
print("\n########## XGBoost + TE ##########", flush=True)
train_xgb_te()
print("\n########## LightGBM + TE ##########", flush=True)
train_lgbm_te()
print("\n########## CatBoost + TE ##########", flush=True)
train_cat_te()
