import pickle, time
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
X, X_test, y_int = d['X'], d['X_test'], d['y']
cat_cols, folds = d['cat_cols'], d['folds']
CLASS_MAP = d['CLASS_MAP']
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}
CLASSES_BY_INT = [INV_CLASS_MAP[i] for i in range(3)]


def bal_acc_metric_binary(y_true, y_pred):
    return balanced_accuracy_score(y_true, (y_pred > 0.5).astype(int))
bal_acc_metric_binary.__name__ = 'bal_acc'


oof_probs = np.zeros((len(X), 3))
test_probs = np.zeros((len(X_test), 3))
t_start = time.time()

for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    t0 = time.time()
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y_int.iloc[tr_idx], y_int.iloc[val_idx]

    for ci in range(3):
        y_tr_bin = (y_tr == ci).astype(int)
        y_val_bin = (y_val == ci).astype(int)
        sw = compute_sample_weight('balanced', y_tr_bin)

        es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
        clf = xgb.XGBClassifier(
            objective='binary:logistic', n_estimators=2000, learning_rate=0.05,
            max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42,
            enable_categorical=True, tree_method='hist',
            eval_metric=bal_acc_metric_binary, n_jobs=-1, callbacks=[es],
        )
        clf.fit(X_tr, y_tr_bin, sample_weight=sw, eval_set=[(X_val, y_val_bin)], verbose=False)

        oof_probs[val_idx, ci] = clf.predict_proba(X_val)[:, 1]
        test_probs[:, ci] += clf.predict_proba(X_test)[:, 1] / len(folds)

    fold_pred = np.argmax(oof_probs[val_idx], axis=1)
    fold_score = balanced_accuracy_score(y_val, fold_pred)
    print(f"[XGB-OvR] fold {fold}/{len(folds)} score={fold_score:.5f} time={time.time()-t0:.1f}s", flush=True)

oof_pred = np.argmax(oof_probs, axis=1)
oof_score = balanced_accuracy_score(y_int, oof_pred)
print(f"[XGB-OvR] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_xgb_ovr.npy', oof_probs)
np.save('test_xgb_ovr.npy', test_probs)
