import pickle, time
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
X, X_test, y = d['X'], d['X_test'], d['y']
cat_cols = d['cat_cols']

SEED2 = 202
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED2)
folds = list(skf.split(X, y))


def bal_acc_metric(y_true, y_pred):
    pred_cls = np.argmax(y_pred, axis=1)
    return balanced_accuracy_score(y_true, pred_cls)
bal_acc_metric.__name__ = 'bal_acc'

oof = np.zeros((len(X), 3))
test_pred = np.zeros((len(X_test), 3))
t_start = time.time()

for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    t0 = time.time()
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    sw = compute_sample_weight('balanced', y_tr)

    es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
    clf = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=SEED2,
        enable_categorical=True, tree_method='hist',
        eval_metric=bal_acc_metric, n_jobs=8, callbacks=[es],
    )
    clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)

    val_probs = clf.predict_proba(X_val)
    oof[val_idx] = val_probs
    test_pred += clf.predict_proba(X_test) / len(folds)

    score = balanced_accuracy_score(y_val, np.argmax(val_probs, axis=1))
    print(f"[XGB-seed2] fold {fold}/{len(folds)} score={score:.5f} best_iter={clf.best_iteration} time={time.time()-t0:.1f}s", flush=True)

oof_score = balanced_accuracy_score(y, np.argmax(oof, axis=1))
print(f"[XGB-seed2] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_xgb_seed2.npy', oof)
np.save('test_xgb_seed2.npy', test_pred)
