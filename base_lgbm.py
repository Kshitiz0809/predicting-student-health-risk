import pickle, time
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
X, X_test, y = d['X'], d['X_test'], d['y']
cat_cols, folds = d['cat_cols'], d['folds']

LGB_PARAMS = dict(
    objective='multiclass', num_class=3, n_estimators=4000,
    learning_rate=0.03, num_leaves=127, min_child_samples=20,
    subsample=0.8, colsample_bytree=0.8, verbosity=-1, n_jobs=4,
)


def bal_acc_feval(y_true, y_pred):
    y_pred = y_pred.reshape(3, -1).T if y_pred.ndim == 1 else y_pred
    pred_cls = np.argmax(y_pred, axis=1)
    return 'bal_acc', balanced_accuracy_score(y_true, pred_cls), True


oof = np.zeros((len(X), 3))
test_pred = np.zeros((len(X_test), 3))
t_start = time.time()

for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    t0 = time.time()
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    sw = compute_sample_weight('balanced', y_tr)

    clf = lgb.LGBMClassifier(random_state=42, **LGB_PARAMS)
    clf.fit(
        X_tr, y_tr, sample_weight=sw, categorical_feature=cat_cols,
        eval_set=[(X_val, y_val)], eval_metric=bal_acc_feval,
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    val_probs = clf.predict_proba(X_val)
    oof[val_idx] = val_probs
    test_pred += clf.predict_proba(X_test) / len(folds)

    score = balanced_accuracy_score(y_val, np.argmax(val_probs, axis=1))
    print(f"[LGBM] fold {fold}/{len(folds)} score={score:.5f} best_iter={clf.best_iteration_} time={time.time()-t0:.1f}s", flush=True)

oof_score = balanced_accuracy_score(y, np.argmax(oof, axis=1))
print(f"[LGBM] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_lgbm.npy', oof)
np.save('test_lgbm.npy', test_pred)
