import pickle, time
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from catboost import CatBoostClassifier

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
X, X_test, y = d['X'].copy(), d['X_test'].copy(), d['y']
cat_cols, folds = d['cat_cols'], d['folds']

for c in cat_cols:
    X[c] = X[c].astype(str).replace('nan', 'missing')
    X_test[c] = X_test[c].astype(str).replace('nan', 'missing')

oof = np.zeros((len(X), 3))
test_pred = np.zeros((len(X_test), 3))
t_start = time.time()

for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    t0 = time.time()
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    clf = CatBoostClassifier(
        iterations=700, learning_rate=0.08, depth=6, loss_function='MultiClass',
        auto_class_weights='Balanced', cat_features=cat_cols, random_seed=42,
        verbose=False, early_stopping_rounds=70, task_type='CPU', thread_count=4,
    )
    clf.fit(X_tr, y_tr, eval_set=(X_val, y_val))

    val_probs = clf.predict_proba(X_val)
    oof[val_idx] = val_probs
    test_pred += clf.predict_proba(X_test) / len(folds)

    score = balanced_accuracy_score(y_val, np.argmax(val_probs, axis=1))
    print(f"[CAT] fold {fold}/{len(folds)} score={score:.5f} best_iter={clf.get_best_iteration()} time={time.time()-t0:.1f}s", flush=True)

oof_score = balanced_accuracy_score(y, np.argmax(oof, axis=1))
print(f"[CAT] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_cat.npy', oof)
np.save('test_cat.npy', test_pred)
