import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from scipy.optimize import minimize
import xgboost as xgb

TARGET = 'health_condition'
train = pd.read_csv('train.csv')
y = train[TARGET].map({'at-risk': 0, 'fit': 1, 'unhealthy': 2})
X = train.drop(columns=['id', TARGET])
cat_cols = X.select_dtypes(include='object').columns.tolist()
for c in cat_cols:
    X[c] = X[c].astype('category')
X['sleep_lt_6'] = (X['sleep_duration'] < 6).astype('float32')
X['sleep_lt_7'] = (X['sleep_duration'] < 7).astype('float32')

CORE_FEATURES = ['sleep_duration', 'stress_level', 'physical_activity_level', 'sleep_lt_6', 'sleep_lt_7']
other_features = [c for c in X.columns if c not in CORE_FEATURES]

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
sw = compute_sample_weight('balanced', y_tr)


def bal_acc_metric(y_true, y_pred):
    return balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1))
bal_acc_metric.__name__ = 'bal_acc'


def train_model(feature_subset, seed):
    cols = list(dict.fromkeys(CORE_FEATURES + feature_subset))  # always keep the core 3 known-signal features
    es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
    clf = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=seed,
        enable_categorical=True, tree_method='hist',
        eval_metric=bal_acc_metric, n_jobs=-1, callbacks=[es],
    )
    clf.fit(X_tr[cols], y_tr, sample_weight=sw, eval_set=[(X_val[cols], y_val)], verbose=False)
    return clf, cols


rng = np.random.RandomState(0)
n_models = 5
val_probs_list = []
model_names = []

# model 0: full feature set (reference)
t0 = time.time()
clf_full, cols_full = train_model(other_features, seed=42)
p_full = clf_full.predict_proba(X_val[cols_full])
val_probs_list.append(p_full)
model_names.append('full_features')
print(f"full_features: {balanced_accuracy_score(y_val, np.argmax(p_full,axis=1)):.5f}  time={time.time()-t0:.1f}s")

# models 1..n: random ~60% subsets of the "other" (non-core) features, different seeds
for i in range(n_models):
    subset_size = int(len(other_features) * 0.6)
    subset = list(rng.choice(other_features, size=subset_size, replace=False))
    t0 = time.time()
    clf, cols = train_model(subset, seed=100 + i)
    p = clf.predict_proba(X_val[cols])
    val_probs_list.append(p)
    model_names.append(f'subset_{i}')
    score = balanced_accuracy_score(y_val, np.argmax(p, axis=1))
    print(f"subset_{i} ({len(subset)} extra features): {score:.5f}  time={time.time()-t0:.1f}s")

print()
# blend: full model + all subset models, optimize weights
def neg_score(raw_w):
    w = np.abs(raw_w)
    w = w / w.sum()
    blend = sum(wi * p for wi, p in zip(w, val_probs_list))
    return -balanced_accuracy_score(y_val, np.argmax(blend, axis=1))

avg_blend = np.mean(val_probs_list, axis=0)
avg_score = balanced_accuracy_score(y_val, np.argmax(avg_blend, axis=1))
print(f"simple average of all {len(val_probs_list)} models: {avg_score:.5f}")

res = minimize(neg_score, np.ones(len(val_probs_list)) / len(val_probs_list), method='Nelder-Mead',
               options={'maxiter': 800, 'xatol': 1e-4, 'fatol': 1e-6})
w_opt = np.abs(res.x); w_opt = w_opt / w_opt.sum()
print(f"weight-optimized blend: {-res.fun:.5f}  weights={dict(zip(model_names, w_opt.round(3)))}")

# also try: full model + subset models EXCLUDING full model (pure feature-bagged ensemble)
subset_only = val_probs_list[1:]
avg_subset_only = np.mean(subset_only, axis=0)
print(f"subset-only average (excl. full model): {balanced_accuracy_score(y_val, np.argmax(avg_subset_only, axis=1)):.5f}")
