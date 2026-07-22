import pickle, time
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

TARGET = 'health_condition'
ID = 'id'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
y = train[TARGET].map(CLASS_MAP)
train_id = train[ID]
test_id = test[ID]
X = train.drop(columns=[ID, TARGET])
X_test = test.drop(columns=[ID])

cat_cols = X.select_dtypes(include='object').columns.tolist()
for c in cat_cols:
    all_cats = sorted(set(X[c].dropna().unique()) | set(X_test[c].dropna().unique()))
    X[c] = pd.Categorical(X[c], categories=all_cats)
    X_test[c] = pd.Categorical(X_test[c], categories=all_cats)

# Explicit thresholds discovered via mutual-information / bucket-purity analysis
# (credit: Kaggle discussion "Plausible generation model of the original dataset" by broccoli beef,
#  which reverse-engineered the source dataset's label rule as a shallow tree on sleep_duration<6,
#  sleep_duration<7, stress_level, physical_activity_level)
for df in (X, X_test):
    df['sleep_lt_6'] = (df['sleep_duration'] < 6).astype('float32')
    df['sleep_lt_7'] = (df['sleep_duration'] < 7).astype('float32')
    na_mask = df['sleep_duration'].isna()
    df.loc[na_mask, ['sleep_lt_6', 'sleep_lt_7']] = np.nan

SEED = 42
N_FOLDS = 5
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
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
        max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        enable_categorical=True, tree_method='hist',
        eval_metric=bal_acc_metric, n_jobs=-1, callbacks=[es],
    )
    clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)

    val_probs = clf.predict_proba(X_val)
    oof[val_idx] = val_probs
    test_pred += clf.predict_proba(X_test) / N_FOLDS

    score = balanced_accuracy_score(y_val, np.argmax(val_probs, axis=1))
    print(f"[XGB-v3] fold {fold}/{N_FOLDS} score={score:.5f} best_iter={clf.best_iteration} time={time.time()-t0:.1f}s", flush=True)

oof_score = balanced_accuracy_score(y, np.argmax(oof, axis=1))
print(f"[XGB-v3] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_xgb_v3.npy', oof)
np.save('test_xgb_v3.npy', test_pred)

sub = pd.DataFrame({ID: test_id, TARGET: np.argmax(test_pred, axis=1)})
sub[TARGET] = sub[TARGET].map(INV_CLASS_MAP)
sub.to_csv('submission_v3.csv', index=False)
print(sub.head())
