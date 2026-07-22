import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

TARGET = 'health_condition'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}

train = pd.read_csv('train.csv')
y_full = train[TARGET].map(CLASS_MAP)
X_full = train.drop(columns=['id', TARGET])

cat_cols = X_full.select_dtypes(include='object').columns.tolist()
for c in cat_cols:
    X_full[c] = X_full[c].astype('category')
X_full['sleep_lt_6'] = (X_full['sleep_duration'] < 6).astype('float32')
X_full['sleep_lt_7'] = (X_full['sleep_duration'] < 7).astype('float32')
na_mask = X_full['sleep_duration'].isna()
X_full.loc[na_mask, ['sleep_lt_6', 'sleep_lt_7']] = np.nan

# Simulate: A = "labeled train", B = "unlabeled test" (we secretly know B's true labels to validate)
X_A, X_B, y_A, y_B_true = train_test_split(X_full, y_full, test_size=0.3, stratify=y_full, random_state=1)


def bal_acc_metric(y_true, y_pred):
    return balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1))
bal_acc_metric.__name__ = 'bal_acc'


def train_xgb(X_tr, y_tr, X_val, y_val, seed=42):
    sw = compute_sample_weight('balanced', y_tr)
    es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
    clf = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=seed,
        enable_categorical=True, tree_method='hist',
        eval_metric=bal_acc_metric, n_jobs=-1, callbacks=[es],
    )
    clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)
    return clf


# Step 1: baseline model trained on A only, further split for early stopping
X_A_tr, X_A_val, y_A_tr, y_A_val = train_test_split(X_A, y_A, test_size=0.15, stratify=y_A, random_state=42)
t0 = time.time()
clf_base = train_xgb(X_A_tr, y_A_tr, X_A_val, y_A_val)
print(f"baseline trained in {time.time()-t0:.1f}s, best_iter={clf_base.best_iteration}")

pred_B_probs = clf_base.predict_proba(X_B)
pred_B = np.argmax(pred_B_probs, axis=1)
baseline_score = balanced_accuracy_score(y_B_true, pred_B)
print(f"BASELINE (train on A, predict B): balanced_acc on B = {baseline_score:.5f}")

# Step 2: pseudo-label B with high-confidence predictions, add to A, retrain
for thresh in [0.999, 0.99, 0.97, 0.95, 0.90]:
    max_probs = pred_B_probs.max(axis=1)
    confident_mask = max_probs >= thresh
    n_confident = confident_mask.sum()
    pseudo_acc = (pred_B[confident_mask] == y_B_true.values[confident_mask]).mean() if n_confident > 0 else float('nan')

    X_pseudo = X_B[confident_mask]
    y_pseudo = pd.Series(pred_B[confident_mask], index=X_pseudo.index)

    X_combined = pd.concat([X_A, X_pseudo], axis=0)
    y_combined = pd.concat([y_A, y_pseudo], axis=0)

    X_c_tr, X_c_val, y_c_tr, y_c_val = train_test_split(X_combined, y_combined, test_size=0.15, stratify=y_combined, random_state=42)
    t0 = time.time()
    clf_pseudo = train_xgb(X_c_tr, y_c_tr, X_c_val, y_c_val)

    pred_B2 = clf_pseudo.predict(X_B)
    score2 = balanced_accuracy_score(y_B_true, pred_B2)
    print(f"thresh={thresh:.3f} | n_confident={n_confident:6d}/{len(X_B)} ({n_confident/len(X_B)*100:.1f}%) | "
          f"pseudo-label accuracy={pseudo_acc:.4f} | retrained balanced_acc on B={score2:.5f} "
          f"(delta={score2-baseline_score:+.5f}) | time={time.time()-t0:.1f}s")
