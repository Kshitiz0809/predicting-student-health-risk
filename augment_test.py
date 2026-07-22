"""
Leak-free simulation test of whether augmenting training data with the real 50k-row
source dataset (ziya07/college-student-health-behavior-dataset, downloaded via
`kaggle datasets download`) helps -- same validation methodology as
pseudo_label_sim.py: split train into A (85%) / B (15%), train with vs without the
external rows added to A, score both against B's real known labels.

Important prior finding (see README "Investigating the original dataset lead"): the
external dataset's health_condition follows a clean, near-deterministic 3-feature rule,
which only scores 0.879 balanced accuracy when applied to our (noisier) synthetic
train.csv. This means external and competition-train labels come from measurably
different noise processes over the same feature schema -- augmentation could help (more
signal on the shared 3-feature rule) or hurt (dilutes the model toward a cleaner
label distribution that doesn't match the noisier test set). Test empirically rather
than assume either way.
"""
import time
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
ext = pd.read_csv('external_data/student_health_dataset_50k.csv')

TARGET = 'health_condition'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}
FEATURE_COLS = ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure', 'step_count',
                'exercise_duration', 'water_intake', 'diet_type', 'stress_level',
                'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender']
cat_cols = ['diet_type', 'stress_level', 'sleep_quality', 'physical_activity_level', 'smoking_alcohol', 'gender']

ext = ext[FEATURE_COLS + [TARGET]].copy()
print("External rows:", len(ext), "| any nulls:", ext.isnull().sum().sum())

trainA, trainB = train_test_split(train, test_size=0.15, stratify=train[TARGET], random_state=42)
print("TrainA:", trainA.shape, "TrainB:", trainB.shape)

# align categorical categories across trainA/trainB/test/ext so codes match
for c in cat_cols:
    all_cats = sorted(set(train[c].dropna().unique()) | set(test[c].dropna().unique()) | set(ext[c].dropna().unique()))
    trainA[c] = pd.Categorical(trainA[c], categories=all_cats)
    trainB[c] = pd.Categorical(trainB[c], categories=all_cats)
    ext[c] = pd.Categorical(ext[c], categories=all_cats)


def to_xy(df):
    X = df[FEATURE_COLS].copy()
    for c in cat_cols:
        X[c] = X[c].astype('category')
    y = df[TARGET].map(CLASS_MAP)
    return X, y


def bal_acc_metric(y_true, y_pred):
    pred_cls = np.argmax(y_pred, axis=1)
    return balanced_accuracy_score(y_true, pred_cls)
bal_acc_metric.__name__ = 'bal_acc'


def fit_and_eval(X_tr, y_tr, X_val_holdout, y_val_holdout, label, sample_weight_override=None):
    X_tr2, X_es, y_tr2, y_es = train_test_split(X_tr, y_tr, test_size=0.1, stratify=y_tr, random_state=0)
    sw = sample_weight_override if sample_weight_override is not None else compute_sample_weight('balanced', y_tr2)
    if sample_weight_override is not None:
        sw = sw.loc[X_tr2.index].values if hasattr(sw, 'loc') else sw

    es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
    clf = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42,
        enable_categorical=True, tree_method='hist',
        eval_metric=bal_acc_metric, n_jobs=8, callbacks=[es],
    )
    t0 = time.time()
    clf.fit(X_tr2, y_tr2, sample_weight=sw, eval_set=[(X_es, y_es)], verbose=False)
    val_pred = clf.predict(X_val_holdout)
    score = balanced_accuracy_score(y_val_holdout, val_pred)
    print(f"[{label}] n_train={len(X_tr2)} best_iter={clf.best_iteration} holdout_B_score={score:.5f} time={time.time()-t0:.1f}s")
    return score


X_A, y_A = to_xy(trainA)
X_B, y_B = to_xy(trainB)
X_ext, y_ext = to_xy(ext)

print("\n=== Baseline: TrainA only ===")
base_score = fit_and_eval(X_A, y_A, X_B, y_B, "baseline A-only")

print("\n=== Augmented: TrainA + 50k external rows (equal weight) ===")
X_aug = pd.concat([X_A, X_ext], axis=0, ignore_index=True)
y_aug = pd.concat([y_A, y_ext], axis=0, ignore_index=True)
aug_score = fit_and_eval(X_aug, y_aug, X_B, y_B, "augmented equal-weight")

print("\n=== Augmented: TrainA + 50k external rows (external downweighted 0.3x) ===")
sw_A = pd.Series(compute_sample_weight('balanced', y_A), index=X_A.index)
sw_ext = pd.Series(compute_sample_weight('balanced', y_ext) * 0.3, index=X_ext.index)
sw_aug = pd.concat([sw_A, sw_ext], axis=0, ignore_index=True)
down_score = fit_and_eval(X_aug, y_aug, X_B, y_B, "augmented downweighted-0.3x", sample_weight_override=sw_aug)

print("\n=== Summary ===")
print(f"baseline (A only)          : {base_score:.5f}")
print(f"augmented (equal weight)   : {aug_score:.5f}  (delta {aug_score-base_score:+.5f})")
print(f"augmented (0.3x downweight): {down_score:.5f}  (delta {down_score-base_score:+.5f})")
