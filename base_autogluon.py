"""
AutoGluon TabularPredictor, best_quality preset -- one more architecturally distinct ensemble
member (internally an AutoGluon-managed multi-family bag: RF/ExtraTrees/GBM variants + neural
nets + AutoGluon's own weighted-ensemble stacking), per external review suggestion. Time-capped
given hardware constraints (laptop RTX 3050 Ti, 4GB VRAM).

Saves oof_autogluon.npy / test_autogluon.npy in this project's convention (raw probabilities,
column order [at-risk, fit, unhealthy] matching CLASS_MAP everywhere else in this project) --
calibration/blending handled centrally by stack_v2.py.
"""
import sys, time
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import balanced_accuracy_score

TARGET = 'health_condition'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}
CLASS_ORDER = ['at-risk', 'fit', 'unhealthy']

TIME_LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 3600
PRESET = sys.argv[2] if len(sys.argv) > 2 else 'best_quality'

train = pd.read_csv('train.csv').drop(columns=['id'])
test = pd.read_csv('test.csv')
test_id = test['id']
test_X = test.drop(columns=['id'])

# RF/ExtraTrees need ~9.5GB estimated (this machine has ~2-3GB free -- browser/IDE eat the rest);
# FASTAI crashes on a fastcore/fastai version mismatch introduced by the autogluon install.
# Excluding all three so the time budget goes to models that actually complete.
HYPERPARAMETERS = {
    'NN_TORCH': [{}],
    'GBM': [
        {'extra_trees': True, 'ag_args': {'name_suffix': 'XT'}},
        {},
        {'learning_rate': 0.03, 'num_leaves': 128, 'feature_fraction': 0.9, 'min_data_in_leaf': 3,
         'ag_args': {'name_suffix': 'Large', 'priority': 0, 'hyperparameter_tune_kwargs': None}},
    ],
    'CAT': [{}],
    'XGB': [{}],
}

t0 = time.time()
predictor = TabularPredictor(
    label=TARGET,
    eval_metric='balanced_accuracy',
    problem_type='multiclass',
    path='autogluon_models',
).fit(
    train_data=train,
    presets=PRESET,
    hyperparameters=HYPERPARAMETERS,
    num_bag_folds=5,
    time_limit=TIME_LIMIT,
)
print("Fit time:", time.time() - t0, flush=True)
print(predictor.leaderboard(silent=False), flush=True)

class_order = list(predictor.class_labels)
print("AutoGluon class order:", class_order, flush=True)
col_idx = [class_order.index(c) for c in CLASS_ORDER]

oof_proba = predictor.predict_proba_oof()
test_proba = predictor.predict_proba(test_X)

oof_arr = oof_proba.values[:, col_idx]
test_arr = test_proba.values[:, col_idx]

y_true = train[TARGET].map(CLASS_MAP).values
oof_score = balanced_accuracy_score(y_true, np.argmax(oof_arr, axis=1))
print(f"\n[AutoGluon] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t0:.1f}s", flush=True)

np.save('oof_autogluon.npy', oof_arr)
np.save('test_autogluon.npy', test_arr)

sub = pd.DataFrame({'id': test_id, TARGET: np.argmax(test_arr, axis=1)})
sub[TARGET] = sub[TARGET].map(INV_CLASS_MAP)
sub.to_csv('submission_autogluon.csv', index=False)
print(sub.head())
