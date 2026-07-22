import time
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET = 'health_condition'
train = pd.read_csv('train.csv')
y = train[TARGET].map({'at-risk': 0, 'fit': 1, 'unhealthy': 2})
X = train.drop(columns=['id', TARGET])
cat_cols = X.select_dtypes(include='object').columns.tolist()
for c in cat_cols:
    X[c] = X[c].astype('category')
X['sleep_lt_6'] = (X['sleep_duration'] < 6).astype('float32')
X['sleep_lt_7'] = (X['sleep_duration'] < 7).astype('float32')

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
sw = compute_sample_weight('balanced', y_tr)


def bal_acc_metric(y_true, y_pred):
    return balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1))
bal_acc_metric.__name__ = 'bal_acc'


def objective(trial):
    params = dict(
        max_depth=trial.suggest_int('max_depth', 4, 10),
        learning_rate=trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
        subsample=trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree=trial.suggest_float('colsample_bytree', 0.5, 1.0),
        min_child_weight=trial.suggest_float('min_child_weight', 0.1, 20, log=True),
        gamma=trial.suggest_float('gamma', 1e-8, 5.0, log=True),
        reg_alpha=trial.suggest_float('reg_alpha', 1e-8, 5.0, log=True),
        reg_lambda=trial.suggest_float('reg_lambda', 1e-8, 5.0, log=True),
    )
    es = xgb.callback.EarlyStopping(rounds=80, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
    clf = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=1500,
        random_state=42, enable_categorical=True, tree_method='hist',
        eval_metric=bal_acc_metric, n_jobs=-1, callbacks=[es],
        **params,
    )
    clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)
    pred = clf.predict(X_val)
    return balanced_accuracy_score(y_val, pred)


t0 = time.time()
study = optuna.create_study(direction='maximize')
study.enqueue_trial({  # seed with our known-good manual config
    'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8,
    'min_child_weight': 1.0, 'gamma': 1e-8, 'reg_alpha': 1e-8, 'reg_lambda': 1.0,
})
study.optimize(objective, n_trials=60, timeout=3600)

print(f"\nCompleted {len(study.trials)} trials in {time.time()-t0:.1f}s")
print(f"Best balanced accuracy: {study.best_value:.5f}")
print(f"Best params: {study.best_params}")

print("\nTop 10 trials:")
trials_df = study.trials_dataframe().sort_values('value', ascending=False)
print(trials_df[['number', 'value'] + [c for c in trials_df.columns if c.startswith('params_')]].head(10).to_string())

import json
with open('optuna_best_params.json', 'w') as f:
    json.dump({'best_value': study.best_value, 'best_params': study.best_params}, f, indent=2)
