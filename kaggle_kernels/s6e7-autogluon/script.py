"""
S6E7 AutoGluon best_quality on Kaggle's GPU/RAM (no exclusions this time -- the local run had to
skip RandomForest/ExtraTrees because the laptop only had ~2-3GB RAM free; Kaggle GPU sessions
typically have ~29GB, so the full model zoo including RF/XT/FastAI should actually complete here).

Needs internet (enable_internet: true in kernel-metadata.json) to pip install autogluon, which
isn't in Kaggle's base image. IMPORTANT ordering constraint: the autogluon install can downgrade
torch to a CPU-only build (observed locally), so we pip-install everything via subprocess BEFORE
importing torch anywhere in this process -- reinstalling the correct CUDA build after autogluon,
so that the first `import torch` in this process picks up the corrected wheel from disk.
"""
import subprocess, sys, time

print("Installing autogluon.tabular ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "autogluon.tabular[all]"], check=True)

print("Checking / fixing torch CUDA build ...", flush=True)
check = subprocess.run(
    [sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
    capture_output=True, text=True,
)
print("torch check:", check.stdout.strip(), check.stderr[-500:] if check.returncode else "", flush=True)
if "True" not in check.stdout:
    print("torch CUDA broken after autogluon install -- reinstalling cu121 build ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "torch==2.5.1", "--index-url",
         "https://download.pytorch.org/whl/cu121"],
        check=True,
    )
    check2 = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
        capture_output=True, text=True,
    )
    print("torch re-check:", check2.stdout.strip(), flush=True)

# ---- Only import torch/autogluon now, after any corrective reinstall above ----
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from sklearn.metrics import balanced_accuracy_score

print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), flush=True)


def find_data_dir():
    import glob, os as _os
    candidates = glob.glob('/kaggle/input/**/train.csv', recursive=True)
    if not candidates:
        print("Contents of /kaggle/input:", flush=True)
        for root, dirs, files in _os.walk('/kaggle/input'):
            print(" ", root, dirs, files, flush=True)
        raise FileNotFoundError("Could not locate train.csv under /kaggle/input")
    d = _os.path.dirname(candidates[0])
    print("Found data dir:", d, flush=True)
    return d


DATA_DIR = find_data_dir()
OUT_DIR = '/kaggle/working'
TARGET = 'health_condition'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}
CLASS_ORDER = ['at-risk', 'fit', 'unhealthy']

TIME_LIMIT = 3600 * 3  # 3 hours -- generous given "go big" budget, still well under Kaggle's 9h cap

train = pd.read_csv(f'{DATA_DIR}/train.csv').drop(columns=['id'])
test = pd.read_csv(f'{DATA_DIR}/test.csv')
test_id = test['id']
test_X = test.drop(columns=['id'])

t0 = time.time()
predictor = TabularPredictor(
    label=TARGET,
    eval_metric='balanced_accuracy',
    problem_type='multiclass',
    path=f'{OUT_DIR}/autogluon_models',
).fit(
    train_data=train,
    presets='best_quality',
    num_bag_folds=5,
    time_limit=TIME_LIMIT,
    # No hyperparameter exclusions this time -- Kaggle has enough RAM for RF/ExtraTrees.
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

np.save(f'{OUT_DIR}/oof_autogluon_kaggle.npy', oof_arr)
np.save(f'{OUT_DIR}/test_autogluon_kaggle.npy', test_arr)

sub = pd.DataFrame({'id': test_id, TARGET: np.argmax(test_arr, axis=1)})
sub[TARGET] = sub[TARGET].map(INV_CLASS_MAP)
sub.to_csv(f'{OUT_DIR}/submission_autogluon_kaggle.csv', index=False)
print(sub.head())
