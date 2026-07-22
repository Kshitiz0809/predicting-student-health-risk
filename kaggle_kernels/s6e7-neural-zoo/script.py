"""
S6E7 neural zoo -- runs on Kaggle's GPU (more VRAM/RAM and no thermal contention than the local
laptop this project otherwise runs on). Trains, in one batch session:
  - 4 GBMs (LightGBM, XGBoost, XGBoost One-vs-Rest, CatBoost), 5-fold CV each
  - RealMLP (original architecture from the given competition notebook), 8 fresh seeds
  - RealMLP+FE (RealMLP + ported medically-thresholded features / GP transforms), 4 fresh seeds
  - TabTransformer_v2 (target-encoded FT-Transformer), 5 fresh seeds
Every model saves oof_<name>.npy / test_<name>.npy to /kaggle/working (same convention as the
local project) for later merging into the local ensemble via stack_v2.py.
No internet access needed -- everything here uses libraries already in Kaggle's base image.
"""
import os, sys, subprocess, time, math, random, warnings, gc
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder, QuantileTransformer
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')

# ---- CUDA sanity check BEFORE importing torch in this process --------------------------
# torch.cuda.is_available() can return True while actual kernel execution still fails
# ("no kernel image is available for execution on the device") if the pre-installed torch
# build doesn't include compiled kernels for whatever GPU this particular Kaggle session
# was assigned. Check with a real op in a subprocess (so a corrective reinstall -- if
# needed -- takes effect before this process's own `import torch` ever runs).
_CUDA_SANITY_CODE = (
    "import torch; a=torch.randn(8,8,device='cuda'); b=a@a; torch.cuda.synchronize(); "
    "print('SANITY_OK', torch.__version__)"
)


def _ensure_working_cuda():
    check = subprocess.run([sys.executable, "-c", _CUDA_SANITY_CODE], capture_output=True, text=True)
    print("CUDA sanity check:", check.stdout.strip(), check.stderr[-800:] if check.returncode else "", flush=True)
    if "SANITY_OK" in check.stdout:
        return
    print("CUDA sanity check failed -- reinstalling a known-broadly-compatible torch build ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.5.1", "--index-url",
                     "https://download.pytorch.org/whl/cu121"], check=False)
    check2 = subprocess.run([sys.executable, "-c", _CUDA_SANITY_CODE], capture_output=True, text=True)
    print("CUDA sanity re-check:", check2.stdout.strip(), check2.stderr[-800:] if check2.returncode else "", flush=True)


_ensure_working_cuda()

import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# Final in-process fallback: if even the reinstall didn't fix it, don't crash the whole run --
# train GBMs (CPU/their own GPU runtime) and skip only the torch-dependent models with a clear
# warning, rather than losing every model to one bad session.
CUDA_WORKS = False
if torch.cuda.is_available():
    try:
        _a = torch.randn(8, 8, device='cuda'); _b = _a @ _a; torch.cuda.synchronize()
        CUDA_WORKS = True
    except Exception as _e:
        print("CUDA still broken in-process after reinstall attempt:", _e, flush=True)
print("CUDA_WORKS =", CUDA_WORKS, flush=True)
if torch.cuda.is_available():
    try:
        print("GPU:", torch.cuda.get_device_name(0), "capability:", torch.cuda.get_device_capability(0), flush=True)
    except Exception:
        pass


def find_data_dir():
    import glob
    candidates = glob.glob('/kaggle/input/**/train.csv', recursive=True)
    if not candidates:
        print("Contents of /kaggle/input:", flush=True)
        for root, dirs, files in os.walk('/kaggle/input'):
            print(" ", root, dirs, files, flush=True)
        raise FileNotFoundError("Could not locate train.csv under /kaggle/input")
    d = os.path.dirname(candidates[0])
    print("Found data dir:", d, flush=True)
    return d


DATA_DIR = find_data_dir()
OUT_DIR = '/kaggle/working'

print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), "CUDA_WORKS:", CUDA_WORKS, flush=True)
device = torch.device('cuda' if CUDA_WORKS else 'cpu')

TARGET = 'health_condition'
ID = 'id'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

train_raw = pd.read_csv(f'{DATA_DIR}/train.csv')
test_raw = pd.read_csv(f'{DATA_DIR}/test.csv')
test_id = test_raw[ID]
y_all = train_raw[TARGET].map(CLASS_MAP)
print("train:", train_raw.shape, "test:", test_raw.shape, flush=True)


def save_oof_test(name, oof, test_pred, t0):
    np.save(f'{OUT_DIR}/oof_{name}.npy', oof)
    np.save(f'{OUT_DIR}/test_{name}.npy', test_pred)
    score = balanced_accuracy_score(y_all, np.argmax(oof, axis=1))
    print(f"=== [{name}] OOF balanced accuracy: {score:.5f}  time={time.time()-t0:.1f}s ===", flush=True)
    return score


RESULTS = {}

# =====================================================================================
# Part A: GBMs -- prep.py-style feature engineering (ratio features + missingness flags)
# =====================================================================================
X = train_raw.drop(columns=[ID, TARGET]).copy()
X_test = test_raw.drop(columns=[ID]).copy()
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(exclude='object').columns.tolist()


def engineer_gbm_features(df):
    df = df.copy()
    for c in num_cols:
        if df[c].isna().any():
            df[f"{c}_isna"] = df[c].isna().astype('int8')
    for c in cat_cols:
        if df[c].isna().any():
            df[f"{c}_isna"] = df[c].isna().astype('int8')
    isna_cols = [c for c in df.columns if c.endswith('_isna')]
    df['missing_count'] = df[isna_cols].sum(axis=1) if isna_cols else 0
    df['cal_per_step'] = df['calorie_expenditure'] / (df['step_count'] + 1)
    df['hr_bmi'] = df['heart_rate'] / (df['bmi'] + 1e-3)
    df['exercise_per_step'] = df['exercise_duration'] / (df['step_count'] + 1)
    df['water_per_bmi'] = df['water_intake'] / (df['bmi'] + 1e-3)
    df['sleep_hr'] = df['sleep_duration'] * df['heart_rate']
    df['cal_per_exercise'] = df['calorie_expenditure'] / (df['exercise_duration'] + 1)
    return df


X = engineer_gbm_features(X)
X_test = engineer_gbm_features(X_test)
for c in cat_cols:
    all_cats = sorted(set(X[c].dropna().unique()) | set(X_test[c].dropna().unique()))
    X[c] = pd.Categorical(X[c], categories=all_cats)
    X_test[c] = pd.Categorical(X_test[c], categories=all_cats)

N_FOLDS_GBM = 5
SEED_GBM = 42
folds_gbm = list(StratifiedKFold(n_splits=N_FOLDS_GBM, shuffle=True, random_state=SEED_GBM).split(X, y_all))


def bal_acc_metric(y_true, y_pred):
    return balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1))
bal_acc_metric.__name__ = 'bal_acc'


def train_xgb(name, ovr=False):
    t0 = time.time()
    oof = np.zeros((len(X), 3)); test_pred = np.zeros((len(X_test), 3))
    for fold, (tr_idx, val_idx) in enumerate(folds_gbm, 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_all.iloc[tr_idx], y_all.iloc[val_idx]
        sw = compute_sample_weight('balanced', y_tr)
        if not ovr:
            es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
            clf = xgb.XGBClassifier(objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
                                     max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42,
                                     enable_categorical=True, tree_method='hist', eval_metric=bal_acc_metric,
                                     n_jobs=8, callbacks=[es])
            clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], verbose=False)
            oof[val_idx] = clf.predict_proba(X_val)
            test_pred += clf.predict_proba(X_test) / N_FOLDS_GBM
        else:
            val_probs = np.zeros((len(val_idx), 3))
            test_probs_fold = np.zeros((len(X_test), 3))
            for c in range(3):
                y_tr_bin = (y_tr == c).astype(int)
                y_val_bin = (y_val == c).astype(int)
                sw_bin = compute_sample_weight('balanced', y_tr_bin)
                es = xgb.callback.EarlyStopping(rounds=100, metric_name='auc', data_name='validation_0', maximize=True, save_best=True)
                clf = xgb.XGBClassifier(objective='binary:logistic', n_estimators=2000, learning_rate=0.05,
                                         max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42,
                                         enable_categorical=True, tree_method='hist', eval_metric='auc',
                                         n_jobs=8, callbacks=[es])
                clf.fit(X_tr, y_tr_bin, sample_weight=sw_bin, eval_set=[(X_val, y_val_bin)], verbose=False)
                val_probs[:, c] = clf.predict_proba(X_val)[:, 1]
                test_probs_fold[:, c] = clf.predict_proba(X_test)[:, 1]
            val_probs = val_probs / val_probs.sum(axis=1, keepdims=True).clip(1e-9)
            test_probs_fold = test_probs_fold / test_probs_fold.sum(axis=1, keepdims=True).clip(1e-9)
            oof[val_idx] = val_probs
            test_pred += test_probs_fold / N_FOLDS_GBM
        print(f"  [{name}] fold {fold}/{N_FOLDS_GBM} done", flush=True)
    RESULTS[name] = save_oof_test(name, oof, test_pred, t0)


def train_lgbm(name='lgbm'):
    t0 = time.time()
    oof = np.zeros((len(X), 3)); test_pred = np.zeros((len(X_test), 3))
    for fold, (tr_idx, val_idx) in enumerate(folds_gbm, 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_all.iloc[tr_idx], y_all.iloc[val_idx]
        sw = compute_sample_weight('balanced', y_tr)

        def lgb_bal_acc(y_true, y_pred):
            y_pred = y_pred.reshape(3, -1).T
            return 'bal_acc', balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1)), True

        clf = lgb.LGBMClassifier(objective='multiclass', num_class=3, n_estimators=2000, learning_rate=0.05,
                                  max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=8,
                                  verbosity=-1)
        clf.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_val, y_val)], eval_metric=lgb_bal_acc,
                callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[val_idx] = clf.predict_proba(X_val)
        test_pred += clf.predict_proba(X_test) / N_FOLDS_GBM
        print(f"  [{name}] fold {fold}/{N_FOLDS_GBM} done", flush=True)
    RESULTS[name] = save_oof_test(name, oof, test_pred, t0)


def train_catboost(name='cat'):
    t0 = time.time()
    oof = np.zeros((len(X), 3)); test_pred = np.zeros((len(X_test), 3))
    cat_idx = [X.columns.get_loc(c) for c in cat_cols]
    for fold, (tr_idx, val_idx) in enumerate(folds_gbm, 1):
        X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
        y_tr, y_val = y_all.iloc[tr_idx], y_all.iloc[val_idx]
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(str); X_val[c] = X_val[c].astype(str)
        clf = CatBoostClassifier(loss_function='MultiClass', iterations=2000, learning_rate=0.05, depth=6,
                                  auto_class_weights='Balanced', random_seed=42, cat_features=cat_idx,
                                  early_stopping_rounds=100, verbose=False, task_type='GPU' if torch.cuda.is_available() else 'CPU')
        clf.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
        oof[val_idx] = clf.predict_proba(X_val)
        X_test_str = X_test.copy()
        for c in cat_cols:
            X_test_str[c] = X_test_str[c].astype(str)
        test_pred += clf.predict_proba(X_test_str) / N_FOLDS_GBM
        print(f"  [{name}] fold {fold}/{N_FOLDS_GBM} done", flush=True)
    RESULTS[name] = save_oof_test(name, oof, test_pred, t0)


print("\n########## Training GBMs ##########", flush=True)
train_lgbm('lgbm')
train_xgb('xgb', ovr=False)
train_xgb('xgb_ovr', ovr=True)
train_catboost('cat')
gc.collect()

# =====================================================================================
# Part B: RealMLP (original architecture, unchanged from the given competition notebook)
# =====================================================================================
train_nn = train_raw.copy()
test_nn = test_raw.copy()
train_nn[TARGET] = train_nn[TARGET].map(CLASS_MAP)
X_nn_base = train_nn.drop([ID, TARGET], axis=1)
y_nn = train_nn[TARGET]
X_test_nn_base = test_nn.drop([ID], axis=1)

nn_cat_cols_base = X_nn_base.select_dtypes(include=['object']).columns.tolist()
nn_num_cols_base = X_nn_base.select_dtypes(exclude=['object']).columns.tolist()


def seed_everything(seed):
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)


def make_realmlp_feature_engineering(cat_cols, num_cols, use_fe=False):
    category_map = {}

    def add_gp_features(df):
        sd = df['sleep_duration'].fillna(0).values.astype(np.float64)
        bmi = df['bmi'].fillna(0).values.astype(np.float64)
        wi = df['water_intake'].fillna(0).values.astype(np.float64)
        cal = df['calorie_expenditure'].fillna(0).values.astype(np.float64)
        sc = df['step_count'].fillna(0).values.astype(np.float64)
        gp = {
            '_gp_sin_sleep': np.sin(sd),
            '_gp_sigmoid_sleep': 1.0 / (1.0 + np.exp(-np.clip(sd, -20, 20))),
            '_gp_log1p_bmi': np.log1p(np.abs(bmi)),
            '_gp_sin_sleep_x_bmi': np.sin(sd) * bmi,
            '_gp_tanh_water': np.tanh(wi),
            '_gp_sin_sleep_bmi_sigmoid': np.sin(sd) * (1.0 / (1.0 + np.exp(-np.clip(bmi, -20, 20)))),
            '_gp_tanh_water_sin_sleep_sig_cal': np.tanh(wi) * np.sin(sd) * (1.0 / (1.0 + np.exp(-np.clip(cal, -20, 20)))),
            '_gp_sin_sleep_log_sc_log_bmi': np.sin(sd) * np.log1p(np.abs(sc)) - np.log1p(np.abs(bmi)),
            '_gp_sin_sleep_minus_tanh_cal': np.sin(sd) - np.tanh(cal),
        }
        for k, v in gp.items():
            arr = np.array(v, dtype=np.float32)
            df[k] = np.where(np.isfinite(arr), arr, 0.0)
        return df

    def feature_engineering(df, fit=False):
        for col in cat_cols:
            df[col] = df[col].fillna("missing")
        for col in num_cols:
            df[col] = df[col].fillna(0.0)

        for col in cat_cols:
            if fit:
                codes, uniques = df[col].factorize()
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = df[col].map(code_map).fillna(-1).astype('int32')
            df[col] = codes
            df[col] = df[col].astype('category')

        for col in num_cols:
            cat_name = f"{col}_cat_"
            if fit:
                codes, uniques = df[col].factorize()
                category_map[col] = uniques
            else:
                uniques = category_map[col]
                code_map = {cat: i for i, cat in enumerate(uniques)}
                codes = df[col].map(code_map).fillna(-1).astype('int32')
            df[cat_name] = codes
            df[cat_name] = df[cat_name].astype('category')

        if use_fe:
            threshold_cats = {
                'sleep_duration': [('sleep_duration_cat1_', 7), ('sleep_duration_cat2_', 9, True)],
                'bmi': [('bmi_cat1_', 18.5), ('bmi_cat2_', 24.9, True)],
                'heart_rate': [('heart_rate_cat1_', 60), ('heart_rate_cat2_', 100, True)],
            }
            for col, specs in threshold_cats.items():
                for spec in specs:
                    name, thresh = spec[0], spec[1]
                    reverse = len(spec) > 2 and spec[2]
                    vals = (thresh - df[col]) if reverse else (df[col] - thresh)
                    df[name] = vals.round().astype('int32').astype('category')
            df['water_intake_cat2_'] = (df['water_intake'] * 50).round().astype('int32').astype('category')

        bin_config = {'exercise_duration': [10], 'water_intake': [10]}
        for col, bins_list in bin_config.items():
            for n_bins in bins_list:
                for strategy in ['quantile']:
                    bin_name = f"{col}_{n_bins}_{strategy}_bin_"
                    if fit:
                        kb = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy=strategy, subsample=None)
                        binned = kb.fit_transform(df[[col]]).ravel().astype('int32')
                        category_map[bin_name] = kb
                    else:
                        kb = category_map[bin_name]
                        binned = kb.transform(df[[col]]).ravel().astype('int32')
                    df[bin_name] = binned
                    df[bin_name] = df[bin_name].astype('category')

        if use_fe:
            add_gp_features(df)

        new_cat_cols = [col for col in df.columns if col.endswith('_')]
        new_num_cols = [col for col in df.columns if col.startswith('_')]
        return df, new_cat_cols, new_num_cols

    return feature_engineering


class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, tfms):
        self._tfms = [t for t in tfms if t in ("median_center", "robust_scale", "smooth_clip", "l2_normalize")]

    def fit(self, X, y=None):
        if "median_center" in self._tfms or "robust_scale" in self._tfms:
            self._median = np.median(X, axis=0)
            q_diff = np.quantile(X, 0.75, axis=0) - np.quantile(X, 0.25, axis=0)
            zero_idx = q_diff == 0.0
            q_diff[zero_idx] = 0.5 * (X.max(axis=0)[zero_idx] - X.min(axis=0)[zero_idx])
            self._iqr_factors = 1.0 / (q_diff + 1e-30)
            self._iqr_factors[q_diff == 0.0] = 0.0
        return self

    def transform(self, X, y=None):
        X = X.copy().astype(np.float32)
        for tfm in self._tfms:
            if tfm == "median_center":
                X -= self._median[None, :]
            elif tfm == "robust_scale":
                X *= self._iqr_factors[None, :]
            elif tfm == "smooth_clip":
                X = X / np.sqrt(1 + (X / 3) ** 2)
            elif tfm == "l2_normalize":
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                X /= np.where(norms == 0, 1.0, norms)
        return X


class CategoricalFeatureLayer(nn.Module):
    def __init__(self, n_ens, cat_dims, embed_dim=8, onehot_thresh=8):
        super().__init__()
        self.n_ens = n_ens
        self.cat_dims = cat_dims
        self.onehot_features = []
        self.embed_layers = nn.ModuleList()
        self._embed_feature_indices = []
        for i, dim in enumerate(cat_dims):
            if dim <= onehot_thresh:
                self.onehot_features.append(i)
            else:
                emb = nn.ModuleList([nn.Embedding(dim, embed_dim) for _ in range(n_ens)])
                self.embed_layers.append(emb)
                self._embed_feature_indices.append(i)

    def forward(self, x):
        batch_size, n_ens, _ = x.shape
        features = []
        if self.onehot_features:
            onehot_x = x[:, :, self.onehot_features]
            onehot_dims = [self.cat_dims[i] for i in self.onehot_features]
            total_oh = sum(onehot_dims)
            encoded = torch.zeros(batch_size, n_ens, total_oh, device=x.device)
            start = 0
            for idx, dim in enumerate(onehot_dims):
                pos = onehot_x[:, :, idx: idx + 1].long()
                encoded.scatter_(2, pos + start, 1.0)
                start += dim
            features.append(encoded)
        for emb_list, feat_idx in zip(self.embed_layers, self._embed_feature_indices):
            feat_embs = []
            for model_idx in range(self.n_ens):
                indices = x[:, model_idx, feat_idx: feat_idx + 1].long()
                feat_embs.append(emb_list[model_idx](indices))
            feat_combined = torch.cat(feat_embs, dim=1)
            features.append(feat_combined)
        return torch.cat(features, dim=2)


class ScalingLayer(nn.Module):
    def __init__(self, n_ens, n_features):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n_ens, n_features))

    def forward(self, x):
        return x * self.scale[None, :, :]


class NTPLinear(nn.Module):
    def __init__(self, n_ens, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(n_ens, in_features, out_features))
        self.bias = nn.Parameter(torch.randn(n_ens, out_features)) if bias else None

    def forward(self, x):
        x = torch.einsum("bki,kio->bko", x, self.weight) / math.sqrt(self.in_features)
        if self.bias is not None:
            x = x + self.bias
        return x


class PBLDEmbedding(nn.Module):
    def __init__(self, n_ens, n_features, hidden_dim=16, out_dim=4, freq_scale=0.1, activation=nn.GELU):
        super().__init__()
        self.n_ens = n_ens
        self.n_features = n_features
        self.out_dim = out_dim
        self.w1 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim) * freq_scale)
        self.b1 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim))
        self.w2 = nn.Parameter(torch.randn(n_ens, n_features, hidden_dim, out_dim - 1) / math.sqrt(hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(n_ens, n_features, out_dim - 1))
        self.act = activation()
        nn.init.uniform_(self.b1, -math.pi, math.pi)

    def forward(self, x):
        periodic = torch.cos(2 * math.pi * (x.unsqueeze(-1) * self.w1.unsqueeze(0) + self.b1.unsqueeze(0)))
        transformed = self.act(torch.einsum("bkfh,kfhd->bkfd", periodic, self.w2) + self.b2.unsqueeze(0))
        feat = torch.cat([x.unsqueeze(-1), transformed], dim=-1)
        return feat.flatten(start_dim=2)


class RealMLP(nn.Module):
    def __init__(self, output_dim, cat_dims, n_numerical, cfg):
        super().__init__()
        n_ens = cfg["n_ens"]; embed_dim = cfg["embed_dim"]
        self.n_ens = n_ens
        self.cate = CategoricalFeatureLayer(n_ens=n_ens, cat_dims=cat_dims, embed_dim=embed_dim, onehot_thresh=cfg["onehot_thresh"])
        self.num_embed = PBLDEmbedding(n_ens=n_ens, n_features=n_numerical, hidden_dim=cfg["pbld_hidden_dim"],
                                        out_dim=cfg["pbld_out_dim"], freq_scale=cfg["pbld_freq_scale"], activation=cfg["pbld_activation"])
        num_emb_dim = n_numerical * cfg["pbld_out_dim"]
        cat_emb_dim = sum(c if c <= cfg["onehot_thresh"] else embed_dim for c in cat_dims)
        total_dim = num_emb_dim + cat_emb_dim
        hidden_dims = cfg["hidden_dims"]
        act = cfg["activation"]
        layers = []
        if cfg["add_front_scale"]:
            layers.append(ScalingLayer(n_ens=n_ens, n_features=total_dim))
        self._dropout_modules = []
        in_dim = total_dim
        for i, out_dim_h in enumerate(hidden_dims):
            linear = NTPLinear(n_ens=n_ens, in_features=in_dim, out_features=out_dim_h)
            if i == 0:
                self.first_linear = linear
            drop = nn.Dropout(cfg["dropout"])
            self._dropout_modules.append(drop)
            layers += [linear, act(), drop]
            in_dim = out_dim_h
        self.hidden = nn.Sequential(*layers)
        self.output_layer = NTPLinear(n_ens=n_ens, in_features=in_dim, out_features=output_dim)

    def forward(self, x_num, x_cat):
        x_num = x_num.unsqueeze(1).expand(-1, self.n_ens, -1)
        x_cat = x_cat.unsqueeze(1).expand(-1, self.n_ens, -1)
        x_num = self.num_embed(x_num)
        x_cat = self.cate(x_cat)
        combined = torch.cat([x_num, x_cat], dim=2)
        x = self.hidden(combined)
        x = self.output_layer(x)
        return F.softmax(x, dim=2)


def apply_schedule(init_value, progress, sched, flat_ratio=0.3):
    if sched == "constant":
        return init_value
    elif sched == "cos":
        return init_value * (math.cos(math.pi * progress) + 1) / 2
    elif sched == "flat_cos":
        if progress < flat_ratio:
            return init_value
        t = (progress - flat_ratio) / (1 - flat_ratio)
        return init_value * (math.cos(math.pi * t) + 1) / 2
    elif sched == "flat_anneal":
        if progress < flat_ratio:
            return init_value
        t = (progress - flat_ratio) / (1 - flat_ratio)
        return init_value * (1 - t)
    elif sched == "sqrt_cos":
        return init_value * math.sqrt((math.cos(math.pi * progress) + 1) / 2)
    elif sched == "expm4t":
        return init_value * math.exp(-4 * progress)
    else:
        raise ValueError(f"Unknown schedule: '{sched}'")


def get_parameter_groups(model, p):
    first_linear_weight_id = id(model.first_linear.weight)
    scale_p, pbld_p, first_w_p, other_w_p, bias_p = [], [], [], [], []
    for name, param in model.named_parameters():
        if "num_embed" in name:
            pbld_p.append(param)
        elif "scale" in name:
            scale_p.append(param)
        elif id(param) == first_linear_weight_id:
            first_w_p.append(param)
        elif "bias" in name:
            bias_p.append(param)
        else:
            other_w_p.append(param)
    LR = p["lr"]; WD = p["weight_decay"]
    return [
        {"params": scale_p, "lr": LR * p["lr_scale_mult"], "weight_decay": WD * p["wd_scale_mult"], "group": "scale"},
        {"params": pbld_p, "lr": LR * p["pbld_lr_factor"], "weight_decay": WD, "group": "pbld"},
        {"params": first_w_p, "lr": LR * p["first_layer_lr_factor"], "weight_decay": WD * p["first_layer_wd_factor"], "group": "first_w"},
        {"params": other_w_p, "lr": LR, "weight_decay": WD, "group": "other_w"},
        {"params": bias_p, "lr": LR * p["lr_bias_mult"], "weight_decay": WD * p["wd_bias_mult"], "group": "bias"},
    ]


def smooth_ce_loss(y_true, y_pred, ls=0.0, class_weights=None):
    n_classes = y_pred.size(1)
    y_smooth = torch.full_like(y_pred, ls / n_classes)
    y_smooth.scatter_(1, y_true.unsqueeze(1), 1.0 - ls + ls / n_classes)
    per_sample_loss = -(y_smooth * torch.log(y_pred.clamp(1e-15, 1))).sum(dim=1)
    if class_weights is not None:
        sample_weights = class_weights[y_true]
        return (per_sample_loss * sample_weights).sum() / sample_weights.sum()
    return per_sample_loss.mean()


class RealMLP_TD_Classifier(BaseEstimator):
    def __init__(self, **kwargs):
        self.params = {**REALMLP_CONFIG, **kwargs}

    def fit(self, X_train, y_train, X_val, y_val, cat_col_names=None, X_test=None):
        p = self.params
        dev = torch.device(p["device"] if CUDA_WORKS else "cpu")
        verbose = p["verbosity"]
        cat_col_names = cat_col_names or []
        num_col_names = [c for c in X_train.columns if c not in cat_col_names]

        X_tr_num = X_train[num_col_names].values.astype(np.float32)
        X_val_num = X_val[num_col_names].values.astype(np.float32)
        X_tr_cat = X_train[cat_col_names].values.astype(np.int64)
        X_val_cat = X_val[cat_col_names].values.astype(np.int64)
        y_tr = np.asarray(y_train); y_v = np.asarray(y_val)

        self.preprocessor_ = NumericalPreprocessor(p["tfms"])
        self.preprocessor_.fit(X_tr_num)
        X_tr_num = self.preprocessor_.transform(X_tr_num)
        X_val_num = self.preprocessor_.transform(X_val_num)

        self.cat_col_names_ = cat_col_names
        self.num_col_names_ = num_col_names
        if cat_col_names:
            all_cat = [X_tr_cat, X_val_cat]
            if X_test is not None:
                all_cat.append(X_test[cat_col_names].values.astype(np.int64))
            cat_dims = (np.concatenate(all_cat, axis=0).max(axis=0) + 1).tolist()
        else:
            cat_dims = []
        self.cat_dims_ = cat_dims
        if cat_dims:
            cat_max = np.array(cat_dims) - 1
            X_tr_cat = np.clip(X_tr_cat, 0, cat_max)
            X_val_cat = np.clip(X_val_cat, 0, cat_max)

        classes = np.unique(y_tr)
        self.classes_ = classes
        weights_np = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
        class_weights = torch.as_tensor(weights_np, dtype=torch.float32, device=dev)
        n_classes = len(classes)
        self.model_ = RealMLP(output_dim=n_classes, cat_dims=cat_dims, n_numerical=X_tr_num.shape[1], cfg=p).to(dev)

        param_groups = get_parameter_groups(self.model_, p)
        for g in param_groups:
            g["lr_base"] = g["lr"]
        optimizer = torch.optim.AdamW(param_groups, betas=(p["mom"], p["sq_mom"]))

        Xtn = torch.as_tensor(X_tr_num, dtype=torch.float32, device=dev)
        Xtc = torch.as_tensor(X_tr_cat, dtype=torch.long, device=dev)
        ytt = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
        Xvn = torch.as_tensor(X_val_num, dtype=torch.float32, device=dev)
        Xvc = torch.as_tensor(X_val_cat, dtype=torch.long, device=dev)

        n_ens = p["n_ens"]; train_bs = p["train_bs"]; eval_bs = p["eval_bs"]; epochs = p["epochs"]
        lr_sched = p["lr_sched"]; flat_ratio = p["flat_ratio"]; ema_decay = p["ema_decay"]
        total_steps = epochs * len(y_tr)
        train_order = np.arange(len(y_tr))

        best_score = -np.inf; best_epoch = 0; best_val_probs = None; best_state = None; ema_state = None
        if ema_decay > 0:
            ema_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}

        for epoch in range(epochs):
            self.model_.train()
            for start in range(0, len(y_tr), train_bs):
                progress = (epoch * len(y_tr) + start) / total_steps
                idx_batch = train_order[start: start + train_bs]
                for g in optimizer.param_groups:
                    g["lr"] = apply_schedule(g["lr_base"], progress, lr_sched, flat_ratio)
                optimizer.zero_grad()
                y_pred = self.model_(Xtn[idx_batch], Xtc[idx_batch])
                ls_val = apply_schedule(p["ls_eps"], progress, p["ls_eps_sched"], flat_ratio)
                drop_val = apply_schedule(p["dropout"], progress, p["p_drop_sched"], flat_ratio)
                for dm in self.model_._dropout_modules:
                    dm.p = drop_val
                loss = smooth_ce_loss(ytt[idx_batch].repeat_interleave(n_ens), y_pred.reshape(-1, n_classes),
                                       ls=ls_val, class_weights=class_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), p["grad_clip"])
                optimizer.step()
                if ema_state is not None:
                    with torch.no_grad():
                        model_state = self.model_.state_dict()
                        for key, value in model_state.items():
                            if torch.is_floating_point(value):
                                ema_state[key].mul_(ema_decay).add_(value.detach(), alpha=1.0 - ema_decay)
                            else:
                                ema_state[key].copy_(value)
            np.random.shuffle(train_order)

            self.model_.eval()
            if ema_state is not None:
                self.model_.load_state_dict(ema_state, strict=True)
            with torch.no_grad():
                val_probs = np.concatenate([
                    self.model_(Xvn[s:s + eval_bs], Xvc[s:s + eval_bs]).mean(dim=1).cpu().numpy()
                    for s in range(0, len(y_v), eval_bs)
                ], axis=0)
            epoch_score = balanced_accuracy_score(y_v, np.argmax(val_probs, axis=1))
            improved = epoch_score > best_score
            if improved:
                best_score = epoch_score; best_epoch = epoch + 1; best_val_probs = val_probs.copy()
                state_src = ema_state if ema_state is not None else self.model_.state_dict()
                best_state = {k: v.detach().clone() for k, v in state_src.items()}
            if verbose >= 2:
                print(f"    epoch {epoch + 1}/{epochs}  score = {epoch_score:.5f}  best = {best_score:.5f}", flush=True)
            if p["use_early_stopping"]:
                patience = (best_epoch * p["early_stopping_multiplicative_patience"] + p["early_stopping_additive_patience"])
                if (epoch + 1) > patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state, strict=True)
        self.best_score_ = best_score; self.best_val_probs_ = best_val_probs; self._dev = dev
        if verbose >= 1:
            print(f"    -> best score: {best_score:.5f}  (epoch {best_epoch})", flush=True)
        return self

    def predict_proba(self, X):
        eval_bs = self.params["eval_bs"]
        X_num = self.preprocessor_.transform(X[self.num_col_names_].values.astype(np.float32))
        X_cat = X[self.cat_col_names_].values.astype(np.int64)
        X_cat = np.clip(X_cat, 0, np.array(self.cat_dims_) - 1)
        Xn = torch.as_tensor(X_num, dtype=torch.float32, device=self._dev)
        Xc = torch.as_tensor(X_cat, dtype=torch.long, device=self._dev)
        self.model_.eval()
        with torch.no_grad():
            return np.concatenate([
                self.model_(Xn[s:s + eval_bs], Xc[s:s + eval_bs]).mean(dim=1).cpu().numpy()
                for s in range(0, len(X_num), eval_bs)
            ], axis=0)


REALMLP_CONFIG = {
    "n_ens": 8, "embed_dim": 8, "onehot_thresh": 8,
    "hidden_dims": [512, 512, 512], "dropout": 0.06, "p_drop_sched": "expm4t",
    "activation": nn.SiLU, "add_front_scale": True,
    "pbld_hidden_dim": 20, "pbld_out_dim": 5, "pbld_freq_scale": 5.0,
    "pbld_activation": nn.PReLU, "pbld_lr_factor": 0.093,
    "lr": 0.01, "mom": 0.9, "sq_mom": 0.98, "lr_sched": "flat_cos", "flat_ratio": 0.3,
    "first_layer_lr_factor": 1.0, "first_layer_wd_factor": 0.1,
    "lr_scale_mult": 10.0, "lr_bias_mult": 0.1, "weight_decay": 0.013,
    "wd_scale_mult": 0.1, "wd_bias_mult": 0.5, "ema_decay": 0.997875, "grad_clip": 1.2,
    "ls_eps": 0.04, "ls_eps_sched": "cos",
    "tfms": ["median_center", "robust_scale"],
    "epochs": 2, "train_bs": 256, "eval_bs": 10240, "verbosity": 1,
    "use_early_stopping": False,
    "early_stopping_additive_patience": 10, "early_stopping_multiplicative_patience": 1,
    "device": "cuda", "random_state": 42,
}


def train_realmlp(seed, name, use_fe=False, folds=7):
    t0 = time.time()
    seed_everything(seed)
    fe_fn = make_realmlp_feature_engineering(nn_cat_cols_base, nn_num_cols_base, use_fe=use_fe)
    Xn = X_nn_base.copy(); Xtn = X_test_nn_base.copy()
    Xn, new_cat_cols, new_num_cols = fe_fn(Xn, fit=True)
    Xtn, _, _ = fe_fn(Xtn, fit=False)
    cat_cols_nn = sorted(nn_cat_cols_base + new_cat_cols)
    Xn = Xn.reindex(sorted(Xn.columns), axis=1)
    Xtn = Xtn.reindex(sorted(Xtn.columns), axis=1)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_preds = np.zeros((len(Xn), 3)); test_preds = np.zeros((len(Xtn), 3))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(Xn, y_nn), 1):
        ft0 = time.time()
        X_tr = Xn.iloc[tr_idx].copy(); X_val = Xn.iloc[val_idx].copy(); X_tst = Xtn.copy()
        te_cols = [c for c in cat_cols_nn if not c.endswith('bin_')]
        encoder = TargetEncoder(cv=folds, smooth='auto', shuffle=True, random_state=seed)
        tr_enc = encoder.fit_transform(X_tr[te_cols], y_nn.iloc[tr_idx])
        val_enc = encoder.transform(X_val[te_cols])
        tst_enc = encoder.transform(X_tst[te_cols])
        te_names = [f"_{col}TE_class{cls}" for col in te_cols for cls in range(3)]
        X_tr[te_names] = tr_enc; X_val[te_names] = val_enc; X_tst[te_names] = tst_enc

        model = RealMLP_TD_Classifier(**REALMLP_CONFIG)
        model.fit(X_tr, y_nn.iloc[tr_idx], X_val, y_nn.iloc[val_idx], cat_col_names=cat_cols_nn)
        oof_preds[val_idx] = model.best_val_probs_
        test_preds += model.predict_proba(X_tst) / folds
        print(f"  [{name}] fold {fold}/{folds} score={model.best_score_:.5f} time={time.time()-ft0:.1f}s", flush=True)
        torch.cuda.empty_cache()

    RESULTS[name] = save_oof_test(name, oof_preds, test_preds, t0)


print("\n########## Training RealMLP (8 fresh seeds) ##########", flush=True)
for i, seed in enumerate([11, 22, 33, 44, 55, 66, 77, 88], 1):
    train_realmlp(seed, f'realmlp_kaggle_{i}', use_fe=False, folds=7)
    gc.collect()

print("\n########## Training RealMLP+FE (4 fresh seeds) ##########", flush=True)
for i, seed in enumerate([11, 22, 33, 44], 1):
    train_realmlp(seed, f'realmlp_fe_kaggle_{i}', use_fe=True, folds=7)
    gc.collect()

# =====================================================================================
# Part C: TabTransformer_v2 (target-encoded FT-Transformer)
# =====================================================================================
NUM_TT = ["sleep_duration", "heart_rate", "bmi", "calorie_expenditure", "step_count", "exercise_duration", "water_intake"]
CAT_TT = ["diet_type", "stress_level", "sleep_quality", "physical_activity_level", "smoking_alcohol", "gender"]
ALLC_TT = NUM_TT + CAT_TT


def fast_balacc(y_true, y_pred, n=3):
    r = np.empty(n)
    for c in range(n):
        m = (y_true == c); r[c] = (y_pred[m] == c).mean() if m.any() else np.nan
    return np.nanmean(r)


class FeatureTokenizer(nn.Module):
    def __init__(self, n_num, cat_card, d):
        super().__init__()
        self.n_num = n_num
        self.num_w = nn.Parameter(torch.empty(n_num, d)); nn.init.normal_(self.num_w, std=d ** -0.5)
        self.num_b = nn.Parameter(torch.empty(n_num, d)); nn.init.normal_(self.num_b, std=d ** -0.5)
        self.n_cat = len(cat_card)
        if self.n_cat:
            offs = np.concatenate([[0], np.cumsum(cat_card)[:-1]]).astype(np.int64)
            self.register_buffer("cat_off", torch.tensor(offs))
            self.cat_emb = nn.Embedding(int(sum(cat_card)), d); nn.init.normal_(self.cat_emb.weight, std=d ** -0.5)
            self.cat_b = nn.Parameter(torch.empty(self.n_cat, d)); nn.init.normal_(self.cat_b, std=d ** -0.5)

    def forward(self, xn, xc):
        toks = [xn[:, :, None] * self.num_w[None] + self.num_b[None]]
        if self.n_cat:
            e = self.cat_emb(xc + self.cat_off[None]) + self.cat_b[None]
            toks.append(e)
        return torch.cat(toks, dim=1)


class TTBlock(nn.Module):
    def __init__(self, d, heads, attn_drop, ffn_drop, res_drop, d_ffn):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.lin1 = nn.Linear(d, d_ffn * 2)
        self.lin2 = nn.Linear(d_ffn, d)
        self.ffn_drop = nn.Dropout(ffn_drop)
        self.res_drop = nn.Dropout(res_drop)

    def forward(self, x):
        r = self.norm1(x)
        a, _ = self.attn(r, r, r, need_weights=False)
        x = x + self.res_drop(a)
        r = self.norm2(x)
        u, v = self.lin1(r).chunk(2, dim=-1)
        r = self.lin2(self.ffn_drop(u * F.relu(v)))
        x = x + self.res_drop(r)
        return x


class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_card, d=128, n_blocks=2, heads=8, attn_drop=0.2, ffn_drop=0.1, res_drop=0.0, d_out=3):
        super().__init__()
        self.tok = FeatureTokenizer(n_num, cat_card, d)
        self.cls = nn.Parameter(torch.empty(1, 1, d)); nn.init.normal_(self.cls, std=d ** -0.5)
        d_ffn = int(d * 4 / 3)
        self.blocks = nn.ModuleList([TTBlock(d, heads, attn_drop, ffn_drop, res_drop, d_ffn) for _ in range(n_blocks)])
        self.hn = nn.LayerNorm(d); self.head = nn.Linear(d, d_out)

    def forward(self, xn, xc):
        x = self.tok(xn, xc)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
        for b in self.blocks:
            x = b(x)
        x = self.hn(x[:, 0]); x = F.relu(x)
        return self.head(x)


def build_tt_fold_arrays(tr, va, te_seed, cat_maps_tt):
    Xs_full_tt = pd.DataFrame({c: train_raw[c].fillna("__nan__").astype(str) for c in ALLC_TT})
    Xs_test_tt = pd.DataFrame({c: test_raw[c].fillna("__nan__").astype(str) for c in ALLC_TT})
    enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=te_seed)
    Zt = enc.fit_transform(Xs_full_tt.iloc[tr], y_all.values[tr])
    Zv = enc.transform(Xs_full_tt.iloc[va]); Ze = enc.transform(Xs_test_tt)
    imp = SimpleImputer(strategy="median")
    Rt = imp.fit_transform(train_raw.iloc[tr][NUM_TT]); Rv = imp.transform(train_raw.iloc[va][NUM_TT]); Re = imp.transform(test_raw[NUM_TT])
    Nt = np.hstack([Rt, Zt]); Nv = np.hstack([Rv, Zv]); Ne = np.hstack([Re, Ze])
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200_000, random_state=te_seed)
    Nt = qt.fit_transform(Nt).astype(np.float32)
    Nv = qt.transform(Nv).astype(np.float32); Ne = qt.transform(Ne).astype(np.float32)
    return Nt, Nv, Ne


def tt_predict_proba(model, Xn, Xc, bs=4096):
    model.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(Xn), bs):
            with torch.autocast("cuda", enabled=CUDA_WORKS):
                o = model(Xn[i:i + bs], Xc[i:i + bs])
            outs.append(F.softmax(o.float(), dim=1).cpu().numpy())
    return np.concatenate(outs, 0)


def train_tabtransformer_v2(seed, name):
    import copy as copy_mod
    t0 = time.time()
    cfg = dict(n_folds=5, d_token=128, n_blocks=2, n_heads=8, attn_dropout=0.2, ffn_dropout=0.1,
               res_dropout=0.0, batch_size=4096, lr=1e-3, weight_decay=1e-5, max_epochs=12,
               patience=3, warmup_frac=0.10)
    torch.manual_seed(seed); np.random.seed(seed)
    cat_maps_tt, cat_card_tt = {}, []
    for c in CAT_TT:
        vals = sorted(set(train_raw[c].fillna("__nan__").astype(str)) | set(test_raw[c].fillna("__nan__").astype(str)))
        cat_maps_tt[c] = {v: i for i, v in enumerate(vals)}; cat_card_tt.append(len(vals))

    def cat_codes(df):
        a = np.zeros((len(df), len(CAT_TT)), np.int64)
        for j, c in enumerate(CAT_TT):
            a[:, j] = df[c].fillna("__nan__").astype(str).map(cat_maps_tt[c]).fillna(0).astype(np.int64).values
        return a

    XC_full = cat_codes(train_raw); XC_test = cat_codes(test_raw)
    folds_tt = list(StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=seed).split(train_raw, y_all.values))

    oof = np.zeros((len(train_raw), 3)); tp = np.zeros((len(test_raw), 3))
    for f, (tr, va) in enumerate(folds_tt):
        tf = time.time()
        Nt, Nv, Ne = build_tt_fold_arrays(tr, va, seed, cat_maps_tt)
        Xtr_num = torch.tensor(Nt, device=device); Xtr_cat = torch.tensor(XC_full[tr], device=device)
        Xval_num = torch.tensor(Nv, device=device); Xval_cat = torch.tensor(XC_full[va], device=device)
        Xte_num = torch.tensor(Ne, device=device); Xte_cat = torch.tensor(XC_test, device=device)
        ytr_t = torch.tensor(y_all.values[tr], device=device, dtype=torch.long)
        cnt = np.bincount(y_all.values[tr], minlength=3)
        cw = torch.tensor(len(tr) / (3 * cnt), device=device, dtype=torch.float32)

        model = FTTransformer(Nt.shape[1], cat_card_tt, d=cfg["d_token"], n_blocks=cfg["n_blocks"],
                               heads=cfg["n_heads"], attn_drop=cfg["attn_dropout"], ffn_drop=cfg["ffn_dropout"],
                               res_drop=cfg["res_dropout"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        bs = cfg["batch_size"]; n = len(tr); spe = math.ceil(n / bs); total = spe * cfg["max_epochs"]
        warm = max(1, int(total * cfg["warmup_frac"]))

        def lr_at(step):
            if step < warm:
                return step / warm
            pr = (step - warm) / max(1, total - warm); return 0.5 * (1 + math.cos(math.pi * pr))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
        crit = nn.CrossEntropyLoss(weight=cw)
        scaler = torch.cuda.amp.GradScaler(enabled=CUDA_WORKS)
        best_ba, best_state, bad = -1.0, None, 0
        for ep in range(cfg["max_epochs"]):
            model.train(); perm = torch.randperm(n, device=device)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=CUDA_WORKS):
                    out = model(Xtr_num[idx], Xtr_cat[idx]); loss = crit(out, ytr_t[idx])
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            vproba = tt_predict_proba(model, Xval_num, Xval_cat)
            ba = fast_balacc(y_all.values[va], vproba.argmax(1))
            if ba > best_ba + 1e-5:
                best_ba, best_state, bad = ba, copy_mod.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
        model.load_state_dict(best_state)
        vproba = tt_predict_proba(model, Xval_num, Xval_cat)
        tproba = tt_predict_proba(model, Xte_num, Xte_cat)
        oof[va] = vproba; tp += tproba / cfg["n_folds"]
        print(f"  [{name}] fold {f+1}/{cfg['n_folds']} score={best_ba:.5f} time={time.time()-tf:.1f}s", flush=True)
        del model, Xtr_num, Xtr_cat, Xval_num, Xval_cat, Xte_num, Xte_cat, ytr_t
        torch.cuda.empty_cache(); gc.collect()

    RESULTS[name] = save_oof_test(name, oof, tp, t0)


print("\n########## Training TabTransformer_v2 (5 fresh seeds) ##########", flush=True)
for i, seed in enumerate([11, 22, 33, 44, 55], 1):
    train_tabtransformer_v2(seed, f'tabtransformer_v2_kaggle_{i}')
    gc.collect()

print("\n########## ALL DONE ##########", flush=True)
for name, score in RESULTS.items():
    print(f"  {name}: {score:.5f}")
