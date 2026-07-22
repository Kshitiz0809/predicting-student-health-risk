import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

TARGET = 'health_condition'
CLASS_MAP = {'at-risk': 0, 'fit': 1, 'unhealthy': 2}

train = pd.read_csv('train.csv')
y = train[TARGET].map(CLASS_MAP).values
X = train.drop(columns=['id', TARGET]).copy()

num_cols = ['sleep_duration', 'heart_rate', 'bmi', 'calorie_expenditure',
            'step_count', 'exercise_duration', 'water_intake']
cat_cols = ['diet_type', 'stress_level', 'sleep_quality',
            'physical_activity_level', 'smoking_alcohol', 'gender']

X['sleep_lt_6'] = (X['sleep_duration'] < 6).astype(float)
X['sleep_lt_7'] = (X['sleep_duration'] < 7).astype(float)
num_cols = num_cols + ['sleep_lt_6', 'sleep_lt_7']

# categorical -> integer codes, NaN -> 0, real categories shifted by +1
cat_dims = []
for c in cat_cols:
    X[c] = X[c].fillna('__missing__')
    X[c], uniques = X[c].factorize()
    cat_dims.append(len(uniques))

# numerical -> fill NaN with median, standardize
for c in num_cols:
    X[c] = X[c].fillna(X[c].median())
    X[c] = (X[c] - X[c].mean()) / (X[c].std() + 1e-6)

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

Xtr_num = torch.tensor(X_tr[num_cols].values, dtype=torch.float32)
Xtr_cat = torch.tensor(X_tr[cat_cols].values, dtype=torch.long)
ytr_t = torch.tensor(y_tr, dtype=torch.long)
Xval_num = torch.tensor(X_val[num_cols].values, dtype=torch.float32)
Xval_cat = torch.tensor(X_val[cat_cols].values, dtype=torch.long)
yval_t = torch.tensor(y_val, dtype=torch.long)

n_num = len(num_cols)
n_cat = len(cat_cols)
n_fields = n_num + n_cat


class MulticlassFM(nn.Module):
    """
    Classic 2nd-order Factorization Machine, one full FM (linear + pairwise
    interaction over field embeddings) per class, sharing nothing between
    classes -- an architecturally different model from any tree/MLP tried so far:
    trees do axis-aligned threshold splits, FMs model continuous bilinear
    feature-interaction terms via learned embeddings.
    """
    def __init__(self, cat_dims, n_num, n_classes=3, embed_dim=12):
        super().__init__()
        self.n_num = n_num
        self.n_classes = n_classes
        self.embed_dim = embed_dim

        # per-class: categorical embeddings (interaction) + linear weight (per category)
        self.cat_v = nn.ModuleList([
            nn.ModuleList([nn.Embedding(d, embed_dim) for d in cat_dims])
            for _ in range(n_classes)
        ])
        self.cat_w = nn.ModuleList([
            nn.ModuleList([nn.Embedding(d, 1) for d in cat_dims])
            for _ in range(n_classes)
        ])
        # per-class: numerical field embeddings (interaction) + linear weight
        self.num_v = nn.Parameter(torch.randn(n_classes, n_num, embed_dim) * 0.05)
        self.num_w = nn.Parameter(torch.randn(n_classes, n_num) * 0.05)
        self.bias = nn.Parameter(torch.zeros(n_classes))

    def forward(self, x_num, x_cat):
        # x_num: (batch, n_num)   x_cat: (batch, n_cat)
        batch = x_num.shape[0]
        logits = []
        for c in range(self.n_classes):
            cat_v = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_v[c])], dim=1)   # (batch, n_cat, k)
            cat_w = torch.cat([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_w[c])], dim=1)      # (batch, n_cat)

            num_v = self.num_v[c].unsqueeze(0) * x_num.unsqueeze(-1)   # (batch, n_num, k)
            num_w = self.num_w[c].unsqueeze(0) * x_num                  # (batch, n_num)

            v = torch.cat([cat_v, num_v], dim=1)     # (batch, n_fields, k)
            linear = cat_w.sum(dim=1) + num_w.sum(dim=1)

            sum_sq = v.sum(dim=1) ** 2          # (batch, k)
            sq_sum = (v ** 2).sum(dim=1)        # (batch, k)
            interaction = 0.5 * (sum_sq - sq_sum).sum(dim=1)   # (batch,)

            logits.append(self.bias[c] + linear + interaction)
        return torch.stack(logits, dim=1)   # (batch, n_classes)


model = MulticlassFM(cat_dims, n_num, embed_dim=12)
cw = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_tr)
cw_t = torch.tensor(cw, dtype=torch.float32)
opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)

n = len(ytr_t)
bs = 4096
best_score = -1
t0 = time.time()
for epoch in range(60):
    model.train()
    perm = torch.randperm(n)
    for i in range(0, n, bs):
        idx = perm[i:i + bs]
        opt.zero_grad()
        out = model(Xtr_num[idx], Xtr_cat[idx])
        loss = F.cross_entropy(out, ytr_t[idx], weight=cw_t)
        loss.backward()
        opt.step()
    sched.step()

    model.eval()
    with torch.no_grad():
        val_out = model(Xval_num, Xval_cat)
        pred = val_out.argmax(dim=1).numpy()
    score = balanced_accuracy_score(y_val, pred)
    best_score = max(best_score, score)
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"epoch {epoch+1:3d} score={score:.5f} best={best_score:.5f} time={time.time()-t0:.1f}s", flush=True)

print(f"\nFM final best balanced accuracy: {best_score:.5f}")

# --- quick blend check against XGBoost on the identical split ---
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight
from scipy.optimize import minimize

X_xgb = train.drop(columns=['id', TARGET]).copy()
cat_cols_raw = X_xgb.select_dtypes(include='object').columns.tolist()
for c in cat_cols_raw:
    X_xgb[c] = X_xgb[c].astype('category')
X_xgb['sleep_lt_6'] = (X_xgb['sleep_duration'] < 6).astype('float32')
X_xgb['sleep_lt_7'] = (X_xgb['sleep_duration'] < 7).astype('float32')

Xg_tr, Xg_val, yg_tr, yg_val = train_test_split(X_xgb, y, test_size=0.15, stratify=y, random_state=42)
sw = compute_sample_weight('balanced', yg_tr)

def bal_acc_metric(y_true, y_pred):
    return balanced_accuracy_score(y_true, np.argmax(y_pred, axis=1))
bal_acc_metric.__name__ = 'bal_acc'

es = xgb.callback.EarlyStopping(rounds=100, metric_name='bal_acc', data_name='validation_0', maximize=True, save_best=True)
clf = xgb.XGBClassifier(
    objective='multi:softprob', num_class=3, n_estimators=2000, learning_rate=0.05,
    max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42,
    enable_categorical=True, tree_method='hist',
    eval_metric=bal_acc_metric, n_jobs=-1, callbacks=[es],
)
clf.fit(Xg_tr, yg_tr, sample_weight=sw, eval_set=[(Xg_val, yg_val)], verbose=False)
xgb_probs = clf.predict_proba(Xg_val)
xgb_score = balanced_accuracy_score(yg_val, np.argmax(xgb_probs, axis=1))
print(f"\nXGBoost on same split: {xgb_score:.5f}")

model.eval()
with torch.no_grad():
    fm_probs = F.softmax(model(Xval_num, Xval_cat), dim=1).numpy()

def neg_score(raw_w):
    w = np.abs(raw_w); w = w / w.sum()
    blend = w[0]*xgb_probs + w[1]*fm_probs
    return -balanced_accuracy_score(y_val, np.argmax(blend, axis=1))

res = minimize(neg_score, [0.8, 0.2], method='Nelder-Mead')
w_opt = np.abs(res.x); w_opt = w_opt/w_opt.sum()
print(f"XGB+FM optimized blend: {-res.fun:.5f}  weights xgb={w_opt[0]:.3f} fm={w_opt[1]:.3f}")
print(f"Simple 50/50 blend: {balanced_accuracy_score(y_val, np.argmax((xgb_probs+fm_probs)/2, axis=1)):.5f}")
