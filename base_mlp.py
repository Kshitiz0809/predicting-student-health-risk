import pickle, time
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(42)
torch.set_num_threads(4)

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
X, X_test, y = d['X'].copy(), d['X_test'].copy(), d['y']
cat_cols, num_cols, folds = d['cat_cols'], d['num_cols'], d['folds']

# Categorical -> integer codes (NaN -> 0, real categories shifted by +1)
cat_dims = []
for c in cat_cols:
    X[c] = X[c].cat.codes + 1
    X_test[c] = X_test[c].cat.codes + 1
    cat_dims.append(int(max(X[c].max(), X_test[c].max())) + 1)

# Numeric: fill NaN/inf with train-fold median, standardize (done per-fold below)
for c in num_cols:
    X[c] = X[c].replace([np.inf, -np.inf], np.nan)
    X_test[c] = X_test[c].replace([np.inf, -np.inf], np.nan)


class MLP(nn.Module):
    def __init__(self, cat_dims, n_num, emb_dim=6, hidden=256):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(d, emb_dim) for d in cat_dims])
        in_dim = n_num + emb_dim * len(cat_dims)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(hidden, 3),
        )

    def forward(self, x_num, x_cat):
        embs = [e(x_cat[:, i]) for i, e in enumerate(self.embs)]
        x = torch.cat([x_num] + embs, dim=1)
        return self.net(x)


EPOCHS = 60
BS = 4096

oof = np.zeros((len(X), 3))
test_pred = np.zeros((len(X_test), 3))
t_start = time.time()

Xt_num_full = X_test[num_cols].values.astype(np.float32)
Xt_cat_full = X_test[cat_cols].values.astype(np.int64)

for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    t0 = time.time()
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx].values, y.iloc[val_idx].values

    medians = X_tr[num_cols].median()
    Xtr_num = X_tr[num_cols].fillna(medians).values.astype(np.float32)
    Xval_num = X_val[num_cols].fillna(medians).values.astype(np.float32)
    Xtest_num = np.nan_to_num(Xt_num_full, nan=0.0)
    mu, sigma = Xtr_num.mean(axis=0), Xtr_num.std(axis=0) + 1e-6
    Xtr_num = (Xtr_num - mu) / sigma
    Xval_num = (Xval_num - mu) / sigma
    Xtest_num_fold = (np.nan_to_num(X_test[num_cols].fillna(medians).values.astype(np.float32)) - mu) / sigma

    Xtr_cat = X_tr[cat_cols].values.astype(np.int64)
    Xval_cat = X_val[cat_cols].values.astype(np.int64)
    Xtest_cat = Xt_cat_full

    Xtr_num_t = torch.tensor(Xtr_num)
    Xtr_cat_t = torch.tensor(Xtr_cat)
    ytr_t = torch.tensor(y_tr, dtype=torch.long)
    Xval_num_t = torch.tensor(Xval_num)
    Xval_cat_t = torch.tensor(Xval_cat)
    Xtest_num_t = torch.tensor(Xtest_num_fold)
    Xtest_cat_t = torch.tensor(Xtest_cat)

    model = MLP(cat_dims, len(num_cols))
    cw = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_tr)
    cw_t = torch.tensor(cw, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    n = len(ytr_t)
    best_score = -1
    best_val_probs = None
    best_test_probs = None

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            out = model(Xtr_num_t[idx], Xtr_cat_t[idx])
            loss = F.cross_entropy(out, ytr_t[idx], weight=cw_t, label_smoothing=0.03)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_out = F.softmax(model(Xval_num_t, Xval_cat_t), dim=1).numpy()
        score = balanced_accuracy_score(y_val, np.argmax(val_out, axis=1))
        if score > best_score:
            best_score = score
            best_val_probs = val_out
            with torch.no_grad():
                best_test_probs = F.softmax(model(Xtest_num_t, Xtest_cat_t), dim=1).numpy()

    oof[val_idx] = best_val_probs
    test_pred += best_test_probs / len(folds)
    print(f"[MLP] fold {fold}/{len(folds)} best_score={best_score:.5f} time={time.time()-t0:.1f}s", flush=True)

oof_score = balanced_accuracy_score(y, np.argmax(oof, axis=1))
print(f"[MLP] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_mlp.npy', oof)
np.save('test_mlp.npy', test_pred)
