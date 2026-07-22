"""
A genuinely different architecture from anything else in this project's model zoo:
trees (LightGBM/XGBoost/CatBoost) do axis-aligned threshold splits, RealMLP is a pure
MLP over periodic numeric embeddings (no cross-feature interaction until the first
hidden layer mixes everything), and the FM does smooth bilinear pairwise interactions.
This is a compact FT-Transformer-style tabular model: every feature (numeric or
categorical) becomes its own token, a CLS token is prepended, and multi-head
self-attention lets the model learn *which* feature pairs to attend to per-example --
a fundamentally different inductive bias (learned, example-dependent sparse feature
interaction) than any model tried so far.

Uses prep_data.pkl (same 33-feature engineered set + 5-fold splits as the GBM scripts)
for a fast, consistent comparison rather than RealMLP's own bespoke preprocessing.
"""
import pickle, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_class_weight

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("device:", device)

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
X, X_test, y = d['X'], d['X_test'], d['y']
cat_cols, num_cols_raw, folds = d['cat_cols'], d['num_cols'], d['folds']
num_cols = [c for c in X.columns if c not in cat_cols]
print("n_numeric:", len(num_cols), "n_categorical:", len(cat_cols))

# ── Encode categoricals to integer codes (missing -> a dedicated "missing" index) ──
cat_cardinalities = []
X_cat = pd.DataFrame(index=X.index)
Xt_cat = pd.DataFrame(index=X_test.index)
for c in cat_cols:
    codes = X[c].cat.codes  # -1 for NaN
    n_cats = len(X[c].cat.categories)
    X_cat[c] = codes.replace(-1, n_cats).astype('int64')
    t_codes = X_test[c].cat.codes
    Xt_cat[c] = t_codes.replace(-1, n_cats).astype('int64')
    cat_cardinalities.append(n_cats + 1)  # +1 for the missing bucket

X_num = X[num_cols].fillna(0.0).astype('float32')
Xt_num = X_test[num_cols].fillna(0.0).astype('float32')
# standardize numerics (median/IQR robust scale, fit on train only)
med = X_num.median()
iqr = (X_num.quantile(0.75) - X_num.quantile(0.25)).replace(0, 1.0)
X_num = (X_num - med) / iqr
Xt_num = (Xt_num - med) / iqr

X_num_v = X_num.values.astype('float32')
Xt_num_v = Xt_num.values.astype('float32')
X_cat_v = X_cat.values.astype('int64')
Xt_cat_v = Xt_cat.values.astype('int64')
y_v = y.values.astype('int64')

N_NUM = len(num_cols)
N_CAT = len(cat_cols)


class FeatureTokenizer(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d_model):
        super().__init__()
        self.num_w = nn.Parameter(torch.randn(n_num, d_model) * 0.02)
        self.num_b = nn.Parameter(torch.zeros(n_num, d_model))
        self.cat_embeds = nn.ModuleList([nn.Embedding(card, d_model) for card in cat_cardinalities])
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x_num, x_cat):
        bsz = x_num.size(0)
        num_tok = x_num.unsqueeze(-1) * self.num_w[None, :, :] + self.num_b[None, :, :]
        cat_tok = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=1)
        cls_tok = self.cls.expand(bsz, -1, -1)
        return torch.cat([cls_tok, num_tok, cat_tok], dim=1)


class TabTransformer(nn.Module):
    def __init__(self, n_num, cat_cardinalities, n_classes=3, d_model=48, nhead=8,
                 n_layers=3, dim_ff=96, dropout=0.15):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num, cat_cardinalities, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x_num, x_cat):
        tok = self.tokenizer(x_num, x_cat)
        out = self.encoder(tok)
        cls_out = self.norm(out[:, 0])
        return self.head(cls_out)


def bal_acc(y_true, logits):
    pred = np.argmax(logits, axis=1)
    return balanced_accuracy_score(y_true, pred)


BATCH = 4096
EPOCHS = 20
PATIENCE = 3
LR = 2e-3

oof = np.zeros((len(X), 3), dtype='float32')
test_pred = np.zeros((len(X_test), 3), dtype='float32')
t_start = time.time()

Xt_num_t = torch.as_tensor(Xt_num_v, device=device)
Xt_cat_t = torch.as_tensor(Xt_cat_v, device=device)

for fold, (tr_idx, val_idx) in enumerate(folds, 1):
    t0 = time.time()
    Xtr_num = torch.as_tensor(X_num_v[tr_idx], device=device)
    Xtr_cat = torch.as_tensor(X_cat_v[tr_idx], device=device)
    ytr = torch.as_tensor(y_v[tr_idx], device=device)
    Xval_num = torch.as_tensor(X_num_v[val_idx], device=device)
    Xval_cat = torch.as_tensor(X_cat_v[val_idx], device=device)
    yval_np = y_v[val_idx]

    class_w = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=y_v[tr_idx])
    class_w_t = torch.as_tensor(class_w, dtype=torch.float32, device=device)

    model = TabTransformer(N_NUM, cat_cardinalities).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps_per_epoch = (len(tr_idx) + BATCH - 1) // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, epochs=EPOCHS, steps_per_epoch=steps_per_epoch, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler()

    best_score, best_epoch, best_val_logits, best_state, no_improve = -1, 0, None, None, 0
    n_tr = len(tr_idx)

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                logits = model(Xtr_num[idx], Xtr_cat[idx])
                loss = F.cross_entropy(logits, ytr[idx], weight=class_w_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        model.eval()
        with torch.no_grad(), torch.cuda.amp.autocast():
            val_logits = torch.cat([
                model(Xval_num[s:s + 20000], Xval_cat[s:s + 20000])
                for s in range(0, len(val_idx), 20000)
            ], dim=0).float().softmax(dim=1).cpu().numpy()
        score = bal_acc(yval_np, val_logits)
        improved = score > best_score
        if improved:
            best_score, best_epoch, best_val_logits, no_improve = score, epoch + 1, val_logits, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        print(f"  fold{fold} epoch {epoch+1}/{EPOCHS} score={score:.5f} best={best_score:.5f}", flush=True)
        if no_improve >= PATIENCE:
            break

    model.load_state_dict(best_state)
    oof[val_idx] = best_val_logits
    model.eval()
    with torch.no_grad(), torch.cuda.amp.autocast():
        tp = torch.cat([
            model(Xt_num_t[s:s + 20000], Xt_cat_t[s:s + 20000])
            for s in range(0, len(X_test), 20000)
        ], dim=0).float().softmax(dim=1).cpu().numpy()
    test_pred += tp / len(folds)

    print(f"[TabTransformer] fold {fold}/{len(folds)} score={best_score:.5f} (epoch {best_epoch}) time={time.time()-t0:.1f}s", flush=True)
    torch.cuda.empty_cache()

oof_score = balanced_accuracy_score(y_v, np.argmax(oof, axis=1))
print(f"[TabTransformer] OOF balanced accuracy: {oof_score:.5f}  total_time={time.time()-t_start:.1f}s")

np.save('oof_tabtransformer.npy', oof)
np.save('test_tabtransformer.npy', test_pred)
