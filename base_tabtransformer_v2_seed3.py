"""
Retune of base_tabtransformer.py (OOF 0.94866, got ~0 weight in the hill-climb blend), ported
fairly faithfully from the public aribaymane61/ps-s6e7-ft-transformer-single-model-lb-0-95033
notebook -- confirmed via notebook mining (round 7) that our weak solo score was a tuning gap,
not an architecture mismatch. Key differences from our v1 attempt:
  - 39 target-encoded features (13 cols x 3 classes, leak-free per-fold TargetEncoder) as
    numeric tokens, on top of 7 raw numeric -- vs. v1's 27 raw/ratio features with no TE at all.
  - QuantileTransformer(normal) instead of simple median/IQR robust scaling.
  - d_token=128 (vs. v1's d_model=48), ReGLU FFN block instead of plain GELU MLP.
Saves oof_tabtransformer_v2_seed3.npy / test_tabtransformer_v2_seed3.npy in this project's convention
(raw softmax probabilities -- calibration/blending handled centrally by stack_v2.py).
"""
import time, math, copy, gc
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder, QuantileTransformer
from sklearn.impute import SimpleImputer

CFG = dict(
    n_folds=5, seed=777,
    d_token=128, n_blocks=2, n_heads=8,
    attn_dropout=0.2, ffn_dropout=0.1, res_dropout=0.0,
    batch_size=4096, lr=1e-3, weight_decay=1e-5,
    max_epochs=12, patience=3, warmup_frac=0.10, use_amp=True,
)
SEED = CFG["seed"]
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)

train = pd.read_csv("train.csv"); test = pd.read_csv("test.csv")
ID, TARGET = "id", "health_condition"
CLASSES = ["at-risk", "fit", "unhealthy"]; C2I = {c: i for i, c in enumerate(CLASSES)}
I2C = {i: c for c, i in C2I.items()}; N_CLASSES = 3
y = train[TARGET].map(C2I).to_numpy()
test_id = test[ID]

NUM = ["sleep_duration", "heart_rate", "bmi", "calorie_expenditure", "step_count", "exercise_duration", "water_intake"]
CAT = ["diet_type", "stress_level", "sleep_quality", "physical_activity_level", "smoking_alcohol", "gender"]
ALLC = NUM + CAT

skf = StratifiedKFold(n_splits=CFG["n_folds"], shuffle=True, random_state=SEED)
FOLDS = list(skf.split(train, y))

cat_maps, CAT_CARD = {}, []
for c in CAT:
    vals = sorted(set(train[c].fillna("__nan__").astype(str)) | set(test[c].fillna("__nan__").astype(str)))
    cat_maps[c] = {v: i for i, v in enumerate(vals)}; CAT_CARD.append(len(vals))


def cat_codes(df):
    a = np.zeros((len(df), len(CAT)), np.int64)
    for j, c in enumerate(CAT):
        a[:, j] = df[c].fillna("__nan__").astype(str).map(cat_maps[c]).fillna(0).astype(np.int64).values
    return a


XC_full = cat_codes(train); XC_test = cat_codes(test)
Xs_full = pd.DataFrame({c: train[c].fillna("__nan__").astype(str) for c in ALLC})
Xs_test = pd.DataFrame({c: test[c].fillna("__nan__").astype(str) for c in ALLC})
print("tokens: 7 raw num + 39 TE num + 6 cat + 1 CLS =", 7 + 39 + 6 + 1)


def fast_balacc(y_true, y_pred, n=N_CLASSES):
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


class Block(nn.Module):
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
    def __init__(self, n_num, cat_card, d=128, n_blocks=2, heads=8,
                 attn_drop=0.2, ffn_drop=0.1, res_drop=0.0, d_out=3):
        super().__init__()
        self.tok = FeatureTokenizer(n_num, cat_card, d)
        self.cls = nn.Parameter(torch.empty(1, 1, d)); nn.init.normal_(self.cls, std=d ** -0.5)
        d_ffn = int(d * 4 / 3)
        self.blocks = nn.ModuleList([Block(d, heads, attn_drop, ffn_drop, res_drop, d_ffn) for _ in range(n_blocks)])
        self.hn = nn.LayerNorm(d); self.head = nn.Linear(d, d_out)

    def forward(self, xn, xc):
        x = self.tok(xn, xc)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1)
        for b in self.blocks:
            x = b(x)
        x = self.hn(x[:, 0]); x = F.relu(x)
        return self.head(x)


def build_fold_arrays(tr, va):
    enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=SEED)
    Zt = enc.fit_transform(Xs_full.iloc[tr], y[tr])
    Zv = enc.transform(Xs_full.iloc[va]); Ze = enc.transform(Xs_test)
    imp = SimpleImputer(strategy="median")
    Rt = imp.fit_transform(train.iloc[tr][NUM]); Rv = imp.transform(train.iloc[va][NUM]); Re = imp.transform(test[NUM])
    Nt = np.hstack([Rt, Zt]); Nv = np.hstack([Rv, Zv]); Ne = np.hstack([Re, Ze])
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200_000, random_state=SEED)
    Nt = qt.fit_transform(Nt).astype(np.float32)
    Nv = qt.transform(Nv).astype(np.float32); Ne = qt.transform(Ne).astype(np.float32)
    return Nt, Nv, Ne


def predict_proba(model, Xn, Xc, bs=4096):
    model.eval(); outs = []
    with torch.no_grad():
        for i in range(0, len(Xn), bs):
            with torch.autocast("cuda", enabled=(CFG["use_amp"] and DEVICE == "cuda")):
                o = model(Xn[i:i + bs], Xc[i:i + bs])
            outs.append(F.softmax(o.float(), dim=1).cpu().numpy())
    return np.concatenate(outs, 0)


def train_one(Nt, Xc_tr, y_tr, Nv, Xc_va, y_va, Ne, Xc_te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xn_tr = torch.tensor(Nt, device=DEVICE); Xc_trg = torch.tensor(Xc_tr, device=DEVICE)
    Xn_va = torch.tensor(Nv, device=DEVICE); Xc_vag = torch.tensor(Xc_va, device=DEVICE)
    Xn_te = torch.tensor(Ne, device=DEVICE); Xc_teg = torch.tensor(Xc_te, device=DEVICE)
    yt = torch.tensor(y_tr, device=DEVICE, dtype=torch.long)
    cnt = np.bincount(y_tr, minlength=N_CLASSES)
    cw = torch.tensor(len(y_tr) / (N_CLASSES * cnt), device=DEVICE, dtype=torch.float32)
    model = FTTransformer(Nt.shape[1], CAT_CARD, d=CFG["d_token"], n_blocks=CFG["n_blocks"],
                           heads=CFG["n_heads"], attn_drop=CFG["attn_dropout"],
                           ffn_drop=CFG["ffn_dropout"], res_drop=CFG["res_dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    bs = CFG["batch_size"]; n = len(y_tr); spe = math.ceil(n / bs); total = spe * CFG["max_epochs"]
    warm = max(1, int(total * CFG["warmup_frac"]))

    def lr_at(step):
        if step < warm:
            return step / warm
        p = (step - warm) / max(1, total - warm); return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    crit = nn.CrossEntropyLoss(weight=cw)
    scaler = torch.cuda.amp.GradScaler(enabled=(CFG["use_amp"] and DEVICE == "cuda"))
    best_ba, best_state, bad = -1.0, None, 0
    for ep in range(CFG["max_epochs"]):
        model.train(); perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(CFG["use_amp"] and DEVICE == "cuda")):
                out = model(Xn_tr[idx], Xc_trg[idx]); loss = crit(out, yt[idx])
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        vproba = predict_proba(model, Xn_va, Xc_vag)
        ba = fast_balacc(y_va, vproba.argmax(1))
        if ba > best_ba + 1e-5:
            best_ba, best_state, bad = ba, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    model.load_state_dict(best_state)
    vproba = predict_proba(model, Xn_va, Xc_vag)
    tproba = predict_proba(model, Xn_te, Xc_teg)
    del model, Xn_tr, Xc_trg, Xn_va, Xc_vag, Xn_te, Xc_teg, yt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return vproba, tproba, best_ba, ep + 1


oof = np.zeros((len(train), N_CLASSES)); tp = np.zeros((len(test), N_CLASSES))
t0 = time.time()
for f, (tr, va) in enumerate(FOLDS):
    tf = time.time()
    Nt, Nv, Ne = build_fold_arrays(tr, va)
    vpr, tpr, ba, ep = train_one(Nt, XC_full[tr], y[tr], Nv, XC_full[va], y[va], Ne, XC_test, seed=SEED)
    oof[va] = vpr; tp += tpr / CFG["n_folds"]
    print(f"  fold {f + 1}/{CFG['n_folds']}: val BA={ba:.5f} (epochs={ep}) time={time.time() - tf:.1f}s", flush=True)
    del Nt, Nv, Ne; gc.collect()

oof_score = fast_balacc(y, oof.argmax(1))
print(f"\n[TabTransformer_v2] OOF BA = {oof_score:.5f}   total_time={time.time() - t0:.1f}s")

np.save('oof_tabtransformer_v2_seed3.npy', oof)
np.save('test_tabtransformer_v2_seed3.npy', tp)

INV_CLASS_MAP = {0: 'at-risk', 1: 'fit', 2: 'unhealthy'}
sub = pd.DataFrame({ID: test_id, TARGET: np.argmax(tp, axis=1)})
sub[TARGET] = sub[TARGET].map(INV_CLASS_MAP)
sub.to_csv('submission_tabtransformer_v2_seed3.csv', index=False)
print(sub.head())
