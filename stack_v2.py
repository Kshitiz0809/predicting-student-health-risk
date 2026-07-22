"""
Round 7: three upgrades to the blending machinery itself, on top of the existing 11-model
zoo (4 GBM variants + 6 RealMLP seeds + TabTransformer), per external review:

1. Per-model calibration BEFORE the weight search, not just after. Each model gets its own
   per-class multiplicative calibration (same mechanism this project has used post-blend
   since round 5, just applied per-model now), fit leak-free via 5-fold cross-fitting on
   OOF (a calibration-CV independent of any model's own training folds, since RealMLP uses
   7-fold/various seeds and the GBMs use prep.py's 5-fold -- a separate CV avoids needing to
   reconcile the two).
2. Bagged hill-climb: the plain Caruana hill-climb in hillclimb_stack.py is a single greedy
   path over one OOF matrix and can overfit its own selection (~0.0001-0.0003, per Caruana
   et al.) -- symptom already visible in round 6, where the *lowest*-solo-score RealMLP seed
   got the *highest* blend weight. Fix: run the hill-climb N_BAGS times, each on a bootstrap
   resample of the rows, and average the resulting weight vectors.
3. L2 meta-learner: a class-weighted multinomial logistic regression stacked on the
   calibrated OOF probability matrix (33 features = 11 models x 3 classes), fit via the same
   leak-free cross-fitting. Round-1 stacking failed because all base models shared one
   feature view; the zoo is different now (RealMLP has independent preprocessing,
   TabTransformer is architecturally distinct), so this is a new experiment, not a repeat.

Produces two candidate submissions for the Kaggle 2-slot hedge: the bagged-hill-climb blend
and the meta-learner stack -- deliberately different constructions, not two near-identical
files.
"""
import os, json, pickle, time
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize

with open('prep_data.pkl', 'rb') as f:
    d = pickle.load(f)
y = d['y'].values
test_id = d['test_id']
CLASS_MAP = d['CLASS_MAP']
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}

MODEL_FILES = {
    'lgbm': ('oof_lgbm.npy', 'test_lgbm.npy'),
    'xgb': ('oof_xgb.npy', 'test_xgb.npy'),
    'xgb_seed2': ('oof_xgb_seed2.npy', 'test_xgb_seed2.npy'),
    'xgb_ovr': ('oof_xgb_ovr.npy', 'test_xgb_ovr.npy'),
    'cat': ('oof_cat.npy', 'test_cat.npy'),
    'mlp': ('oof_mlp.npy', 'test_mlp.npy'),
    'realmlp': ('oof_realmlp.npy', 'test_realmlp.npy'),
    'realmlp_seed2': ('oof_realmlp_seed2.npy', 'test_realmlp_seed2.npy'),
    'realmlp_seed3': ('oof_realmlp_seed3.npy', 'test_realmlp_seed3.npy'),
    'realmlp_seed4': ('oof_realmlp_seed4.npy', 'test_realmlp_seed4.npy'),
    'realmlp_seed5': ('oof_realmlp_seed5.npy', 'test_realmlp_seed5.npy'),
    'realmlp_seed6': ('oof_realmlp_seed6.npy', 'test_realmlp_seed6.npy'),
    'tabtransformer': ('oof_tabtransformer.npy', 'test_tabtransformer.npy'),
    'realmlp_fe': ('oof_realmlp_fe.npy', 'test_realmlp_fe.npy'),
    'realmlp_fe_seed2': ('oof_realmlp_fe_seed2.npy', 'test_realmlp_fe_seed2.npy'),
    'realmlp_fe_seed3': ('oof_realmlp_fe_seed3.npy', 'test_realmlp_fe_seed3.npy'),
    'tabtransformer_v2': ('oof_tabtransformer_v2.npy', 'test_tabtransformer_v2.npy'),
    'tabtransformer_v2_seed2': ('oof_tabtransformer_v2_seed2.npy', 'test_tabtransformer_v2_seed2.npy'),
    'tabtransformer_v2_seed3': ('oof_tabtransformer_v2_seed3.npy', 'test_tabtransformer_v2_seed3.npy'),
    'autogluon': ('oof_autogluon.npy', 'test_autogluon.npy'),
    # ── Kaggle-trained (fresh seeds / more RAM+GPU, see kaggle_kernels/) ──
    'lgbm_kaggle': ('oof_lgbm_kaggle.npy', 'test_lgbm_kaggle.npy'),
    'xgb_kaggle': ('oof_xgb_kaggle.npy', 'test_xgb_kaggle.npy'),
    'xgb_ovr_kaggle': ('oof_xgb_ovr_kaggle.npy', 'test_xgb_ovr_kaggle.npy'),
    'cat_kaggle': ('oof_cat_kaggle.npy', 'test_cat_kaggle.npy'),
    'realmlp_kaggle_1': ('oof_realmlp_kaggle_1.npy', 'test_realmlp_kaggle_1.npy'),
    'realmlp_kaggle_2': ('oof_realmlp_kaggle_2.npy', 'test_realmlp_kaggle_2.npy'),
    'realmlp_kaggle_3': ('oof_realmlp_kaggle_3.npy', 'test_realmlp_kaggle_3.npy'),
    'realmlp_kaggle_4': ('oof_realmlp_kaggle_4.npy', 'test_realmlp_kaggle_4.npy'),
    'realmlp_kaggle_5': ('oof_realmlp_kaggle_5.npy', 'test_realmlp_kaggle_5.npy'),
    'realmlp_kaggle_6': ('oof_realmlp_kaggle_6.npy', 'test_realmlp_kaggle_6.npy'),
    'realmlp_kaggle_7': ('oof_realmlp_kaggle_7.npy', 'test_realmlp_kaggle_7.npy'),
    'realmlp_kaggle_8': ('oof_realmlp_kaggle_8.npy', 'test_realmlp_kaggle_8.npy'),
    'realmlp_fe_kaggle_1': ('oof_realmlp_fe_kaggle_1.npy', 'test_realmlp_fe_kaggle_1.npy'),
    'realmlp_fe_kaggle_2': ('oof_realmlp_fe_kaggle_2.npy', 'test_realmlp_fe_kaggle_2.npy'),
    'realmlp_fe_kaggle_3': ('oof_realmlp_fe_kaggle_3.npy', 'test_realmlp_fe_kaggle_3.npy'),
    'realmlp_fe_kaggle_4': ('oof_realmlp_fe_kaggle_4.npy', 'test_realmlp_fe_kaggle_4.npy'),
    'tabtransformer_v2_kaggle_1': ('oof_tabtransformer_v2_kaggle_1.npy', 'test_tabtransformer_v2_kaggle_1.npy'),
    'tabtransformer_v2_kaggle_2': ('oof_tabtransformer_v2_kaggle_2.npy', 'test_tabtransformer_v2_kaggle_2.npy'),
    'tabtransformer_v2_kaggle_3': ('oof_tabtransformer_v2_kaggle_3.npy', 'test_tabtransformer_v2_kaggle_3.npy'),
    'tabtransformer_v2_kaggle_4': ('oof_tabtransformer_v2_kaggle_4.npy', 'test_tabtransformer_v2_kaggle_4.npy'),
    'tabtransformer_v2_kaggle_5': ('oof_tabtransformer_v2_kaggle_5.npy', 'test_tabtransformer_v2_kaggle_5.npy'),
    'autogluon_kaggle': ('oof_autogluon_kaggle.npy', 'test_autogluon_kaggle.npy'),
    'realmlp_public': ('oof_realmlp_public.npy', 'test_realmlp_public.npy'),
    'logreg_stacker_public': ('oof_logreg_stacker_public.npy', 'test_logreg_stacker_public.npy'),
    'ftt_masaya_public': ('oof_ftt_masaya_public.npy', 'test_ftt_masaya_public.npy'),
    'yunsuxiaozi_public': ('oof_yunsuxiaozi_public.npy', 'test_yunsuxiaozi_public.npy'),
    'stephentarter_lgb_public': ('oof_stephentarter_lgb_public.npy', 'test_stephentarter_lgb_public.npy'),
    'xgb_masaya_public': ('oof_xgb_masaya_public.npy', 'test_xgb_masaya_public.npy'),
    'repleaf_masaya_public': ('oof_repleaf_masaya_public.npy', 'test_repleaf_masaya_public.npy'),
    'stephentarter_cat_public': ('oof_stephentarter_cat_public.npy', 'test_stephentarter_cat_public.npy'),
    'hgbc_te': ('oof_hgbc_te.npy', 'test_hgbc_te.npy'),
    'xgb_te': ('oof_xgb_te.npy', 'test_xgb_te.npy'),
    'lgbm_te': ('oof_lgbm_te.npy', 'test_lgbm_te.npy'),
    'cat_te': ('oof_cat_te.npy', 'test_cat_te.npy'),
}
available = [m for m, (o, t) in MODEL_FILES.items() if os.path.exists(o) and os.path.exists(t)]
print("Available base models:", available)

oofs = {m: np.load(MODEL_FILES[m][0]) for m in available}
tests = {m: np.load(MODEL_FILES[m][1]) for m in available}

solo_scores = {m: balanced_accuracy_score(y, np.argmax(oofs[m], axis=1)) for m in available}
print("\n--- Solo (raw) scores ---")
for m in sorted(solo_scores, key=lambda k: -solo_scores[k]):
    print(f"  {m}: {solo_scores[m]:.5f}")

# ── Step 1: leak-free per-model per-class calibration ───────────────────────────────────
CAL_FOLDS = 5
CAL_SEED = 777
cal_skf = StratifiedKFold(n_splits=CAL_FOLDS, shuffle=True, random_state=CAL_SEED)
cal_splits = list(cal_skf.split(np.zeros(len(y)), y))


def fit_class_weights(oof_probs, y_true):
    def neg_score(logw):
        w = np.exp(logw)
        pred = np.argmax(oof_probs * w[None, :], axis=1)
        return -balanced_accuracy_score(y_true, pred)
    res = minimize(neg_score, np.zeros(3), method='Nelder-Mead',
                    options={'maxiter': 300, 'xatol': 1e-4, 'fatol': 1e-6})
    return np.exp(res.x)


print("\n--- Per-model leak-free calibration (5-fold cross-fit) ---")
cal_oofs, cal_tests = {}, {}
for m in available:
    cal_oof_m = np.zeros_like(oofs[m])
    fold_ws = []
    for tr_idx, val_idx in cal_splits:
        w = fit_class_weights(oofs[m][tr_idx], y[tr_idx])
        cal_oof_m[val_idx] = oofs[m][val_idx] * w[None, :]
        fold_ws.append(w)
    cal_oofs[m] = cal_oof_m
    mean_w = np.mean(fold_ws, axis=0)
    cal_tests[m] = tests[m] * mean_w[None, :]
    raw_s = solo_scores[m]
    cal_s = balanced_accuracy_score(y, np.argmax(cal_oof_m, axis=1))
    print(f"  {m}: raw={raw_s:.5f}  calibrated={cal_s:.5f}  (delta={cal_s - raw_s:+.5f})  mean_w={mean_w.round(3)}")

# ── Step 2: bagged hill-climb over calibrated OOF ────────────────────────────────────────
N_BAGS = 30
MAX_ITERS = 60
PATIENCE = 10
rng = np.random.RandomState(2024)


def run_hillclimb(idx):
    yy = y[idx]
    oo = {m: cal_oofs[m][idx] for m in available}
    bag = [max(available, key=lambda m: balanced_accuracy_score(yy, np.argmax(oo[m], axis=1)))]
    bag_sum = oo[bag[0]].copy()
    best_score = balanced_accuracy_score(yy, np.argmax(bag_sum, axis=1))
    no_improve = 0
    for it in range(MAX_ITERS):
        best_c, best_c_score, best_c_sum = None, -1, None
        for m in available:
            trial_sum = bag_sum + oo[m]
            s = balanced_accuracy_score(yy, np.argmax(trial_sum, axis=1))
            if s > best_c_score:
                best_c, best_c_score, best_c_sum = m, s, trial_sum
        bag.append(best_c)
        bag_sum = best_c_sum
        if best_c_score > best_score + 1e-6:
            best_score = best_c_score
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break
    from collections import Counter
    counts = Counter(bag)
    total = sum(counts.values())
    return {m: c / total for m, c in counts.items()}


print(f"\n--- Bagged hill-climb: {N_BAGS} bootstrap runs ---")
t0 = time.time()
all_weights = []
n = len(y)
for b in range(N_BAGS):
    idx = rng.randint(0, n, size=n)  # bootstrap with replacement
    w = run_hillclimb(idx)
    all_weights.append(w)
    if (b + 1) % 5 == 0:
        print(f"  bag {b+1}/{N_BAGS} done, {time.time()-t0:.1f}s elapsed", flush=True)

avg_w = {m: np.mean([w.get(m, 0.0) for w in all_weights]) for m in available}
tot = sum(avg_w.values())
avg_w = {m: v / tot for m, v in avg_w.items()}
print("\nBagged hill-climb averaged weights:")
for m in sorted(avg_w, key=lambda k: -avg_w[k]):
    if avg_w[m] > 1e-4:
        print(f"  {m}: {avg_w[m]:.4f}")

hc_oof = sum(avg_w[m] * cal_oofs[m] for m in available)
hc_test = sum(avg_w[m] * cal_tests[m] for m in available)
hc_score = balanced_accuracy_score(y, np.argmax(hc_oof, axis=1))
print(f"\nBagged hill-climb blend OOF: {hc_score:.5f}")

# ── Step 3: L2 meta-learner (class-weighted logistic regression), leak-free cross-fit ──
print("\n--- L2 meta-learner (multinomial logistic regression on stacked calibrated OOF) ---")
meta_X = np.concatenate([cal_oofs[m] for m in available], axis=1)
meta_X_test = np.concatenate([cal_tests[m] for m in available], axis=1)
meta_oof = np.zeros((n, 3))
meta_test_accum = np.zeros((len(test_id), 3))
for tr_idx, val_idx in cal_splits:
    clf = LogisticRegression(class_weight='balanced', max_iter=2000, C=1.0)
    clf.fit(meta_X[tr_idx], y[tr_idx])
    meta_oof[val_idx] = clf.predict_proba(meta_X[val_idx])
    meta_test_accum += clf.predict_proba(meta_X_test) / CAL_FOLDS
meta_score = balanced_accuracy_score(y, np.argmax(meta_oof, axis=1))
print(f"Meta-learner OOF: {meta_score:.5f}")

# ── Step 4: per-class multiplier grid search on the better of the two blends ────────────
if hc_score >= meta_score:
    final_name, final_oof, final_test = 'bagged_hillclimb', hc_oof, hc_test
else:
    final_name, final_oof, final_test = 'meta_learner', meta_oof, meta_test_accum
print(f"\nBetter blend: {final_name} ({max(hc_score, meta_score):.5f})")

print("\n--- Per-class multiplier grid search (at-risk fixed at 1.0) ---")
grid = np.arange(0.8, 1.51, 0.02)
best_grid_score, best_grid_w = -1, (1.0, 1.0, 1.0)
for w_fit in grid:
    for w_unh in grid:
        pred = np.argmax(final_oof * np.array([1.0, w_fit, w_unh])[None, :], axis=1)
        s = balanced_accuracy_score(y, pred)
        if s > best_grid_score:
            best_grid_score, best_grid_w = s, (1.0, w_fit, w_unh)
print(f"Grid search best: {best_grid_score:.5f}  weights={best_grid_w}")

if best_grid_score > max(hc_score, meta_score):
    final_oof = final_oof * np.array(best_grid_w)[None, :]
    final_test = final_test * np.array(best_grid_w)[None, :]
    final_score = best_grid_score
    print("-> grid calibration improved the blend, applying it")
else:
    final_score = max(hc_score, meta_score)
    print("-> grid calibration did not improve, keeping raw blend")

print(f"\n=== FINAL ({final_name}) OOF: {final_score:.5f} ===")

# ── Write both candidate submissions (deliberately different constructions) ─────────────
sub_hc = pd.DataFrame({'id': test_id, 'health_condition': np.argmax(hc_test, axis=1)})
sub_hc['health_condition'] = sub_hc['health_condition'].map(INV_CLASS_MAP)
sub_hc.to_csv('submission_bagged_hillclimb.csv', index=False)

sub_meta = pd.DataFrame({'id': test_id, 'health_condition': np.argmax(meta_test_accum, axis=1)})
sub_meta['health_condition'] = sub_meta['health_condition'].map(INV_CLASS_MAP)
sub_meta.to_csv('submission_meta_learner.csv', index=False)

with open('stack_v2_results.json', 'w') as f:
    json.dump({
        'available_models': available,
        'solo_scores': solo_scores,
        'calibrated_solo_scores': {m: float(balanced_accuracy_score(y, np.argmax(cal_oofs[m], axis=1))) for m in available},
        'bagged_hillclimb_weights': avg_w,
        'bagged_hillclimb_oof': float(hc_score),
        'meta_learner_oof': float(meta_score),
        'grid_search_best_score': float(best_grid_score),
        'grid_search_best_weights': best_grid_w,
        'final_choice': final_name,
        'final_score': float(final_score),
    }, f, indent=2)

print("\nWrote submission_bagged_hillclimb.csv, submission_meta_learner.csv, stack_v2_results.json")
