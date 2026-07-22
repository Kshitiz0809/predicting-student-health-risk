"""
Caruana-style ensemble selection with replacement (Caruana et al. 2004), run directly
on OOF balanced accuracy rather than continuous weight optimization on probabilities.
More robust than Nelder-Mead when there are 6+ candidate members, since each step is a
simple greedy discrete choice instead of optimizing a smooth surrogate for a metric
that's actually a discontinuous function of hard argmax predictions.

Algorithm:
  1. Start from the single best model (by solo OOF score).
  2. At each step, try adding each candidate (with replacement -- a model already in the
     bag can be re-added to increase its effective weight) to the current bag; keep
     whichever addition improves the bag's OOF score the most.
  3. Stop after MAX_ITERS or when no candidate improves the score for PATIENCE rounds.
  4. Final weight per model = (times selected) / (total picks).

After building the bag, re-run the per-class probability-weight search (previously only
ever tested on solo models) on the *blended* OOF, since a blend's optimal decision
boundary need not coincide with any single member's.
"""
import os, json, pickle
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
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
}
available = [m for m, (o, t) in MODEL_FILES.items() if os.path.exists(o) and os.path.exists(t)]
print("Available base models:", available)

oofs = {m: np.load(MODEL_FILES[m][0]) for m in available}
tests = {m: np.load(MODEL_FILES[m][1]) for m in available}

solo_scores = {m: balanced_accuracy_score(y, np.argmax(oofs[m], axis=1)) for m in available}
print("\n--- Solo scores ---")
for m in sorted(solo_scores, key=lambda k: -solo_scores[k]):
    print(f"  {m}: {solo_scores[m]:.5f}")

# ── Caruana-style hill climbing with replacement ────────────────────────────
MAX_ITERS = 100
PATIENCE = 15

bag = [max(available, key=lambda m: solo_scores[m])]
bag_sum = oofs[bag[0]].copy()
best_score = balanced_accuracy_score(y, np.argmax(bag_sum, axis=1))
print(f"\nStart: bag=[{bag[0]}] score={best_score:.5f}")

no_improve = 0
history = [(bag[0], best_score)]
for it in range(MAX_ITERS):
    best_candidate, best_candidate_score, best_candidate_sum = None, -1, None
    for m in available:
        trial_sum = bag_sum + oofs[m]
        trial_pred = np.argmax(trial_sum, axis=1)
        trial_score = balanced_accuracy_score(y, trial_pred)
        if trial_score > best_candidate_score:
            best_candidate, best_candidate_score, best_candidate_sum = m, trial_score, trial_sum

    if best_candidate_score > best_score + 1e-6:
        bag.append(best_candidate)
        bag_sum = best_candidate_sum
        best_score = best_candidate_score
        no_improve = 0
        print(f"  iter {it+1}: +{best_candidate} -> score={best_score:.5f}  bag_size={len(bag)}")
    else:
        no_improve += 1
        # still add the best candidate (may plateau then improve later with more copies), but track patience
        bag.append(best_candidate)
        bag_sum = best_candidate_sum
        if best_candidate_score > best_score:
            best_score = best_candidate_score
        if no_improve >= PATIENCE:
            print(f"  stopping: no improvement for {PATIENCE} rounds")
            break

from collections import Counter
weights = Counter(bag)
total = sum(weights.values())
weights = {m: c / total for m, c in weights.items()}
print(f"\nHill-climbed bag ({len(bag)} picks): score={best_score:.5f}")
print("weights:", {m: round(w, 4) for m, w in sorted(weights.items(), key=lambda kv: -kv[1])})

hc_oof = sum(weights[m] * oofs[m] for m in weights)
hc_test = sum(weights[m] * tests[m] for m in weights)
hc_score = balanced_accuracy_score(y, np.argmax(hc_oof, axis=1))
print(f"Hill-climb blend OOF (recomputed): {hc_score:.5f}")

# ── Post-blend per-class weight search (never tested on a blend before, only solo models) ──
def neg_score(logw):
    w = np.exp(logw)
    pred = np.argmax(hc_oof * w[None, :], axis=1)
    return -balanced_accuracy_score(y, pred)

res = minimize(neg_score, np.zeros(3), method='Nelder-Mead', options={'maxiter': 500, 'xatol': 1e-4, 'fatol': 1e-6})
class_w = np.exp(res.x)
calibrated_score = -res.fun
print(f"Post-blend per-class weight calibration: {calibrated_score:.5f}  weights={class_w.round(4)}")

if calibrated_score > hc_score:
    final_oof = hc_oof * class_w[None, :]
    final_test = hc_test * class_w[None, :]
    final_score = calibrated_score
    print("-> using calibrated blend")
else:
    final_oof = hc_oof
    final_test = hc_test
    final_score = hc_score
    print("-> calibration did not help, using raw hill-climb blend")

print(f"\n=== FINAL hill-climb ensemble OOF: {final_score:.5f} ===")

sub = pd.DataFrame({'id': test_id, 'health_condition': np.argmax(final_test, axis=1)})
sub['health_condition'] = sub['health_condition'].map(INV_CLASS_MAP)
sub.to_csv('submission_hillclimb.csv', index=False)

with open('hillclimb_results.json', 'w') as f:
    json.dump({
        'available_models': available,
        'solo_scores': solo_scores,
        'bag_sequence': bag,
        'weights': weights,
        'hillclimb_oof_score': float(hc_score),
        'post_calibration_score': float(calibrated_score),
        'final_score': float(final_score),
        'class_weights': class_w.tolist(),
    }, f, indent=2)

print("\nWrote submission_hillclimb.csv and hillclimb_results.json")
print(sub.head())
print(sub['health_condition'].value_counts(normalize=True))
