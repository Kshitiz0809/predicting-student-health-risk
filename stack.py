import os, pickle, json, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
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
    'cat': ('oof_cat.npy', 'test_cat.npy'),
    'mlp': ('oof_mlp.npy', 'test_mlp.npy'),
    'realmlp': ('oof_realmlp.npy', 'test_realmlp.npy'),
    'realmlp_seed2': ('oof_realmlp_seed2.npy', 'test_realmlp_seed2.npy'),
}
available = [m for m, (o, t) in MODEL_FILES.items() if os.path.exists(o) and os.path.exists(t)]
print("Available base models:", available)

oofs = {m: np.load(MODEL_FILES[m][0]) for m in available}
tests = {m: np.load(MODEL_FILES[m][1]) for m in available}

print("\n--- Solo scores ---")
solo_scores = {}
for m in available:
    score = balanced_accuracy_score(y, np.argmax(oofs[m], axis=1))
    solo_scores[m] = score
    print(f"  {m}: {score:.5f}")

print("\n--- Exhaustive subset + optimized-weight blend search ---")
candidates = {}
for m in available:
    candidates[(m,)] = (solo_scores[m], {m: 1.0})

for r in range(2, len(available) + 1):
    for combo in itertools.combinations(available, r):
        mats = [oofs[m] for m in combo]

        def neg_score(raw_w, mats=mats):
            w = np.abs(raw_w)
            w = w / w.sum()
            blend = sum(wi * m for wi, m in zip(w, mats))
            return -balanced_accuracy_score(y, np.argmax(blend, axis=1))

        res = minimize(neg_score, np.ones(len(mats)) / len(mats), method='Nelder-Mead',
                        options={'maxiter': 600, 'xatol': 1e-4, 'fatol': 1e-6})
        w_opt = np.abs(res.x)
        w_opt = w_opt / w_opt.sum()
        score = -res.fun
        candidates[combo] = (score, dict(zip(combo, w_opt.round(4).tolist())))

# Also try a class-balanced logistic-regression meta-learner on the full model set
meta_X = np.concatenate([oofs[m] for m in available], axis=1)
meta_X_test = np.concatenate([tests[m] for m in available], axis=1)
meta = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
meta.fit(meta_X, y)
meta_oof = meta.predict_proba(meta_X)
meta_score = balanced_accuracy_score(y, np.argmax(meta_oof, axis=1))
candidates[('lr_stack_all',)] = (meta_score, {'lr_stack_all': 1.0})

for combo, (score, weights) in sorted(candidates.items(), key=lambda kv: -kv[1][0]):
    print(f"  {combo}: {score:.5f}  weights={weights}")

best_combo, (best_score, best_weights) = max(candidates.items(), key=lambda kv: kv[1][0])
print(f"\nBEST: {best_combo}  OOF balanced accuracy = {best_score:.5f}  weights={best_weights}")

if best_combo == ('lr_stack_all',):
    best_test_probs = meta.predict_proba(meta_X_test)
else:
    best_test_probs = sum(best_weights[m] * tests[m] for m in best_combo)

sub = np.argmax(best_test_probs, axis=1)
sub_df = pd.DataFrame({'id': test_id, 'health_condition': sub})
sub_df['health_condition'] = sub_df['health_condition'].map(INV_CLASS_MAP)
sub_df.to_csv('submission_v2.csv', index=False)

with open('stack_results.json', 'w') as f:
    json.dump({
        'available_models': available,
        'solo_scores': solo_scores,
        'all_candidates': {str(k): v for k, v in candidates.items()},
        'best_combo': str(best_combo),
        'best_weights': best_weights,
        'best_oof_balanced_accuracy': float(best_score),
    }, f, indent=2)

print("\nWrote submission_v2.csv and stack_results.json")
print(sub_df.head())
print(sub_df['health_condition'].value_counts(normalize=True))
