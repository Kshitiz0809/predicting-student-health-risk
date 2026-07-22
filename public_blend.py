"""
Wisdom-of-crowds blend: combine our own OOF-validated bagged-hillclimb ensemble with 6 public
Kaggle notebooks' label-only submission outputs (no OOF available for these -- can't validate
directly, so treated as lower-trust "votes" weighted by their disclosed public LB score, softmax-
normalized the same way the "post-processing-ensemble" meta-notebook does it -- a technique this
project independently rediscovered from that notebook's design).

Our own blend is included as one of the voters too, at a higher trust weight since it's the only
member with a real, leak-free OOF score behind it.
"""
import numpy as np
import pandas as pd

CLASSES = ['at-risk', 'fit', 'unhealthy']
C2I = {c: i for i, c in enumerate(CLASSES)}

test_ref = pd.read_csv('sample_submission.csv')[['id']]

# (path, disclosed score, trust weight multiplier)
# round 15: leaner, evidence-only list -- round 14's expansion to 21 sources (adding 7 with no
# disclosed score at all, just an assumed placeholder) scored WORSE on the LB (0.95105 vs
# 0.95109), so guessing at unknown sources' quality is net-harmful, not just low-value. Dropped
# every source with no real disclosed number behind it. Also dropped
# ps-s6e7-predicting-student-health-risk: it claims OOF 0.95220, but its own log shows
# "support: 740088" -- doesn't match our actual 690,088 training rows, meaning that OOF wasn't
# computed the same way ours is (likely a resampled/oversampled training set) -- not trustworthy
# without re-deriving it ourselves.
# round 15b correction: the apparent 0.95109->0.95105 regression from round 14 turned out to be
# noise (two different 14/21-source compositions landed on the identical 0.95105), not a real
# quality signal -- don't over-read small deltas here either.
# round 17: our own blend's *actual* best confirmed LB (0.95077) is now below several external
# sources' disclosed scores, so use that real number (not the higher, untested OOF figure) and a
# more modest trust multiplier -- the earlier 3x boost assumed we were the most reliable member,
# which the LB evidence no longer supports as strongly.
# round 18 -- DEDUPLICATED: three straight submissions (20/21/23-source, different weightings)
# all landed on the exact same 0.95112, which isn't noise at this point, it's saturation.
# Pairwise-agreement clustering (threshold 0.9999) found why: post_processing / student_hearth /
# external_consensus_mf / shadowcat / sol_pool / consensus_frontier are literally the same
# underlying prediction republished by 6 different authors (100.000%-99.996% mutual agreement) --
# a single "community consensus recipe" that was getting ~6x its intended vote weight and
# dominating every blend composition tried since round 16, which is exactly why reweighting or
# adding more sources never moved the score. Collapsed to one representative (the
# highest-disclosed-score member) so the vote reflects genuine diversity, not repetition.
SOURCES = [
    ('submission_bagged_hillclimb.csv', 0.95077, 1.5),  # ours -- OOF-validated, modest extra trust
    ('kaggle_kernels/public_outputs/s6e7-external-consensus-mf-lb-0-95114/submission.csv', 0.95114, 1.0),  # dedup cluster representative
    ('kaggle_kernels/public_outputs/ps-s6e7-0-95095-hill-climbing-meta-modeling/submission.csv', 0.95095, 1.0),
    ('kaggle_kernels/public_outputs/ps-s6e7-eda-ensemble-lb-0-95075/submission.csv', 0.95075, 1.0),
    ('kaggle_kernels/public_outputs/ps-s6e7-cross-family-ensemble-calibration/submission.csv', 0.95102, 1.0),
    ('kaggle_kernels/public_outputs/health-stacked-hgbc-catb-xgb-lgbm-baseline/submission.csv', 0.95001, 1.0),
    ('kaggle_kernels/public_outputs/confidence-weighted-ensemble-with-score-0-95094/submission.csv', 0.95094, 1.0),
    ('kaggle_kernels/public_outputs/health-risk-xgboost-realmlp-blend-lb-0-95070/submission.csv', 0.95070, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-external-ensemble-lb-chase-lb0-95113/submission.csv', 0.95113, 1.0),
    ('kaggle_kernels/public_outputs/student-health-risk-lightgbm-optuna-0-95014/submission.csv', 0.95014, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-student-health-risk-catboost-lgbm/submission.csv', 0.94950, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-quit-chasing-0-950-like-everyone/submission.csv', 0.94988, 1.0),
    ('kaggle_kernels/public_outputs/advanced-health-risk-optuna-k-fold-ensemble/submission.csv', 0.94997, 1.0),
    ('kaggle_kernels/public_outputs/confidence-weighted-ensemble-with-score-0-95108/submission.csv', 0.95108, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-idea2-loso-top-k-blend-lb0-95102/submission.csv', 0.95102, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-idea3-elite-disagreement-flip-lb0-95095/submission.csv', 0.95095, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-idea1-lb-weighted-blend-lb0-95091/submission.csv', 0.95091, 1.0),
    ('kaggle_kernels/public_outputs/s6e7-realmlp-hgbc-blend-rung-9/submission.csv', 0.95105, 1.0),
]

scores = np.array([s[1] for s in SOURCES])
trust = np.array([s[2] for s in SOURCES])
# softmax over (centered scores * temperature), same scaling factor the public meta-notebook used
temp = 50.0
centered = (scores - scores.mean()) * temp
base_w = np.exp(centered) / np.exp(centered).sum()
weights = base_w * trust
weights = weights / weights.sum()

print("Sources and weights:")
for (path, score, _), w in zip(SOURCES, weights):
    print(f"  {path.split('/')[-2] if '/' in path else path}: score={score:.5f} weight={w:.4f}")

N = len(test_ref)
vote = np.zeros((N, 3))
for (path, score, _), w in zip(SOURCES, weights):
    df = pd.read_csv(path).set_index('id').loc[test_ref['id']]
    labels = df['health_condition'].map(C2I).values
    one_hot = np.zeros((N, 3))
    one_hot[np.arange(N), labels] = 1.0
    vote += one_hot * w

final_pred = np.argmax(vote, axis=1)
sub = pd.DataFrame({'id': test_ref['id'], 'health_condition': [CLASSES[i] for i in final_pred]})
sub.to_csv('submission_public_blend.csv', index=False)

print("\nAgreement with our own blend:")
ours = pd.read_csv('submission_bagged_hillclimb.csv').set_index('id').loc[test_ref['id']]['health_condition'].values
agree = (sub['health_condition'].values == ours).mean()
print(f"  {agree:.5f} ({(sub['health_condition'].values != ours).sum()} rows differ)")
print("\nClass distribution:")
print(sub['health_condition'].value_counts(normalize=True))
print("\nWrote submission_public_blend.csv")
