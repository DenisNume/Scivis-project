"""KNN on the similarity network to estimate the ER status of patients who don't have it.

Idea: an unlabelled patient looks at the k most similar patients among those with a known ER status
and takes the most frequent label, giving more weight to the most similar neighbours.
The network is built only from mRNA and CNA, so the labels do not enter the network.
"""

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

# Numeric encoding: 1 = ER+, 0 = ER-, -1 = ER unknown
POSITIVE, NEGATIVE, UNKNOWN = 1, 0, -1


def encode_er(status):
    """Turns the ER_IHC column (text) into an array of 1, 0 and -1."""
    codes = np.full(len(status), UNKNOWN)
    codes[(status == "Positive").to_numpy()] = POSITIVE
    codes[(status == "Negative").to_numpy()] = NEGATIVE
    return codes


def er_positive_probability(network, er, to_estimate, k):
    """For each patient in `to_estimate` (the patients to estimate), computes the weighted share of ER+ neighbours.

    `er` contains 1, 0 or -1: patients with -1 are never used as neighbours.
    """
    known = np.flatnonzero(er != UNKNOWN)
    probability = []
    for i in to_estimate:
        similarities = network[i, known]
        best_ones = np.argsort(-similarities, kind="stable")[:k]
        neighbors = known[best_ones]
        weights = network[i, neighbors]
        if weights.sum() == 0:
            probability.append(0.5)  # no information: undecided
        else:
            positive_weight = weights[er[neighbors] == POSITIVE].sum()
            probability.append(positive_weight / weights.sum())
    return np.array(probability)


def evaluate_knn(network, er, k, seed):
    """Hides in turn 10% of the known labels and tries to guess them.

    Runs a 10-fold cross-validation. The hidden labels are not used as
    neighbours, so the test is honest.
    """
    known = np.flatnonzero(er != UNKNOWN)
    probability = np.zeros(len(er))
    split = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    for _, hidden in split.split(known, er[known]):
        hidden_indices = known[hidden]
        er_visible = er.copy()
        er_visible[hidden_indices] = UNKNOWN
        probability[hidden_indices] = er_positive_probability(network, er_visible, hidden_indices, k)

    true_labels = er[known]
    predicted = (probability[known] >= 0.5).astype(int)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted)),
        "raw_accuracy": float((true_labels == predicted).mean()),
        "er_positive_sensitivity": float((predicted[true_labels == POSITIVE] == POSITIVE).mean()),
        "er_negative_specificity": float((predicted[true_labels == NEGATIVE] == NEGATIVE).mean()),
    }


def estimate_missing(networks, er, k):
    """Estimates ER for the patients without a label, with each of the three networks."""
    missing = np.flatnonzero(er == UNKNOWN)
    estimates = {}
    for name, network in networks.items():
        estimates[name] = er_positive_probability(network, er, missing, k)
    return missing, estimates
