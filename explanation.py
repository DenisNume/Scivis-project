"""Explains the groups with the original variables (mRNA and CNA genes).

A "surrogate" random forest tries to guess the group from the original variables;
if it succeeds on patients it has never seen, the most important variables are the ones that distinguish the groups.
No significance test: with about 2000 patients every difference would turn out significant.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def merge_variables(mrna, cna, mrna_genes, cna_genes):
    """Puts mRNA and CNA in the same table, with a unique name for each column."""
    x = np.hstack([mrna, cna])
    names = ["mRNA:" + g for g in mrna_genes] + ["CNA:" + g for g in cna_genes]
    return x, np.array(names)


def explain_groups(x, names, groups, seed):
    """Returns the table of variables and the accuracy of the surrogate model."""
    forest = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed
    )

    # The surrogate is only valid if it guesses the group of patients it has never seen.
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    predicted = cross_val_predict(forest, x, groups, cv=split)
    accuracy = float(balanced_accuracy_score(groups, predicted))

    forest.fit(x, groups)
    importance = forest.feature_importances_

    group_labels = np.unique(groups)

    table = pd.DataFrame({
        "variable": names,
        "modality": [n.split(":")[0] for n in names],
        "importance": importance,
    })
    for g in group_labels:
        table[f"group_median_{g}"] = np.median(x[groups == g], axis=0)
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)

    # How much of the total importance (sum = 1) belongs to the mRNA variables
    is_mrna = np.array([n.startswith("mRNA:") for n in names])
    mrna_share = float(importance[is_mrna].sum())
    return table, accuracy, mrna_share
