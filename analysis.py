"""METABRIC analysis: networks, groups, agreement with ER, KNN, group explanation and figures.

Run with `python analysis.py`. It only uses the data already included in the data/ folder.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from figures import export
from knn_labels import encode_er, estimate_missing, evaluate_knn
from methods import SEED, build_networks, spectral_coordinates, group_patients
from explanation import explain_groups, merge_variables

ROOT = Path(__file__).resolve().parent
K_ER = 2                 # two groups, to compare them with ER+ and ER-
K_MAX = 6            # we try from 2 to 6 groups
MIN_SHARE = 0.05      # a group with less than 5% of the patients is suspicious
N_NEIGHBORS = 10
ER_CLASSES = ["Positive", "Negative"]


# ---------------------------------------------------------------- data loading

def load_data():
    """Reads the clinical sample and the measurements, and standardizes each column (z-score)."""
    data = pd.read_csv(ROOT / "data/sample.csv", dtype=str)
    with np.load(ROOT / "data/measurements.npz", allow_pickle=False) as file:
        if not np.array_equal(file["samples"], data["SAMPLE_ID"].to_numpy()):
            raise ValueError("sample IDs or row order differ between the sample and the measurements")
        mrna = StandardScaler().fit_transform(file["mrna"].astype(np.float64))
        cna = StandardScaler().fit_transform(file["cna"].astype(np.float64))
        mrna_genes = file["mrna_genes"]
        cna_genes = file["cna_genes"]
    return data, mrna, cna, mrna_genes, cna_genes


# ------------------------------------------------- ER agreement among neighbours

def neighbor_agreement(network, status, how_many):
    """For each patient with known ER, share of their neighbours with the same ER.

    Neighbours are searched only among patients with known ER, excluding the patient itself.
    """
    known = np.flatnonzero(status.isin(ER_CLASSES).to_numpy())
    subnetwork = network[np.ix_(known, known)].copy()
    np.fill_diagonal(subnetwork, -np.inf)
    neighbors = np.argsort(-subnetwork, axis=1, kind="stable")[:, :how_many]

    labels = status.iloc[known].to_numpy()
    agreement = (labels[neighbors] == labels[:, None]).mean(axis=1)

    per_class = {}
    for er_class in ER_CLASSES:
        per_class[er_class] = float(agreement[labels == er_class].mean())
    digest = {
        "raw": float(agreement.mean()),
        "balanced": float(np.mean(list(per_class.values()))),  # same weight for ER+ and ER-
        "per_class": per_class,
    }
    return known, known[neighbors], agreement, digest


def expected_agreement_by_chance(status):
    """Agreement that a randomly chosen neighbourhood would have (useful as a reference)."""
    counts = status.value_counts()
    n = int(counts[ER_CLASSES].sum())
    expected = {}
    for er_class in ER_CLASSES:
        expected[er_class] = (int(counts[er_class]) - 1) / (n - 1)
    balanced = float(np.mean(list(expected.values())))
    raw = sum(int(counts[c]) * expected[c] for c in ER_CLASSES) / n
    return balanced, float(raw)


# ------------------------------------------------------------ groups (clusters)

def ari(status, groups):
    """Adjusted Rand Index between the groups and a clinical label (ignores the missing ones)."""
    known = status.notna().to_numpy()
    return float(adjusted_rand_score(status[known], groups[known]))


def compare_k(coordinates, er_status, subtype):
    """Tries from 2 to K_MAX groups and measures how well they match ER and subtype."""
    results = {}
    for k in range(2, K_MAX + 1):
        groups = group_patients(coordinates, k)
        sizes = np.bincount(groups)[1:]
        results[k] = {
            "sizes": sizes.tolist(),
            "smallest_group_share": float(sizes.min() / len(groups)),
            "ari_er": ari(er_status, groups),
            "ari_subtype": ari(subtype, groups),
        }
    return results


def choose_k(per_k):
    """Chooses the k that best 'enriches' the clinical variables (average of two ARIs).

    The k values with a group that is too small are discarded; if all are discarded, we start again from all of them.
    """
    candidates = []
    for k, r in per_k.items():
        if r["smallest_group_share"] >= MIN_SHARE:
            candidates.append(k)
    if not candidates:
        candidates = list(per_k)

    best = candidates[0]
    for k in candidates:
        score = (per_k[k]["ari_er"] + per_k[k]["ari_subtype"]) / 2
        best_score = (per_k[best]["ari_er"] + per_k[best]["ari_subtype"]) / 2
        if score > best_score:
            best = k
    return best


# ---------------------------------------------------------- PCA and t-SNE

def projections(x):
    """Two 2D maps of the same set of patients: PCA and t-SNE."""
    pca = PCA(n_components=2, random_state=SEED)
    pca_plane = pca.fit_transform(x)

    # Before t-SNE the data is reduced to 30 components: less noise and less computation.
    x_reduced = PCA(n_components=min(30, x.shape[1]), random_state=SEED).fit_transform(x)
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
                max_iter=1000, random_state=SEED)
    tsne_plane = tsne.fit_transform(x_reduced)

    return {
        "pca": pca_plane,
        "tsne": tsne_plane,
        "variance": pca.explained_variance_ratio_.tolist(),
        "trustworthiness": {
            "pca": float(trustworthiness(x, pca_plane, n_neighbors=N_NEIGHBORS)),
            "tsne": float(trustworthiness(x, tsne_plane, n_neighbors=N_NEIGHBORS)),
        },
    }


# ----------------------------------------------------- two example cases

def example_cases(data, known, neighbors, agreements):
    """The patient for whom SNF improves the most (and the least) compared with mRNA alone."""
    difference = agreements["snf"] - agreements["mrna"]
    choices = [("Largest increase", int(np.argmax(difference))),
              ("Largest decrease", int(np.argmin(difference)))]
    cases = []
    for role, pos in choices:
        row = known[pos]
        example_case = {
            "role": role,
            "sample": data.iloc[row]["SAMPLE_ID"],
            "er": data.iloc[row]["ER_IHC"],
            "agreement": {},
            "neighbors": {},
        }
        for name in agreements:
            example_case["agreement"][name] = int(round(agreements[name][pos] * N_NEIGHBORS))
            table = data.iloc[neighbors[name][pos]][["SAMPLE_ID", "ER_IHC"]]
            example_case["neighbors"][name] = table.to_dict("records")
        cases.append(example_case)
    return cases


# ------------------------------------------------------------- all together

def compute(data, mrna, cna, mrna_genes, cna_genes):
    status = data["ER_IHC"]
    subtype = data["CLAUDIN_SUBTYPE"]
    networks = build_networks(mrna, cna)
    spectral = {name: spectral_coordinates(network) for name, network in networks.items()}

    # 1. ER agreement among neighbours and groups with k = 2
    metrics, neighbors, agreements, sensitivity, per_k = {}, {}, {}, {}, {}
    cluster = {}
    for name, network in networks.items():
        known, neighbors[name], agreements[name], digest = neighbor_agreement(network, status, N_NEIGHBORS)
        cluster[name] = group_patients(spectral[name], K_ER)
        metrics[name] = {
            **digest,
            "ari_er": ari(status, cluster[name]),
            "ari_subtype": ari(subtype, cluster[name]),
            "groups": np.bincount(cluster[name])[1:].tolist(),
        }

        # 2. Checks: number of neighbours and number of groups
        balanced_by_neighbors = {}
        for n in (5, 10, 20):
            balanced_by_neighbors[n] = neighbor_agreement(network, status, n)[3]["balanced"]
        per_k[name] = compare_k(spectral[name], status, subtype)
        sensitivity[name] = {
            "balanced_er_neighbors": balanced_by_neighbors,
            "ari_er_per_k": {k: r["ari_er"] for k, r in per_k[name].items()},
            "per_k": per_k[name],
            "chosen_k": choose_k(per_k[name]),
        }

    # 3. PCA and t-SNE maps. For SNF the trivial coordinates of the first axis are removed.
    spaces = {"mrna": mrna, "cna": cna, "snf": spectral["snf"][:, 1:]}
    projection_maps = {name: projections(x) for name, x in spaces.items()}

    # 4. KNN: estimate the ER of the patients who do not have it
    er = encode_er(status)
    knn = {"k": N_NEIGHBORS, "per_network": {}}
    for name, network in networks.items():
        knn["per_network"][name] = evaluate_knn(network, er, N_NEIGHBORS, SEED)
    knn["best_network"] = max(knn["per_network"],
                               key=lambda n: knn["per_network"][n]["balanced_accuracy"])
    missing, probability = estimate_missing(networks, er, N_NEIGHBORS)
    estimates = pd.DataFrame({"SAMPLE_ID": data["SAMPLE_ID"].iloc[missing].to_numpy()})
    for name in networks:
        estimates[f"er_positive_prob_{name}"] = probability[name].round(3)
    best = probability[knn["best_network"]]
    estimates["er_estimated"] = np.where(best >= 0.5, "Positive", "Negative")
    estimates["network_used"] = knn["best_network"]
    knn["n_estimated"] = len(estimates)
    knn["estimated"] = estimates["er_estimated"].value_counts().to_dict()

    # 5. Which original variables explain the groups (with the k chosen for each network)
    x, names = merge_variables(mrna, cna, mrna_genes, cna_genes)
    explanation, tables = {}, {}
    for name in networks:
        k = sensitivity[name]["chosen_k"]
        groups = group_patients(spectral[name], k)
        table, accuracy, mrna_share = explain_groups(x, names, groups, SEED)
        tables[name] = {"table": table, "groups": groups}
        explanation[name] = {
            "k": k,
            "group_sizes": np.bincount(groups)[1:].tolist(),
            "group_too_small": bool(np.bincount(groups)[1:].min() / len(groups) < MIN_SHARE),
            "surrogate_accuracy": accuracy,
            "mrna_importance_share": mrna_share,
            "top10": table.head(10)[["variable", "importance"]].to_dict("records"),
        }

    balanced, raw = expected_agreement_by_chance(status)
    summary = {
        "n_patients": len(data), "k_cluster": K_ER, "n_neighbors": N_NEIGHBORS,
        "n_known_er": len(known), "n_known_subtypes": int(subtype.notna().sum()),
        "balanced_reference": balanced, "raw_reference": raw,
        "er": status.fillna("Missing").value_counts().to_dict(),
        "metrics": metrics, "sensitivity": sensitivity,
        "projections": {n: {c: m[c] for c in ("variance", "trustworthiness")}
                       for n, m in projection_maps.items()},
        "cases": example_cases(data, known, neighbors, agreements),
        "knn": knn, "explanation": explanation,
    }
    return summary, projection_maps, cluster, networks, estimates, tables, x, names


def main():
    data, mrna, cna, mrna_genes, cna_genes = load_data()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    summary, projection_maps, cluster, networks, estimates, tables, x, names = compute(
        data, mrna, cna, mrna_genes, cna_genes)
    # Original (not standardized) copy-number values, for the CNA bar charts
    with np.load(ROOT / "data/measurements.npz", allow_pickle=False) as file:
        raw_cna = {str(g): file["cna"][:, i] for i, g in enumerate(file["cna_genes"])}
    export(results, data, projection_maps, cluster, networks, summary, tables, x, names, raw_cna)

    (results / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    estimates.to_csv(results / "er-estimated.csv", index=False)
    tables["snf"]["table"].head(50).to_csv(results / "snf-variables.csv", index=False)

    coordinates = data.copy()
    for name, projection_map in projection_maps.items():
        coordinates[f"cluster_{name}"] = cluster[name]
        for method in ("pca", "tsne"):
            coordinates[f"{name}_{method}_1"] = projection_map[method][:, 0]
            coordinates[f"{name}_{method}_2"] = projection_map[method][:, 1]
    coordinates.to_csv(results / "coordinates-and-clusters.csv", index=False)
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
