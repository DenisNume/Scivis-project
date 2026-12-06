"""Patient similarity networks, SNF fusion and spectral clustering."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import spectral_embedding
from sklearn.metrics import pairwise_distances

SEED = 42
SNF_NEIGHBORS = 15   # how many neighbours each patient looks at during fusion
ITERATIONS = 15   # how many times the two networks update each other
MU = 0.5          # kernel hyperparameter (value suggested by the SNF paper)
SPECTRAL_COORDINATES = 6  # how many coordinates to compute: at most the number of groups tried (k <= 6)


def nearest_neighbors(distances, how_many):
    """For each patient, the indices of the `how_many` closest patients (the patient itself excluded)."""
    d = distances.copy()
    np.fill_diagonal(d, np.inf)  # a patient is not a neighbour of itself
    return np.argsort(d, axis=1, kind="stable")[:, :how_many]


def normalize_network(weights):
    """Half of the weight goes on the diagonal, the other half on the other patients."""
    matrix = weights.copy()
    np.fill_diagonal(matrix, 0)
    matrix = matrix / (2 * matrix.sum(axis=1, keepdims=True))
    np.fill_diagonal(matrix, 0.5)
    return matrix


def make_symmetric(matrix):
    """Average of the matrix and its transpose, with a zero diagonal."""
    network = (matrix + matrix.T) / 2
    np.fill_diagonal(network, 0)
    return network


def initial_network(data):
    """Similarity network of a single measure (mRNA or CNA).

    Returns two patient x patient matrices:
    - the full network, with the similarity between all pairs;
    - the local network, which keeps only the 15 neighbours of each patient.
    """
    n = len(data)
    distances = pairwise_distances(data)
    neighbors = nearest_neighbors(distances, SNF_NEIGHBORS)

    # The average distance from one's own neighbours tells how "dense" each patient's area is.
    rows = np.arange(n)[:, None]
    mean_distance = distances[rows, neighbors].mean(axis=1)
    width = MU * (mean_distance[:, None] + mean_distance[None, :] + distances) / 3
    width = np.maximum(width, 1e-12)  # avoids division by zero
    weights = np.exp(-0.5 * (distances / width) ** 2)  # small distance means high weight

    # Local network: for each patient I keep only the weights towards the 15 neighbours, normalized to sum 1.
    local_ = np.zeros((n, n))
    for i in range(n):
        neighbor_weights = weights[i, neighbors[i]]
        local_[i, neighbors[i]] = neighbor_weights / neighbor_weights.sum()

    return normalize_network(weights), local_


def build_networks(mrna, cna):
    """Returns the three networks: mRNA, CNA and the SNF fused network."""
    mrna_network, local_mrna = initial_network(mrna)
    cna_network, local_cna = initial_network(cna)
    networks = {"mrna": make_symmetric(mrna_network), "cna": make_symmetric(cna_network)}

    # SNF: at each round each network is updated using its neighbours and the other network.
    for _ in range(ITERATIONS):
        new_mrna = local_mrna @ cna_network @ local_mrna.T
        new_cna = local_cna @ mrna_network @ local_cna.T
        mrna_network = normalize_network(new_mrna)
        cna_network = normalize_network(new_cna)

    networks["snf"] = make_symmetric((mrna_network + cna_network) / 2)
    return networks


def spectral_coordinates(network):
    """Eigenvectors of the network's Laplacian: each patient becomes a point in 6 dimensions."""
    return spectral_embedding(network, n_components=SPECTRAL_COORDINATES, drop_first=False,
                              random_state=SEED)


def group_patients(coordinates, k):
    """K-means on k spectral coordinates. Returns the groups numbered from 1 to k."""
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    return kmeans.fit_predict(coordinates[:, :k]) + 1
