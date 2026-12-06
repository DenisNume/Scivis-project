"""Prepares the data: matches mRNA and CNA per sample and saves a compact file in data/.

Usage: python prepare_data.py /path/to/the/four/METABRIC/files
(only needed to rebuild data/; the analysis already starts from the included files)
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
N_GENES = 500                  # genes kept for each measure
MIN_COVERAGE = 0.95       # a gene must have at least 95% of its values
TWIN_THRESHOLD = 0.9          # two genes with |correlation| above this threshold are "twins"
RNA = "data_mrna_illumina_microarray.txt"
CNA = "data_cna.txt"
PATIENTS = "data_clinical_patient.txt"
SAMPLES = "data_clinical_sample.txt"
SOURCE = "https://github.com/cBioPortal/datahub/tree/master/public/brca_metabric"


def measurement_sample_ids(filepath):
    """Reads only the header: the first two columns are the genes, the rest are the samples."""
    header = pd.read_csv(filepath, sep="\t", comment="#", nrows=0).columns
    return set(header[2:])


def select_patients(folder):
    """Keeps one primary tumour sample per patient, with both mRNA and CNA available."""
    clinica = pd.read_csv(folder / PATIENTS, sep="\t", comment="#", dtype=str,
                          usecols=["PATIENT_ID", "ER_IHC", "CLAUDIN_SUBTYPE"])
    samples = pd.read_csv(folder / SAMPLES, sep="\t", comment="#", dtype=str,
                           usecols=["PATIENT_ID", "SAMPLE_ID", "SAMPLE_TYPE"])

    ids_rna = measurement_sample_ids(folder / RNA)
    ids_cna = measurement_sample_ids(folder / CNA)
    in_common = ids_rna & ids_cna

    is_in_common = samples["SAMPLE_ID"].isin(in_common)
    is_primary = samples["SAMPLE_TYPE"].str.contains("primary", case=False, na=False)
    primaries = samples[is_in_common & is_primary]
    # if a patient has several primary samples I keep the first one in ID order
    unique_values = primaries.sort_values("SAMPLE_ID").drop_duplicates("PATIENT_ID")
    if unique_values.empty:
        raise ValueError("No patient with a primary sample and two matched measures")

    data = unique_values.merge(clinica, on="PATIENT_ID", how="left", validate="one_to_one")
    data = data.sort_values("PATIENT_ID").reset_index(drop=True)
    data = data[["PATIENT_ID", "SAMPLE_ID", "ER_IHC", "CLAUDIN_SUBTYPE"]]

    # Cleaning the labels. In the original file "Positive" is misspelled "Positve".
    er = data["ER_IHC"].str.strip().str.title().replace({"Positve": "Positive"})
    data["ER_IHC"] = er.where(er.isin(["Positive", "Negative"]))  # anything else becomes missing
    data["CLAUDIN_SUBTYPE"] = data["CLAUDIN_SUBTYPE"].replace(["NC", "Unknown", "Not Available"], np.nan)

    counts = {
        "available_samples": {
            "mrna": len(ids_rna), "cna": len(ids_cna), "in_common": len(in_common),
            "primaries_in_common": len(primaries), "unique_primary_patients": len(unique_values),
        },
        "analyzed_patients": len(data),
        "er_ihc": data["ER_IHC"].fillna("Missing").value_counts().to_dict(),
        "subtypes": data["CLAUDIN_SUBTYPE"].fillna("Missing").value_counts().to_dict(),
    }
    return data, counts


def fill_with_median(values):
    """From a gene x patient table to a numeric matrix, with the gaps filled by the gene's median."""
    x = values.to_numpy(dtype=np.float64)
    missing = ~np.isfinite(x)
    x = np.where(missing, np.nanmedian(x, axis=1, keepdims=True), x)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values after filling")
    return x, int(missing.sum())


def choose_without_twins(x, how_many):
    """Positions of the first `how_many` genes (x is genes x patients, already sorted by variance)
    that have no twin among those already chosen: a gene is skipped if its correlation
    with a chosen one exceeds TWIN_THRESHOLD (in absolute value)."""
    z = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    n_patients = x.shape[1]
    chosen = []
    for i in range(len(z)):
        if chosen and (np.abs(z[chosen] @ z[i]) / n_patients).max() > TWIN_THRESHOLD:
            continue
        chosen.append(i)
        if len(chosen) == how_many:
            return chosen
    raise ValueError(f"Only {len(chosen)} non-redundant genes available")


def read_measurement(filepath, sample_ids, without_twins=False):
    """Reads a measure (mRNA or CNA) and keeps 500 genes, in decreasing variance order.

    With without_twins=True it skips the genes almost identical to one already chosen (needed for the CNA,
    where neighbouring genes on the same chromosome have the same value).
    """
    gene_column = "Hugo_Symbol"
    table = pd.read_csv(
        filepath, sep="\t", comment="#", usecols=[gene_column, *sample_ids],
        dtype={sample: np.float32 for sample in sample_ids},
        na_values=["NA", "N/A", "NaN", "null", "NULL"],
    )
    values = table[sample_ids]

    # A gene is only usable if it has almost all its values and if it varies from patient to patient.
    coverage = values.notna().mean(axis=1)
    variance = values.var(axis=1, ddof=0)
    usable = (coverage >= MIN_COVERAGE) & (variance > 0) & table[gene_column].notna()

    candidates = pd.DataFrame({gene_column: table[gene_column], "variance": variance})
    candidates = candidates[usable]
    candidates = candidates.sort_values(["variance", gene_column], ascending=[False, True])
    distinct = candidates.drop_duplicates(gene_column)  # a gene can appear in several rows

    if without_twins:
        all_items, _ = fill_with_median(values.loc[distinct.index])
        chosen = distinct.iloc[choose_without_twins(all_items, N_GENES)]
    else:
        chosen = distinct.head(N_GENES)
    if len(chosen) != N_GENES:
        raise ValueError(f"Only {len(chosen)} usable genes in {filepath.name}")

    x, n_missing = fill_with_median(values.loc[chosen.index])  # genes x patients
    counts = {
        "original_rows": len(table),
        "rows_with_coverage": int((coverage >= MIN_COVERAGE).sum()),
        "eligible_rows": len(candidates),
        "eligible_distinct_genes": len(distinct),
        "without_twins": without_twins,
    }
    # Rows = patients, columns = genes
    return x.T.astype(np.float32), chosen[gene_column].to_numpy(dtype=str), n_missing, counts


def sha256_fingerprint(filepath):
    """File fingerprint: used to check that whoever reproduces it uses the same version."""
    return hashlib.sha256(filepath.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Folder with the four official METABRIC files")
    args = parser.parse_args()

    data, counts = select_patients(args.sources)
    ids = data["SAMPLE_ID"].tolist()
    mrna, mrna_genes, missing_mrna, mrna_filters = read_measurement(args.sources / RNA, ids)
    cna, cna_genes, missing_cna, cna_filters = read_measurement(args.sources / CNA, ids, without_twins=True)

    data_folder = ROOT / "data"
    data_folder.mkdir(exist_ok=True)
    data.to_csv(data_folder / "sample.csv", index=False)
    np.savez_compressed(
        data_folder / "measurements.npz", mrna=mrna, cna=cna, mrna_genes=mrna_genes,
        cna_genes=cna_genes, samples=np.array(ids, dtype=str),
    )

    description = {
        "source": SOURCE, **counts,
        "features_per_modality": N_GENES,
        "cna_twin_threshold": TWIN_THRESHOLD,
        "gene_filters": {"mrna": mrna_filters, "cna": cna_filters},
        "imputed_cells": {"mrna": missing_mrna, "cna": missing_cna},
        "sha256_sources": {name: sha256_fingerprint(args.sources / name)
                            for name in (PATIENTS, SAMPLES, RNA, CNA)},
    }
    (data_folder / "selection.json").write_text(json.dumps(description, indent=2), encoding="utf-8")
    print_line = {k: v for k, v in description.items() if k != "sha256_sources"}
    print(json.dumps(print_line, indent=2))


if __name__ == "__main__":
    main()
