# METABRIC for Scientific Visualization

Authors: Mattia Numeroso and Denis Guareschi.

Does adding DNA copy number alterations (CNA) to mRNA expression help to find tumors that share the same estrogen receptor (ER) status? The project compares three similarity networks on the same 1,980 METABRIC patients, all those with matched mRNA and CNA measured on the same primary tumor sample. The first network uses mRNA, the second uses CNA, and the third combines both with Similarity Network Fusion (SNF).

## Why ER is the reference label, and why it is only descriptive

**Biology.** The estrogen receptor is a protein (encoded by the gene ESR1) that, when estrogen binds to it, switches on genes that drive cell growth. Tumors that express it (ER+) and tumors that do not (ER−) run quite different gene programs, ER+ being mostly "luminal" and ER− often "basal-like" or HER2-driven. The status also guides therapy: hormone therapy is used for ER+ tumors. It is therefore one of the main ways in which breast cancers differ, and a sensible question to ask of a similarity network: do similar patients share it?

**Descriptive use.** ER is measured separately, by immunohistochemistry on the tissue, and it is never used to select genes, build the networks or compute the groups. We use it afterwards to describe what the networks and groups contain. Agreement with ER does not prove that the groups are "correct", that they are new subtypes, or that CNA causes the differences. Two caveats: the comparison is not on equal terms, because the mRNA genes include ESR1 and other ER-related genes; and the number of groups k is chosen using ER and subtype, so that choice is not purely unsupervised. The KNN step is the only place where ER labels are used to predict: it estimates the 43 missing values, which never enter the metrics.

## Main result

Among the ten nearest neighbors, the mean share with the same ER status, weighting ER+ and ER− equally, is **86.3% for mRNA**, **70.9% for CNA** and **83.2% for SNF**. In this sample, the fusion greatly improves CNA alone and stays slightly below mRNA. Of the 1,980 patients, 1,937 have a usable ER status (1,498 ER+ and 439 ER−).

## How to read the project

- **results_notebook.ipynb**. The notebook with all the results, tables, figures and comments (already executed: it can be read without running it again).
- **results/01-pca-tsne.png**. Six maps of the same patients, with ER status as annotation.
- **results/08-maps-by-group.png**. The same maps, colored by the groups of the spectral clustering.
- **results/02-er-agreement.png**. Main result: agreement of the neighbors on ER status and balanced mean.
- **results/03-network-and-groups.png**. SNF network ordered by cluster and composition of the groups.
- **results/04-sensitivity.png**. Comparisons by number of neighbors and number of clusters.
- **results/05-knn-labels.png**. How well the KNN guesses ER status when part of the known labels is hidden.
- **results/06-important-variables.png** and **07-top-variables.png**. Original variables (mRNA and CNA genes) that explain the SNF groups.
- **results/er-estimated.csv**. ER status estimated with the KNN for the 43 patients who do not have it. It never enters the metrics.
- **results/snf-variables.csv**. The 50 most important variables for the SNF groups, with the importance and the median of each group.
- **results/summary.json**. Metrics, projection quality, neighbor lists for two real cases, KNN and explanation results.
- **results/coordinates-and-clusters.csv**. PCA and t-SNE coordinates and the group assigned in the three views.
- **data/**. De-identified sample, two matrices for reproduction and SHA-256 fingerprints of the original files.

## Reproduction

From the project folder, with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

To run the notebook again, the libraries in `requirements-notebook.txt` are also needed:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter nbconvert --to notebook --execute --inplace results_notebook.ipynb
```

To rebuild the sample from the original files, download the four files with actual data from the [cBioPortal DataHub](https://github.com/cBioPortal/datahub/tree/master/public/brca_metabric) and save them in a folder. The large files are handled with Git LFS: LFS objects can be downloaded from the **Download** link of the file or with Git LFS.

- `data_clinical_patient.txt`
- `data_clinical_sample.txt`
- `data_mrna_illumina_microarray.txt`
- `data_cna.txt`

Then run `python prepare_data.py /path/to/sources` and `python analysis.py`. The manifest `data/selection.json` makes it possible to check the versions of the sources. The analysis normally starts from the data already included and works offline once the dependencies are installed.

## How the analysis is set up

1. **prepare_data.py**. Matches the measurements by sample ID, keeps one primary tumor sample for each patient with both measurements and includes all the eligible cases. Filters the genes by coverage of at least 95% and variance greater than zero, then selects the 500 distinct most variable genes for each data type (for CNA a gene is skipped if its absolute correlation with an already chosen gene is above 0.9: CNA is measured by chromosome segment and without this filter almost all of the 500 genes had a "twin") and imputes the missing cells with the median of the gene. The labels are used only when reading the results.
2. **methods.py**. Converts distances into similarities, fuses the local neighborhoods with SNF and computes the spectral coordinates for all three networks.
3. **analysis.py**. Compares the 10 neighbors with a measured ER (immunohistochemistry), runs PCA and t-SNE, evaluates the clusters with the ARI and repeats the comparisons for other numbers of neighbors and k. For each k from 2 to 6 it also reports the group sizes and the ARI with ER and with the subtype, and chooses the k that best matches the clinical variables (discarding the k with a group below 5%).
4. **knn_labels.py**. KNN on the network: estimates the ER of the patients without a label by looking at the 10 most similar patients with known ER. The quality is measured with a 10-fold cross-validation that hides a part of the known labels in turn.
5. **explanation.py**. Explains the groups with the original variables: a surrogate random forest that predicts the group from the 1,000 variables (500 mRNA + 500 CNA), with variable importance. No p-values or post-hoc tests are computed: with about 2,000 patients every difference would be significant, so effect measures are used (ARI, agreement among neighbors, cross-validated accuracy).
6. **figures.py**. Exports the static figures of the project.

To compare the partitions with the two ER states, the three networks use the same spectral clustering with k = 2. The sensitivity check varies k from 2 to 6. The agreement among neighbors is computed directly on the networks and does not depend on k. PCA and t-SNE are used to show the representations. Samples with missing ER stay in the graph and are excluded from the ER evaluation. The main metric gives the same weight to the mean of the ER+ cases and to the mean of the ER− cases. The molecular subtypes are a complementary descriptive reference. The analysis is exploratory and concerns this cohort.

## Additional results (chosen k, KNN, explanation)

- **Choice of k.** For all three networks the chosen k is 2 (mean of the ARI with ER and with the subtype, discarding the k with a group below 5%). With k = 2: mRNA ARI 0.63 with ER, SNF 0.38, CNA 0.03. The two SNF groups separate the luminals (LumA and LumB) from Basal, claudin-low and Her2. With CNA alone, for k ≥ 3 groups of 5 patients appear.
- **KNN.** With the mRNA network the balanced accuracy in estimating ER is 91.6% (10-fold cross-validation), with SNF 90.2% and with CNA 76.1%. Always answering ER+ would give 50% balanced. The 43 estimates use the mRNA network (32 ER+, 11 ER−).
- **Variables that explain the groups.** The surrogate random forest reconstructs the SNF groups (k = 2) with balanced accuracy of 93%. The importance is 64% mRNA and 36% CNA. The main variables are ESR1, CA12, AGR3, GATA3, FENDRR (CNA), PSAT1.
- **Selection of the CNA genes (sensitivity).** With the first version, which sorted the CNA genes by variance only, CNA and SNF gave 58.0% and 64.2%; mRNA does not change (86.3%).

## Known limitations

- ER depends on genes present among the 500 mRNA genes (ESR1, GATA3, FOXA1): the comparison with CNA is not on equal terms.
- The included sample contains only ER and subtype as clinical variables. Age, grade, stage and survival are in the original files but were not added.
- The number of neighbors and of groups was varied; the 500 genes, the 15 SNF neighbors and the 15 iterations were not. No confidence intervals on the metrics.
- The t-SNE can change the last digit of the trustworthiness across machines and versions. The other numbers are reproducible with the fixed seeds.
- k is chosen with ER and subtype (ARI): it is not a purely unsupervised choice.

[METABRIC article](https://doi.org/10.1038/nature10983) · [Data and metadata](https://www.cbioportal.org/study/summary?id=brca_metabric) · [SNF article](https://doi.org/10.1038/nmeth.2810)

## Use of AI tools

We used the large language model Claude for one purpose: code generation. Every decision was made by us: the subject to investigate, the data to use, the metrics and methods to apply, and the graphs to use. Claude translated all these indications into code. The final observation, meaning what the results tell about the starting question and where they stop, was drawn by us from the tables and figures.

All the generated code has been reviewed, verified and fine-tuned by us.

The pipeline, the sample and the metrics make it possible to reproduce the choices and the numbers reported.
