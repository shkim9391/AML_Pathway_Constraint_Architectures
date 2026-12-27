# Source data

The main manuscript analyzes longitudinal single-cell transcriptomic datasets from the Gene Expression Omnibus (GEO). Raw or access-controlled datasets should be obtained from their original repositories, not copied into this Git repository.

## Dataset roles and access

| Accession | Role | Source |
| --- | --- | --- |
| GSE235063 | Primary pediatric AML longitudinal analysis | [GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE235063) |
| GSE116256 | Primary adult AML longitudinal analysis and harmonized stress test | [GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116256) |
| GSE235923 | Exploratory pediatric therapy-associated analysis (Steps 01–08) | [GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE235923) |

Consult the original records for sample metadata, downloadable processed files, original publications, and access restrictions. If underlying data require authorization (e.g., through the European Genome-phenome Archive), obtain the required access directly and follow its terms. Availability of a GEO record does not imply that all underlying data are unrestricted.

## Suggested local layout

The following is a portable layout for local downloads, **not** a claim that the current scripts already use these paths:

```text
data/
├── README.md
├── GSE235063/
│   └── GSE235063_RAW/
├── GSE116256/
│   └── GSE116256_Raw/
└── GSE235923/
    └── GSE235923_RAW/
```

The original workflow uses dataset-specific raw directories and generated manifests. Preserve original sample and file identifiers and adjust each script's paths to the actual local location. On case-sensitive platforms, distinguish `GSE116256_Raw` from `GSE116256_RAW`.

### Pediatric AML input inventory

The recorded workflow for GSE235063 uses the processed longitudinal cohort manifest and sample-specific barcode, gene, expression-matrix and metadata files:

- `longitudinal_cohort_manifest_processed.csv`
- `*_processed_barcodes.tsv.gz`
- `*_processed_genes.tsv.gz`
- `*_processed_matrix.mtx.gz`
- `*_processed_metadata.tsv.gz`

Confirm the exact manifest origin and required columns in Steps 17–19 before running. The manifest and the downloaded sample files must agree on patient identity, disease stage, and file/sample pairing.

### Adult AML input inventory

The recorded workflow for GSE116256 uses sample-specific expression and annotation tables (e.g., `GSM*_AML*dem.txt.gz` and `GSM*_AML*anno.txt.gz`). Steps 09–11 inventory these files, align barcodes, build the AnnData object, and assign the malignant-cell labels used for analysis.

### Exploratory inputs

Steps 01–08 also use GSE235063 and GSE235923 in a separate molecular-module workflow. These exploratory analyses have their own harmonization, annotation and reliability outputs. They are not part of the default final 59-pathway model reproduction unless a manuscript-generating script explicitly depends on them.

## Shared pathway definitions

The same 59-pathway reference is supplied in the repository's [config/](../config/) directory. Retain the exact `pathway_gene_sets.gmt`, `pathway_metadata.csv` and relevant audit/annotation files with the release. Gene coverage and scoring procedures should be checked independently for each cohort.

## Data integrity and redistribution

- Record accession, source filename, download date, and checksum when feasible.
- Confirm the original authors' sample annotations and clinical metadata; do not infer missing dates as observed elapsed times.
- Retain the sample inclusion and longitudinal transition manifests locally.
- Do not commit raw expression matrices, individual-level restricted clinical data, credentials, or access-controlled files.
- Review any sample-level outputs before public release; retain only outputs permitted by the original data-use terms.
- The repository should distribute code, pathway definitions where permitted, and the necessary nonrestricted aggregate result tables.

See [workflow](../docs/workflow.md) and [reproducibility](../docs/reproducibility.md) for the downstream data-processing steps.
