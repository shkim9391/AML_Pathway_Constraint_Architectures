"""Step 34: patient-normalized sensitivity ranking of the 12 nominal shared
OU candidates, using completed Step 27b (pediatric PSIS-LOO / adult exact LOPO-CV).

No model refitting. Never modifies Step 27b or Figures 5-6.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

COMPARISON_DIR = "27b_pediatric_PSIS_adult_exact_LOO_comparison"
COMPARISON_FILE = "pediatric_adult_exact_LOO_pathway_comparison.csv"
CANDIDATE_FILE = "pediatric_adult_exact_LOO_shared_candidates.csv"
MANIFEST_FILE = "exact_LOO_comparison_config.json"
OUTPUT_DIR = "34_patient_normalized_rankings"
STEM = "shared_candidates_patient_normalized_rankings"
N_PEDIATRIC = 22
N_ADULT = 5

PATHWAY_LABELS = {
    "NFKB_SIGNALING": "NF-κB Signaling",
    "ENDOTHELIAL_PROGRAM": "Endothelial Program",
    "IMMUNE_CHECKPOINT": "Immune Checkpoint",
    "PRC2_EZH2": "PRC2–EZH2",
    "ONE_CARBON_METABOLISM": "One-Carbon Metabolism",
    "FATTY_ACID_OXIDATION": "Fatty Acid Oxidation",
    "MYELOID_DIFFERENTIATION": "Myeloid Differentiation",
    "HOMOLOGOUS_RECOMBINATION": "Homologous Recombination",
    "HISTONE_ACETYLATION": "Histone Acetylation",
    "CELL_ADHESION": "Cell Adhesion",
    "GLYCOLYSIS": "Glycolysis",
    "CXCL12_NICHE": "CXCL12 Niche",
}
NUMERIC = [
    "pediatric_n_patients", "adult_n_patients",
    "pediatric_delta_elpd", "adult_delta_elpd",
    "pediatric_delta_elpd_se", "adult_delta_elpd_se",
    "pediatric_delta_elpd_per_patient", "adult_delta_elpd_per_patient",
    "mean_shared_delta_elpd", "minimum_shared_delta_elpd",
    "mean_delta_elpd_per_patient", "adult_n_fits_sampling_pass",
    "adult_n_model_fits",
]
FLAGS = [
    "positive_both", "shared_ou_supported",
    "pediatric_psis_strict_pass", "adult_exact_all_folds_sampling_pass",
    "both_method_diagnostic_pass", "shared_ou_diagnostic_pass",
]
TEXT = ["pathway", "pediatric_loo_method", "adult_loo_method",
        "pediatric_diagnostic_status", "adult_diagnostic_status"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boolean(series: pd.Series) -> pd.Series:
    """Parse stored booleans explicitly; bool('False') would be True."""
    vals = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if vals.isna().any():
        raise ValueError(f"Invalid or missing boolean in {series.name}.")
    return vals.astype(bool)


def validate_columns(df: pd.DataFrame, name: str) -> pd.DataFrame:
    required = set(NUMERIC + FLAGS + TEXT)
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{name}: missing fields {sorted(missing)}")
    df = df.copy()
    if df.pathway.isna().any() or df.pathway.duplicated().any():
        raise ValueError(f"{name}: missing or duplicate pathway identifiers.")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: non-finite {col}.")
    for col in FLAGS:
        df[col] = boolean(df[col])
    if not df.pediatric_n_patients.eq(N_PEDIATRIC).all() or not df.adult_n_patients.eq(N_ADULT).all():
        raise ValueError("Version-4 analysis requires 22 pediatric and 5 adult patients per pathway.")
    if not df.pediatric_loo_method.eq("PSIS_LOO").all() or not df.adult_loo_method.eq("exact_patient_refit").all():
        raise ValueError("Input must be the final mixed-method Step 27b comparison, not the original PSIS comparison.")
    if (df[["pediatric_delta_elpd_se", "adult_delta_elpd_se"]] < 0).any().any():
        raise ValueError("Negative standard errors.")
    if not df.adult_n_model_fits.eq(10).all():
        raise ValueError("Adult pathway must have 10 completed refits.")
    if (df.adult_n_fits_sampling_pass < 0).any() or (df.adult_n_fits_sampling_pass > 10).any() or not df.adult_n_fits_sampling_pass.mod(1).eq(0).all():
        raise ValueError("Invalid adult refit pass count.")

    expected = {
        "positive_both": df.pediatric_delta_elpd.gt(0) & df.adult_delta_elpd.gt(0),
        "shared_ou_supported": (
            df.pediatric_delta_elpd.gt(df.pediatric_delta_elpd_se)
            & df.adult_delta_elpd.gt(df.adult_delta_elpd_se)
        ),
        "adult_exact_all_folds_sampling_pass": df.adult_n_fits_sampling_pass.eq(10),
        "pediatric_psis_strict_pass": df.pediatric_diagnostic_status.eq("strict_pass"),
        "both_method_diagnostic_pass": (
            df.pediatric_psis_strict_pass & df.adult_exact_all_folds_sampling_pass
        ),
        "shared_ou_diagnostic_pass": (
            df.shared_ou_supported & df.both_method_diagnostic_pass
        ),
    }
    for col, wanted in expected.items():
        if not df[col].eq(wanted).all():
            raise ValueError(f"{name}: stored {col} disagrees with the screening criteria.")

    scores = {
        "pediatric_delta_elpd_per_patient": df.pediatric_delta_elpd / df.pediatric_n_patients,
        "adult_delta_elpd_per_patient": df.adult_delta_elpd / df.adult_n_patients,
        "mean_shared_delta_elpd": (df.pediatric_delta_elpd + df.adult_delta_elpd) / 2,
        "minimum_shared_delta_elpd": df[["pediatric_delta_elpd", "adult_delta_elpd"]].min(axis=1),
    }
    scores["mean_delta_elpd_per_patient"] = (
        scores["pediatric_delta_elpd_per_patient"] + scores["adult_delta_elpd_per_patient"]
    ) / 2
    for col, wanted in scores.items():
        if not np.allclose(df[col], wanted, atol=1e-10, rtol=1e-10):
            raise ValueError(f"{name}: stored {col} does not reproduce from unrounded inputs.")
        df[col] = wanted
    return df


def load_step27b(folder: Path):
    paths = {COMPARISON_FILE: folder / COMPARISON_FILE,
             CANDIDATE_FILE: folder / CANDIDATE_FILE,
             MANIFEST_FILE: folder / MANIFEST_FILE}
    manifest = json.loads(paths[MANIFEST_FILE].read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("Step 27b comparison is incomplete.")
    if manifest.get("analysis") != "pediatric_PSIS_adult_exact_LOO_sensitivity":
        raise ValueError("Input is not the mixed-method exact-LOPO Step 27b comparison.")
    for name, key in [(COMPARISON_FILE, "comparison_sha256"),
                      (CANDIDATE_FILE, "candidate_sha256")]:
        if sha256(paths[name]) != manifest.get(key):
            raise ValueError(f"Step 27b fingerprint mismatch: {name}.")
    return (pd.read_csv(paths[COMPARISON_FILE]),
            pd.read_csv(paths[CANDIDATE_FILE]),
            {"source": "Completed hash-verified Step 27b comparison",
             "input_sha256": {name: sha256(path) for name, path in paths.items()}})


def make_table(comparison: pd.DataFrame, candidates: pd.DataFrame):
    t = validate_columns(comparison, "59-pathway comparison")
    s = validate_columns(candidates, "candidate file")
    counts = (len(t), int(t.positive_both.sum()), int(t.shared_ou_supported.sum()),
              int(t.shared_ou_diagnostic_pass.sum()))
    if counts != (59, 42, 12, 10):
        raise ValueError(f"Expected manuscript v4 counts (59, 42, 12, 10), got {counts}. "
                         "Investigate before replacing any manuscript table.")

    expected = t.loc[t.shared_ou_supported].copy()
    if len(s) != 12 or set(s.pathway) != set(expected.pathway):
        raise ValueError("Candidate file differs from the 12 nominal shared pathways.")
    if set(s.pathway) != set(PATHWAY_LABELS):
        raise ValueError("Candidate identities differ from Figure 6B.")

    # Validate BOTH 27b source tables; the candidate table is not edited.
    check = expected.set_index("pathway").sort_index()
    indexed = s.set_index("pathway").sort_index()
    for col in NUMERIC:
        if not np.allclose(check[col], indexed[col], atol=1e-10, rtol=1e-10):
            raise ValueError(f"Candidate and comparison values differ for {col}.")
    for col in FLAGS + [c for c in TEXT if c != "pathway"]:
        if not check[col].eq(indexed[col]).all():
            raise ValueError(f"Candidate and comparison values differ for {col}.")

    # Preserve and verify the original Figure 6B ranking.
    original = expected.sort_values(
        ["mean_shared_delta_elpd", "minimum_shared_delta_elpd", "pathway"],
        ascending=[False, False, True]
    ).copy()
    original["original_shared_candidate_rank"] = range(1, len(original) + 1)
    if "shared_candidate_rank" not in s:
        raise ValueError("Step 27b candidate rank missing.")
    supplied = pd.to_numeric(s.set_index("pathway").shared_candidate_rank, errors="raise")
    if not original.set_index("pathway").original_shared_candidate_rank.eq(
        supplied.reindex(original.pathway)
    ).all():
        raise ValueError("Original shared candidate ranks do not reproduce.")

    # New ranking: equal cohort weight AFTER dividing each cohort's summed
    # predictive difference by its own number of patients. Never divide by 27.
    original["minimum_delta_elpd_per_patient"] = original[
        ["pediatric_delta_elpd_per_patient", "adult_delta_elpd_per_patient"]
    ].min(axis=1)
    out = original.sort_values(
        ["mean_delta_elpd_per_patient", "minimum_delta_elpd_per_patient", "pathway"],
        ascending=[False, False, True]
    ).reset_index(drop=True)
    out["patient_normalized_rank"] = np.arange(1, len(out) + 1)
    out["normalized_minus_original_rank"] = (
        out.patient_normalized_rank - out.original_shared_candidate_rank
    )
    out["pathway_label"] = out.pathway.map(PATHWAY_LABELS)
    out["method_diagnostic_status"] = np.where(
        out.shared_ou_diagnostic_pass, "Pass", "Caution/failure"
    )
    # An auxiliary descriptive rank among the 10 qualified candidates only.
    out["normalized_rank_among_diagnostic_qualified"] = pd.array(
        [pd.NA] * len(out), dtype="Int64"
    )
    good = out.shared_ou_diagnostic_pass
    out.loc[good, "normalized_rank_among_diagnostic_qualified"] = np.arange(1, good.sum()+1)

    columns = [
        "patient_normalized_rank", "pathway", "pathway_label",
        "original_shared_candidate_rank", "normalized_minus_original_rank",
        "pediatric_n_patients", "adult_n_patients",
        "pediatric_delta_elpd", "pediatric_delta_elpd_se",
        "adult_delta_elpd", "adult_delta_elpd_se",
        "mean_shared_delta_elpd", "pediatric_delta_elpd_per_patient",
        "adult_delta_elpd_per_patient", "mean_delta_elpd_per_patient",
        "minimum_delta_elpd_per_patient", "method_diagnostic_status",
        "pediatric_diagnostic_status", "adult_n_fits_sampling_pass",
        "adult_n_model_fits", "adult_diagnostic_status",
        "normalized_rank_among_diagnostic_qualified",
    ]
    return out[columns], counts


def write_outputs(table: pd.DataFrame, counts, out_dir: Path, provenance):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / (STEM + ".csv")
    md_path = out_dir / (STEM + ".md")
    json_path = out_dir / (STEM + "_audit.json")
    table.to_csv(csv_path, index=False)

    lines = [
        "# Supplementary Table. Sensitivity of shared-candidate prioritization to patient-number normalization",
        "",
        "All 12 nominal shared OU-supported pathways are retained; the original method-specific diagnostic flags are unchanged.",
        "",
        "| Normalized rank | Pathway | Original rank | Rank shift | Pediatric ΔELPD | Adult exact ΔELPD | Pediatric ΔELPD/patient | Adult ΔELPD/patient | Mean ΔELPD/patient | Diagnostics | Qualified-only rank |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in table.itertuples(index=False):
        qualified_rank = "—" if pd.isna(r.normalized_rank_among_diagnostic_qualified) else str(r.normalized_rank_among_diagnostic_qualified)
        lines.append(
            f"| {r.patient_normalized_rank} | {r.pathway_label} | {r.original_shared_candidate_rank} | "
            f"{r.normalized_minus_original_rank:+d} | {r.pediatric_delta_elpd:.2f} | "
            f"{r.adult_delta_elpd:.2f} | {r.pediatric_delta_elpd_per_patient:.3f} | "
            f"{r.adult_delta_elpd_per_patient:.3f} | {r.mean_delta_elpd_per_patient:.3f} | "
            f"{r.method_diagnostic_status} | {qualified_rank} |"
        )
    lines.extend([
        "",
        "**Note.** ΔELPD = ELPD(OU) − ELPD(Brownian). The original ranking (Figure 6B) uses the arithmetic mean of the two summed cohort-level predictive differences. The normalized ranking uses [(pediatric ΔELPD/22) + (adult exact ΔELPD/5)]/2. Both rankings are descending; ties in the normalized score are broken by decreasing minimum cohort-specific per-patient ΔELPD, then increasing pathway identifier. Ranks are calculated from unrounded estimates. Negative rank shifts indicate improved ranking after normalization. The qualified-only rank is an auxiliary ranking among the ten candidates satisfying both methods' diagnostic requirements. Shared support was defined by ΔELPD > paired SE independently in both cohorts. Diagnostic flags require strict pediatric PSIS-LOO and sampling passage of all ten adult exact-refit model fits. Normalization changes only descriptive ordering, not candidate membership or diagnostic qualification. Neither ranking is a formal test or comparative biological effect size.",
        "",
        "Data provenance: " + provenance["source"],
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    qualified = table.loc[table.method_diagnostic_status.eq("Pass")]
    audit = {
        **provenance,
        "n_pathways": counts[0], "n_positive_both": counts[1],
        "n_nominal_shared": counts[2], "n_diagnostic_qualified": counts[3],
        "n_pediatric": N_PEDIATRIC, "n_adult": N_ADULT,
        "normalization": "0.5 * (pediatric_delta_elpd/22 + adult_delta_elpd/5)",
        "normalized_tie_break": "minimum per-patient ELPD descending, then pathway identifier ascending",
        "descriptive_rank_spearman_rho": float(table.original_shared_candidate_rank.corr(table.patient_normalized_rank)),
        "top_normalized_candidate": table.iloc[0].pathway,
        "top_normalized_diagnostic_qualified_candidate": qualified.iloc[0].pathway,
        "csv_sha256": sha256(csv_path),
        "markdown_sha256": sha256(md_path),
    }
    json_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in {"input_sha256", "csv_sha256", "markdown_sha256"}}, indent=2))
    print("\n" + table[["patient_normalized_rank", "pathway_label",
          "original_shared_candidate_rank", "mean_delta_elpd_per_patient",
          "method_diagnostic_status"]].to_string(index=False))
    print(f"\nSaved CSV, formatted Markdown and audit JSON to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path,
        default=Path(os.environ.get("AML_PROJECT_ROOT",
                Path.home() / "Desktop/Molecular_Pathways_OU_Levy_Model")))
    parser.add_argument("--comparison-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    folder = args.comparison_dir or args.project_root / "cross_cohort" / COMPARISON_DIR
    out_dir = args.output_dir or args.project_root / "cross_cohort" / OUTPUT_DIR
    if out_dir.resolve() == folder.resolve():
        raise ValueError("Output should be a separate directory; preserve Step 27b.")
    comparison, candidates, provenance = load_step27b(folder)
    table, counts = make_table(comparison, candidates)
    write_outputs(table, counts, out_dir, provenance)


if __name__ == "__main__":
    main()
