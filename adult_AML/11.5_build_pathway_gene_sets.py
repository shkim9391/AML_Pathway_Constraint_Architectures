"""
11.5_build_pathway_gene_sets.py

Build a project-wide curated molecular pathway collection for:

- Pediatric AML
- Adult AML
- Adult solid tumors
- Spatial transcriptomics
- OU, Brownian, Lévy, and branching analyses

The script creates:

config/
├── pathway_gene_sets.gmt
├── pathway_metadata.csv
└── pathway_colors.csv

Design principles
-----------------
1. Use interpretable, compact pathway signatures.
2. Use human HGNC-style uppercase gene symbols.
3. Use the same pathway definitions across all cancer cohorts.
4. Avoid requiring licensed MSigDB downloads.
5. Preserve broad coverage of:
   - stemness and differentiation
   - proliferation and genome maintenance
   - oncogenic signaling
   - stress and survival
   - metabolism
   - immune and inflammatory signaling
   - epigenetic regulation
   - invasion and tissue remodeling
   - vascular and stromal ecology

Important
---------
These are curated analysis signatures, not claimed replacements for official
MSigDB, Reactome, KEGG, or published proprietary gene sets.

For manuscript reporting, describe them as:
"project-curated pathway signatures assembled from canonical pathway components
and widely used cancer-biology marker genes."

Run
---
/Molecular_Pathways_OU_Levy_Model/GSE116256
python 11.5_build_pathway_gene_sets.py
"""

from __future__ import annotations

from collections import OrderedDict, Counter
from pathlib import Path
import re
import sys
import pandas as pd


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(
    "Molecular_Pathways_OU_Levy_Model"
)

CONFIG_DIR = PROJECT_ROOT / "config"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

GMT_PATH = CONFIG_DIR / "pathway_gene_sets.gmt"
METADATA_PATH = CONFIG_DIR / "pathway_metadata.csv"
COLORS_PATH = CONFIG_DIR / "pathway_colors.csv"


# ---------------------------------------------------------------------
# Category colors
# ---------------------------------------------------------------------

CATEGORY_COLORS = OrderedDict(
    {
        "Stemness_Differentiation": "#4C78A8",
        "Cell_Cycle_Proliferation": "#F28E2B",
        "DNA_Damage_Repair": "#E15759",
        "Oncogenic_Signaling": "#59A14F",
        "Stress_Survival": "#B279A2",
        "Metabolism": "#EDC948",
        "Immune_Inflammatory": "#76B7B2",
        "Epigenetic_Regulation": "#9C755F",
        "Invasion_Remodeling": "#FF9DA7",
        "Vascular_Stromal_Ecology": "#BAB0AC",
    }
)


# ---------------------------------------------------------------------
# Curated pathway definitions
# ---------------------------------------------------------------------

PATHWAYS = OrderedDict(
    {
        # =============================================================
        # Stemness and differentiation
        # =============================================================
        "HSC_STEMNESS": {
            "category": "Stemness_Differentiation",
            "description": "Hematopoietic stem-cell and self-renewal program",
            "genes": [
                "CD34", "KIT", "PROM1", "GATA2", "MEIS1", "HLF", "MECOM",
                "ERG", "TAL1", "LMO2", "RUNX1", "HOXA9", "BMI1", "ANGPT1",
                "CXCR4", "THY1", "EPCR", "AVP", "MLLT3", "HOPX",
            ],
        },
        "LEUKEMIA_STEM_CELL": {
            "category": "Stemness_Differentiation",
            "description": "Leukemia stem-cell-associated survival and persistence",
            "genes": [
                "DNMT3B", "GPR56", "CD34", "SOCS2", "SPINK2", "CPXM1",
                "EMP1", "NGFRAP1", "AKR1C3", "NYNRIN", "ZBTB46", "ARHGAP22",
                "KIAA0125", "LAPTM4B", "MMRN1", "SMIM24", "BAALC",
            ],
        },
        "HOXA_MEIS1": {
            "category": "Stemness_Differentiation",
            "description": "HOXA-cluster and MEIS1 leukemic self-renewal program",
            "genes": [
                "HOXA5", "HOXA6", "HOXA7", "HOXA9", "HOXA10", "MEIS1",
                "PBX1", "PBX3", "MEF2C", "FLT3", "CDK6", "BCL2", "MYB",
                "MECOM", "ERG",
            ],
        },
        "PRIMITIVE_AML": {
            "category": "Stemness_Differentiation",
            "description": "Primitive AML blast and progenitor-like state",
            "genes": [
                "CD34", "KIT", "GATA2", "MEIS1", "ERG", "SPINK2", "FLT3",
                "PROM1", "MECOM", "HOXA9", "SOX4", "MPL", "HLF", "BAALC",
                "CLEC11A", "CD99",
            ],
        },
        "MYELOID_DIFFERENTIATION": {
            "category": "Stemness_Differentiation",
            "description": "Committed myeloid differentiation program",
            "genes": [
                "SPI1", "CEBPA", "CEBPB", "CEBPE", "CSF1R", "CSF3R",
                "MPO", "ELANE", "AZU1", "CTSG", "FCGR3A", "LYZ", "LILRB1",
                "S100A8", "S100A9", "MNDA",
            ],
        },
        "MONOCYTIC_DIFFERENTIATION": {
            "category": "Stemness_Differentiation",
            "description": "Monocytic and macrophage-like differentiation program",
            "genes": [
                "LILRB1", "LILRB2", "FCGR3A", "FCGR1A", "CSF1R", "CTSD",
                "CTSB", "TYMP", "LYZ", "S100A8", "S100A9", "CTSS",
                "LGALS3", "MS4A7", "FCER1G", "SERPINA1",
            ],
        },

        # =============================================================
        # Cell cycle and proliferation
        # =============================================================
        "E2F_TARGETS": {
            "category": "Cell_Cycle_Proliferation",
            "description": "E2F-driven cell-cycle entry and DNA synthesis",
            "genes": [
                "E2F1", "E2F2", "E2F3", "MCM2", "MCM3", "MCM4", "MCM5",
                "MCM6", "MCM7", "PCNA", "CDC6", "CDC45", "RRM1", "RRM2",
                "TYMS", "DHFR", "TK1",
            ],
        },
        "G1S_TRANSITION": {
            "category": "Cell_Cycle_Proliferation",
            "description": "G1-to-S phase transition",
            "genes": [
                "CCND1", "CCND2", "CCND3", "CDK4", "CDK6", "RB1", "E2F1",
                "CCNE1", "CCNE2", "CDK2", "CDC6", "CDC25A", "PCNA", "MCM2",
                "MCM5",
            ],
        },
        "G2M_CHECKPOINT": {
            "category": "Cell_Cycle_Proliferation",
            "description": "G2/M checkpoint and mitotic entry",
            "genes": [
                "CCNB1", "CCNB2", "CDK1", "CDC25C", "CDC20", "BUB1",
                "BUB1B", "AURKA", "AURKB", "PLK1", "CENPE", "CENPF",
                "KIF11", "KIF20A", "NUSAP1", "TOP2A",
            ],
        },
        "MITOTIC_SPINDLE": {
            "category": "Cell_Cycle_Proliferation",
            "description": "Mitotic spindle assembly and chromosome segregation",
            "genes": [
                "TUBA1B", "TUBB", "KIF2C", "KIF11", "KIF23", "CENPA",
                "CENPE", "CENPF", "NDC80", "NUF2", "SPC24", "SPC25",
                "AURKB", "TPX2", "DLGAP5",
            ],
        },
        "MYC_TARGETS": {
            "category": "Cell_Cycle_Proliferation",
            "description": "MYC-driven biosynthesis and proliferation",
            "genes": [
                "MYC", "MAX", "NCL", "NOP56", "NOP58", "EIF4E", "ODC1",
                "CAD", "LDHA", "PKM", "RPLP0", "RPS3", "RPS6", "MCM5",
                "NPM1", "HSPD1",
            ],
        },
        "QUIESCENCE": {
            "category": "Cell_Cycle_Proliferation",
            "description": "Cellular quiescence and dormancy-associated program",
            "genes": [
                "CDKN1B", "CDKN1C", "FOXO1", "FOXO3", "HES1", "KLF4",
                "KLF6", "BTG1", "BTG2", "HOPX", "TXNIP", "NR4A1",
                "NR4A2", "TOB1", "GAS1",
            ],
        },

        # =============================================================
        # DNA damage and repair
        # =============================================================
        "P53_RESPONSE": {
            "category": "DNA_Damage_Repair",
            "description": "TP53-mediated stress, arrest, and apoptosis response",
            "genes": [
                "TP53", "CDKN1A", "MDM2", "BBC3", "PMAIP1", "BAX", "GADD45A",
                "GADD45B", "SESN1", "SESN2", "DDB2", "RRM2B", "FAS", "ZMAT3",
                "BTG2",
            ],
        },
        "DNA_REPAIR": {
            "category": "DNA_Damage_Repair",
            "description": "General DNA repair and genome maintenance",
            "genes": [
                "ATM", "ATR", "CHEK1", "CHEK2", "BRCA1", "BRCA2", "RAD51",
                "MRE11", "NBN", "XRCC5", "XRCC6", "PARP1", "LIG1", "LIG3",
                "POLB", "FANCD2",
            ],
        },
        "HOMOLOGOUS_RECOMBINATION": {
            "category": "DNA_Damage_Repair",
            "description": "Homologous recombination repair",
            "genes": [
                "BRCA1", "BRCA2", "RAD51", "RAD51C", "RAD51D", "PALB2",
                "BARD1", "BRIP1", "MRE11", "NBN", "RBBP8", "EXO1", "BLM",
                "FANCD2", "FANCI",
            ],
        },
        "MISMATCH_REPAIR": {
            "category": "DNA_Damage_Repair",
            "description": "DNA mismatch recognition and repair",
            "genes": [
                "MLH1", "MSH2", "MSH3", "MSH6", "PMS1", "PMS2", "EXO1",
                "RFC1", "RFC2", "RFC3", "RFC4", "RFC5", "PCNA", "LIG1",
                "POLD1",
            ],
        },
        "REPLICATION_STRESS": {
            "category": "DNA_Damage_Repair",
            "description": "Replication stress sensing and fork protection",
            "genes": [
                "ATR", "ATRIP", "CHEK1", "CLSPN", "TIMELESS", "TIPIN",
                "RPA1", "RPA2", "RAD17", "TOPBP1", "FANCD2", "BRCA1",
                "WEE1", "CDC25A", "MCM10",
            ],
        },

        # =============================================================
        # Oncogenic signaling
        # =============================================================
        "FLT3_SIGNALING": {
            "category": "Oncogenic_Signaling",
            "description": "FLT3 receptor signaling and downstream activation",
            "genes": [
                "FLT3", "STAT5A", "STAT5B", "PIK3CA", "PIK3R1", "AKT1",
                "MAPK1", "MAPK3", "GRB2", "SOS1", "SHC1", "CBL", "PTPN11",
                "BCL2", "MYC",
            ],
        },
        "RAS_MAPK": {
            "category": "Oncogenic_Signaling",
            "description": "RAS-RAF-MEK-ERK signaling",
            "genes": [
                "KRAS", "NRAS", "HRAS", "BRAF", "RAF1", "MAP2K1", "MAP2K2",
                "MAPK1", "MAPK3", "DUSP4", "DUSP6", "SPRY2", "ETV4", "ETV5",
                "FOS", "JUN",
            ],
        },
        "PI3K_AKT_MTOR": {
            "category": "Oncogenic_Signaling",
            "description": "PI3K-AKT-mTOR growth and survival signaling",
            "genes": [
                "PIK3CA", "PIK3CB", "PIK3CD", "PIK3R1", "AKT1", "AKT2",
                "MTOR", "RPTOR", "RICTOR", "TSC1", "TSC2", "RHEB", "RPS6KB1",
                "EIF4EBP1", "PTEN", "FOXO3",
            ],
        },
        "JAK_STAT": {
            "category": "Oncogenic_Signaling",
            "description": "JAK-STAT cytokine signaling",
            "genes": [
                "JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT3", "STAT5A",
                "STAT5B", "SOCS1", "SOCS2", "SOCS3", "IL6R", "CSF2RB",
                "PIM1", "BCL2L1",
            ],
        },
        "NFKB_SIGNALING": {
            "category": "Oncogenic_Signaling",
            "description": "Canonical and noncanonical NF-kappaB signaling",
            "genes": [
                "NFKB1", "NFKB2", "RELA", "RELB", "REL", "IKBKB", "IKBKG",
                "NFKBIA", "TNFAIP3", "TRAF2", "TRAF6", "BIRC3", "MYD88",
                "IRAK1", "IRAK4",
            ],
        },
        "TGFB_SIGNALING": {
            "category": "Oncogenic_Signaling",
            "description": "TGF-beta signaling and transcriptional response",
            "genes": [
                "TGFB1", "TGFB2", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3",
                "SMAD4", "SMAD7", "SERPINE1", "CTGF", "ID1", "ID2", "SKIL",
                "JUNB", "PMEPA1",
            ],
        },
        "WNT_BETA_CATENIN": {
            "category": "Oncogenic_Signaling",
            "description": "Canonical WNT and beta-catenin signaling",
            "genes": [
                "WNT3A", "FZD1", "FZD4", "LRP5", "LRP6", "DVL1", "DVL2",
                "CTNNB1", "APC", "AXIN1", "AXIN2", "GSK3B", "TCF7", "LEF1",
                "MYC", "CCND1",
            ],
        },
        "NOTCH_SIGNALING": {
            "category": "Oncogenic_Signaling",
            "description": "NOTCH receptor signaling",
            "genes": [
                "NOTCH1", "NOTCH2", "NOTCH3", "JAG1", "JAG2", "DLL1",
                "DLL3", "DLL4", "MAML1", "RBPJ", "HES1", "HES4", "HEY1",
                "DTX1", "FBXW7",
            ],
        },
        "AP1_SIGNALING": {
            "category": "Oncogenic_Signaling",
            "description": "AP-1 immediate-early transcriptional response",
            "genes": [
                "FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND",
                "ATF3", "ATF4", "EGR1", "EGR2", "DUSP1", "IER2", "IER3",
                "NR4A1",
            ],
        },

        # =============================================================
        # Stress and survival
        # =============================================================
        "APOPTOSIS": {
            "category": "Stress_Survival",
            "description": "Intrinsic and extrinsic apoptosis machinery",
            "genes": [
                "BAX", "BAK1", "BCL2", "BCL2L1", "MCL1", "BBC3", "PMAIP1",
                "BID", "CASP3", "CASP7", "CASP8", "CASP9", "FAS", "FASLG",
                "APAF1", "XIAP",
            ],
        },
        "BCL2_SURVIVAL": {
            "category": "Stress_Survival",
            "description": "Anti-apoptotic BCL2-family survival program",
            "genes": [
                "BCL2", "BCL2L1", "MCL1", "BCL2A1", "BCL2L2", "BCL2L10",
                "BAG1", "BAG3", "BAG4", "XIAP", "BIRC2", "BIRC3", "BIRC5",
                "PIM1", "PIM2",
            ],
        },
        "HYPOXIA": {
            "category": "Stress_Survival",
            "description": "Hypoxia-inducible stress adaptation",
            "genes": [
                "HIF1A", "EPAS1", "VEGFA", "SLC2A1", "LDHA", "CA9", "BNIP3",
                "BNIP3L", "PDK1", "PGK1", "ENO1", "ALDOA", "ADM", "NDRG1",
                "EGLN1",
            ],
        },
        "UNFOLDED_PROTEIN_RESPONSE": {
            "category": "Stress_Survival",
            "description": "Endoplasmic-reticulum stress and unfolded protein response",
            "genes": [
                "HSPA5", "HSP90B1", "ATF4", "ATF6", "XBP1", "ERN1", "EIF2AK3",
                "DDIT3", "DNAJB9", "HERPUD1", "CALR", "CANX", "PDIA3",
                "PDIA4", "SEC61A1",
            ],
        },
        "OXIDATIVE_STRESS": {
            "category": "Stress_Survival",
            "description": "Oxidative stress detoxification and NRF2 response",
            "genes": [
                "NFE2L2", "KEAP1", "HMOX1", "NQO1", "GCLC", "GCLM", "SOD1",
                "SOD2", "CAT", "GPX1", "GPX4", "TXN", "TXNRD1", "PRDX1",
                "SRXN1",
            ],
        },
        "AUTOPHAGY": {
            "category": "Stress_Survival",
            "description": "Macroautophagy and lysosomal recycling",
            "genes": [
                "ATG3", "ATG5", "ATG7", "ATG12", "ATG16L1", "BECN1",
                "MAP1LC3A", "MAP1LC3B", "SQSTM1", "ULK1", "ULK2", "LAMP1",
                "LAMP2", "TFEB", "VPS34",
            ],
        },
        "HEAT_SHOCK_RESPONSE": {
            "category": "Stress_Survival",
            "description": "Heat-shock and proteotoxic stress response",
            "genes": [
                "HSF1", "HSPA1A", "HSPA1B", "HSPA5", "HSPA8", "HSP90AA1",
                "HSP90AB1", "HSPB1", "DNAJB1", "DNAJA1", "BAG3", "HSPH1",
                "HSPD1", "HSPE1",
            ],
        },

        # =============================================================
        # Metabolism
        # =============================================================
        "OXIDATIVE_PHOSPHORYLATION": {
            "category": "Metabolism",
            "description": "Mitochondrial electron transport and ATP production",
            "genes": [
                "NDUFA1", "NDUFA2", "NDUFA9", "NDUFB8", "NDUFS1", "NDUFS2",
                "SDHA", "SDHB", "UQCRC1", "UQCRC2", "CYC1", "COX4I1",
                "COX5A", "ATP5F1A", "ATP5F1B", "ATP5MC1",
            ],
        },
        "GLYCOLYSIS": {
            "category": "Metabolism",
            "description": "Glucose uptake and glycolytic metabolism",
            "genes": [
                "SLC2A1", "HK1", "HK2", "GPI", "PFKM", "PFKP", "ALDOA",
                "GAPDH", "PGK1", "PGAM1", "ENO1", "PKM", "LDHA", "PDK1",
                "SLC16A3",
            ],
        },
        "FATTY_ACID_OXIDATION": {
            "category": "Metabolism",
            "description": "Fatty-acid transport and mitochondrial beta-oxidation",
            "genes": [
                "CPT1A", "CPT1B", "CPT2", "ACADM", "ACADL", "ACADVL",
                "HADHA", "HADHB", "ECHS1", "ETFA", "ETFB", "SLC25A20",
                "PPARA", "PPARGC1A", "FABP5",
            ],
        },
        "FATTY_ACID_SYNTHESIS": {
            "category": "Metabolism",
            "description": "De novo lipid and fatty-acid synthesis",
            "genes": [
                "ACLY", "ACACA", "FASN", "SCD", "ELOVL6", "HMGCR", "HMGCS1",
                "SREBF1", "SREBF2", "INSIG1", "MVK", "MVD", "FDPS", "SQLE",
                "LSS",
            ],
        },
        "GLUTAMINE_METABOLISM": {
            "category": "Metabolism",
            "description": "Glutamine uptake and glutaminolysis",
            "genes": [
                "SLC1A5", "SLC38A1", "SLC38A2", "GLS", "GLS2", "GLUD1",
                "GOT1", "GOT2", "GPT2", "ASNS", "CAD", "PPAT", "GFPT1",
                "SLC7A5", "SLC3A2",
            ],
        },
        "ONE_CARBON_METABOLISM": {
            "category": "Metabolism",
            "description": "Serine-glycine and one-carbon metabolism",
            "genes": [
                "PHGDH", "PSAT1", "PSPH", "SHMT1", "SHMT2", "MTHFD1",
                "MTHFD2", "MTHFD1L", "MTHFR", "TYMS", "DHFR", "MAT2A",
                "AHCY", "GLDC", "SLC19A1",
            ],
        },
        "HEME_METABOLISM": {
            "category": "Metabolism",
            "description": "Heme synthesis, transport, and utilization",
            "genes": [
                "ALAS1", "ALAS2", "ALAD", "HMBS", "UROS", "UROD", "CPOX",
                "PPOX", "FECH", "SLC25A37", "ABCB6", "HMOX1", "HMOX2",
                "BLVRB", "TFRC",
            ],
        },

        # =============================================================
        # Immune and inflammatory
        # =============================================================
        "INTERFERON_ALPHA": {
            "category": "Immune_Inflammatory",
            "description": "Type I interferon response",
            "genes": [
                "IFIT1", "IFIT2", "IFIT3", "IFI6", "IFI27", "IFI44",
                "IFI44L", "ISG15", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
                "STAT1", "IRF7",
            ],
        },
        "INTERFERON_GAMMA": {
            "category": "Immune_Inflammatory",
            "description": "Type II interferon response and antigen presentation",
            "genes": [
                "STAT1", "IRF1", "GBP1", "GBP2", "CXCL9", "CXCL10", "CXCL11",
                "HLA-DRA", "HLA-DRB1", "B2M", "TAP1", "TAP2", "PSMB8",
                "PSMB9", "IDO1",
            ],
        },
        "TNFA_NFKB": {
            "category": "Immune_Inflammatory",
            "description": "TNF-alpha-induced NF-kappaB inflammatory response",
            "genes": [
                "TNF", "TNFRSF1A", "NFKB1", "RELA", "NFKBIA", "TNFAIP3",
                "ICAM1", "VCAM1", "CXCL2", "CCL2", "IL6", "BIRC3",
                "TRAF1", "JUNB", "IER3",
            ],
        },
        "INFLAMMATORY_RESPONSE": {
            "category": "Immune_Inflammatory",
            "description": "Broad inflammatory and innate-immune activation",
            "genes": [
                "IL1B", "IL6", "TNF", "NLRP3", "TLR2", "TLR4", "MYD88",
                "IRAK3", "S100A8", "S100A9", "CXCL8", "CCL2", "PTGS2",
                "NAMPT", "FCER1G",
            ],
        },
        "ANTIGEN_PRESENTATION": {
            "category": "Immune_Inflammatory",
            "description": "MHC class I and II antigen processing and presentation",
            "genes": [
                "B2M", "HLA-A", "HLA-B", "HLA-C", "HLA-DRA", "HLA-DRB1",
                "HLA-DPA1", "HLA-DPB1", "TAP1", "TAP2", "TAPBP", "PSMB8",
                "PSMB9", "CIITA", "CD74",
            ],
        },
        "IMMUNE_CHECKPOINT": {
            "category": "Immune_Inflammatory",
            "description": "Immune-checkpoint and suppressive signaling",
            "genes": [
                "CD274", "PDCD1LG2", "PDCD1", "CTLA4", "LAG3", "TIGIT",
                "HAVCR2", "VSIR", "IDO1", "LGALS9", "CD80", "CD86",
                "TNFRSF14", "CD200", "CD276",
            ],
        },

        # =============================================================
        # Epigenetic regulation
        # =============================================================
        "PRC2_EZH2": {
            "category": "Epigenetic_Regulation",
            "description": "Polycomb repressive complex 2 and H3K27 methylation",
            "genes": [
                "EZH2", "EED", "SUZ12", "RBBP4", "RBBP7", "JARID2",
                "MTF2", "PHF19", "AEBP2", "KDM6A", "KDM6B", "CBX2",
                "CBX4", "BMI1", "RING1",
            ],
        },
        "DNA_METHYLATION": {
            "category": "Epigenetic_Regulation",
            "description": "DNA methylation and demethylation machinery",
            "genes": [
                "DNMT1", "DNMT3A", "DNMT3B", "TET1", "TET2", "TET3",
                "UHRF1", "MBD1", "MBD2", "MBD3", "MECP2", "TDG", "IDH1",
                "IDH2", "WT1",
            ],
        },
        "HISTONE_ACETYLATION": {
            "category": "Epigenetic_Regulation",
            "description": "Histone acetylation and deacetylation",
            "genes": [
                "EP300", "CREBBP", "KAT2A", "KAT2B", "KAT6A", "KAT6B",
                "HDAC1", "HDAC2", "HDAC3", "HDAC6", "SIRT1", "BRD2",
                "BRD3", "BRD4", "NCOA1",
            ],
        },
        "CHROMATIN_REMODELING": {
            "category": "Epigenetic_Regulation",
            "description": "ATP-dependent chromatin remodeling",
            "genes": [
                "SMARCA4", "SMARCA2", "SMARCB1", "SMARCC1", "SMARCC2",
                "ARID1A", "ARID1B", "ARID2", "PBRM1", "CHD1", "CHD4",
                "CHD7", "INO80", "SRCAP", "ACTL6A",
            ],
        },
        "TRANSCRIPTIONAL_ELONGATION": {
            "category": "Epigenetic_Regulation",
            "description": "RNA polymerase II elongation and pause release",
            "genes": [
                "CDK9", "CCNT1", "AFF1", "AFF4", "ELL", "ELL2", "ENL",
                "AF9", "BRD4", "SUPT5H", "SUPT4H1", "SPT6", "PAF1",
                "CTR9", "LEO1",
            ],
        },

        # =============================================================
        # Invasion and remodeling
        # =============================================================
        "EMT": {
            "category": "Invasion_Remodeling",
            "description": "Epithelial-to-mesenchymal transition",
            "genes": [
                "VIM", "CDH2", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2",
                "FN1", "COL1A1", "COL1A2", "MMP2", "MMP9", "ITGA5",
                "SERPINE1", "TGFBI",
            ],
        },
        "ECM_REMODELING": {
            "category": "Invasion_Remodeling",
            "description": "Extracellular matrix production and remodeling",
            "genes": [
                "COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL4A2", "FN1",
                "LAMA4", "LAMB1", "MMP2", "MMP9", "MMP14", "TIMP1",
                "TIMP2", "LOX", "SPARC",
            ],
        },
        "CELL_ADHESION": {
            "category": "Invasion_Remodeling",
            "description": "Cell adhesion and integrin signaling",
            "genes": [
                "ITGA4", "ITGA5", "ITGA6", "ITGB1", "ITGB2", "ICAM1",
                "VCAM1", "SELL", "SELPLG", "CD44", "PXN", "TLN1", "VCL",
                "FAK", "FERMT3",
            ],
        },
        "MIGRATION_CHEMOTAXIS": {
            "category": "Invasion_Remodeling",
            "description": "Cell migration and chemotactic signaling",
            "genes": [
                "CXCR4", "CXCR2", "CCR1", "CCR2", "CCR5", "CCL2", "CCL3",
                "CXCL8", "RAC1", "CDC42", "RHOA", "ROCK1", "WAS", "WASF2",
                "CORO1A",
            ],
        },

        # =============================================================
        # Vascular and stromal ecology
        # =============================================================
        "ANGIOGENESIS": {
            "category": "Vascular_Stromal_Ecology",
            "description": "Angiogenic growth and vascular remodeling",
            "genes": [
                "VEGFA", "VEGFB", "KDR", "FLT1", "ANGPT1", "ANGPT2", "TEK",
                "PECAM1", "VWF", "ENG", "ESM1", "PLVAP", "RAMP2", "EPAS1",
                "KLF2",
            ],
        },
        "ENDOTHELIAL_PROGRAM": {
            "category": "Vascular_Stromal_Ecology",
            "description": "Endothelial identity and vascular function",
            "genes": [
                "PECAM1", "VWF", "KDR", "FLT1", "EMCN", "ENG", "ESAM",
                "RAMP2", "CA4", "PLVAP", "EPAS1", "KLF2", "KLF4",
                "CDH5", "ROBO4",
            ],
        },
        "STROMAL_MSC": {
            "category": "Vascular_Stromal_Ecology",
            "description": "Mesenchymal stromal-cell program",
            "genes": [
                "LEPR", "CXCL12", "PDGFRA", "PDGFRB", "COL1A1", "COL1A2",
                "COL3A1", "DCN", "LUM", "VCAM1", "NT5E", "ENG", "THY1",
                "SPARC", "VIM",
            ],
        },
        "CXCL12_NICHE": {
            "category": "Vascular_Stromal_Ecology",
            "description": "CXCL12-CXCR4 marrow niche interaction",
            "genes": [
                "CXCL12", "CXCR4", "ACKR3", "VCAM1", "VLA4", "ITGA4",
                "ITGB1", "KITLG", "ANGPT1", "TEK", "LEPR", "PDGFRB",
                "SPP1", "THBS1", "CD44",
            ],
        },
    }
)


# ---------------------------------------------------------------------
# Symbol aliases and corrections
# ---------------------------------------------------------------------

# Replace non-HGNC shorthand used in conceptual lists.
GENE_ALIASES = {
    "EPCR": "PROCR",
    "VLA4": "ITGA4",
    "FAK": "PTK2",
    "VPS34": "PIK3C3",
    "AF9": "MLLT3",
    "ENL": "MLLT1",
    "NGFRAP1": "BEX3",
}


# ---------------------------------------------------------------------
# Validation and normalization
# ---------------------------------------------------------------------

GENE_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.-]*$")


def normalize_gene(gene: str) -> str:
    gene = str(gene).strip().upper()
    gene = GENE_ALIASES.get(gene, gene)
    return gene


def validate_pathway_name(name: str) -> None:
    if not re.fullmatch(r"[A-Z0-9_]+", name):
        raise ValueError(
            f"Invalid pathway name '{name}'. "
            "Use uppercase letters, numbers, and underscores only."
        )


metadata_rows = []
gmt_lines = []
all_gene_counts = Counter()

for order, (pathway, info) in enumerate(PATHWAYS.items(), start=1):
    validate_pathway_name(pathway)

    category = info["category"]
    description = info["description"]

    if category not in CATEGORY_COLORS:
        raise ValueError(
            f"Pathway {pathway} uses unknown category: {category}"
        )

    raw_genes = info["genes"]
    normalized_genes = []

    for gene in raw_genes:
        gene = normalize_gene(gene)

        if not gene:
            continue

        if not GENE_PATTERN.fullmatch(gene):
            raise ValueError(
                f"Invalid gene symbol '{gene}' in pathway {pathway}"
            )

        normalized_genes.append(gene)

    genes = list(dict.fromkeys(normalized_genes))

    if len(genes) < 5:
        raise ValueError(
            f"Pathway {pathway} has fewer than 5 unique genes."
        )

    all_gene_counts.update(genes)

    gmt_lines.append(
        "\t".join(
            [
                pathway,
                description,
                *genes,
            ]
        )
    )

    metadata_rows.append(
        {
            "pathway_order": order,
            "pathway": pathway,
            "category": category,
            "description": description,
            "n_genes": len(genes),
            "color": CATEGORY_COLORS[category],
            "analysis_role": (
                "core"
                if category in {
                    "Stemness_Differentiation",
                    "Cell_Cycle_Proliferation",
                    "DNA_Damage_Repair",
                    "Oncogenic_Signaling",
                    "Stress_Survival",
                    "Metabolism",
                    "Immune_Inflammatory",
                    "Epigenetic_Regulation",
                }
                else "cross_cancer_extension"
            ),
            "recommended_for_aml": category not in {
                "Invasion_Remodeling",
            },
            "recommended_for_solid_tumor": True,
            "recommended_for_spatial": category in {
                "Immune_Inflammatory",
                "Stress_Survival",
                "Metabolism",
                "Invasion_Remodeling",
                "Vascular_Stromal_Ecology",
                "Oncogenic_Signaling",
            },
            "gene_symbols": ";".join(genes),
        }
    )


# ---------------------------------------------------------------------
# Write GMT
# ---------------------------------------------------------------------

GMT_PATH.write_text(
    "\n".join(gmt_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Write metadata
# ---------------------------------------------------------------------

metadata = pd.DataFrame(metadata_rows)

metadata.to_csv(
    METADATA_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# Write colors
# ---------------------------------------------------------------------

color_rows = []

for category_order, (category, color) in enumerate(
    CATEGORY_COLORS.items(),
    start=1,
):
    pathways_in_category = metadata.loc[
        metadata["category"].eq(category),
        "pathway",
    ].tolist()

    color_rows.append(
        {
            "category_order": category_order,
            "category": category,
            "color": color,
            "n_pathways": len(pathways_in_category),
            "pathways": ";".join(pathways_in_category),
        }
    )

colors = pd.DataFrame(color_rows)

colors.to_csv(
    COLORS_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# Validation summaries
# ---------------------------------------------------------------------

duplicate_pathway_names = (
    metadata["pathway"]
    .duplicated()
    .sum()
)

if duplicate_pathway_names:
    sys.exit(
        f"ERROR: {duplicate_pathway_names} duplicate pathway names detected."
    )

n_pathways = len(metadata)
n_categories = metadata["category"].nunique()
n_unique_genes = len(all_gene_counts)
n_pathway_gene_links = int(metadata["n_genes"].sum())

most_reused = pd.DataFrame(
    all_gene_counts.most_common(20),
    columns=[
        "gene",
        "n_pathways",
    ],
)

reuse_path = (
    CONFIG_DIR
    / "pathway_gene_reuse_audit.csv"
)

most_reused.to_csv(
    reuse_path,
    index=False,
)


# ---------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------

print("=" * 76)
print("PROJECT-WIDE PATHWAY GENE SETS CREATED")
print("=" * 76)
print(f"Project root:                 {PROJECT_ROOT}")
print(f"Pathways:                     {n_pathways}")
print(f"Categories:                   {n_categories}")
print(f"Unique genes:                 {n_unique_genes}")
print(f"Pathway-gene associations:    {n_pathway_gene_links}")
print()
print("Pathways by category:")
print(
    metadata.groupby(
        "category",
        sort=False,
    )
    .agg(
        n_pathways=("pathway", "size"),
        median_genes=("n_genes", "median"),
        min_genes=("n_genes", "min"),
        max_genes=("n_genes", "max"),
    )
    .reset_index()
    .to_string(index=False)
)
print()
print("Most frequently reused genes:")
print(
    most_reused.head(15).to_string(
        index=False
    )
)
print()
print("Created files:")
print(f"  {GMT_PATH}")
print(f"  {METADATA_PATH}")
print(f"  {COLORS_PATH}")
print(f"  {reuse_path}")
print()
print("Next command:")
print(
    "python 12_score_GSE116256_pathway_activities.py \\\n"
    f"  --gmt {GMT_PATH}"
)
print("=" * 76)
