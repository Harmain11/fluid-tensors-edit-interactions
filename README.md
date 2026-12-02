# Fluid Tensors · Paper 2

## Predicting Interactions Between Transformer Weight Edits

**Harmain Dastgir** · Independent researcher · [ORCID](https://orcid.org/0009-0004-1090-545X)

[Read the research page](https://harmain11.github.io/fluid-tensors-edit-interactions/) · [Manuscript PDF](manuscript/Paper_2_Preprint.pdf) · [Public supplement](downloads/Paper_2_Public_Supplement.zip) · [Release history](../../releases)

> When two edits are applied together, their effects need not simply add up. This exploratory study asks whether a small local measurement near the original model predicts that interaction at larger edit strengths.

### Main result

| Model | Mean NLL R² | Mean sign agreement | Notebook gate |
|---|---:|---:|---|
| Qwen2.5-0.5B | 0.907791 | 0.957522 | Pass |
| SmolLM2-360M | 0.937893 | 0.840341 | Fail |

The overall two-model gate **failed**. Thresholds were R² ≥ 0.8 and sign agreement ≥ 0.85 at edit scale 0.5. Each result averages two diagnostic tasks equally within each seed, then three seeds equally. This is not a pooled R². Small interactions, step size and numerical precision matter.

### Study design

Two small pretrained language models; three seeds per model; eight rank-four edits per seed; 28 pairs; five scales; ARC-Easy and BoolQ diagnostic tasks. Edits use 24 short AdamW training steps. Multiple-edit comparisons include sets of 3, 4, 6 and 8 edits. Measured-pair sums use additional measured information and are not a zero-query baseline.

### Start here

1. Read the [manuscript](manuscript/Paper_2_Preprint.pdf) for equations, methods, results and limitations.
2. Download and extract the [public supplement](downloads/Paper_2_Public_Supplement.zip).
3. Run `python verify_public_summaries.py` from the extracted folder to check checksums, 1,800 metric rows, 360 precision rows and gate arithmetic.
4. Install `requirements.txt` and run `python build_figures.py` to regenerate the three figures. Run checksum verification before regenerating figures.

The archive-audit scripts require the original experiment ZIP, which is not included. Public summaries support arithmetic checks and figure regeneration; they do not provide full per-example or model-side replication.

### Evidence and boundaries

| Claim | Evidence | Boundary |
|---|---|---|
| Archived summaries are internally consistent | Offline recomputation of 1,800 metric and 360 precision rows | Not independent model execution |
| Overall gate failed | SmolLM2 sign agreement 0.840341 < 0.85 | Descriptive gate; three seeds per model |
| Local predictions can be numerically sensitive | Finite-difference step and dtype comparisons | Does not isolate a unique mechanism |
| Some multi-edit fits are stronger with measured pairs | Archived multi-edit table | Extra response information is required |

These scalar response measurements do not establish improved generated-answer accuracy, general model repair or a practical model-merging advantage. The paper makes no priority claim and is not peer reviewed.

### Files and versioning

- `manuscript/`: reading copy of the preprint.
- `downloads/`: public numerical supplement.
- `analysis/`: selected tables, configuration and audit scripts.
- `docs/`: research website, metadata and interactive result explorer.
- `CITATION.cff`: author and citation information.
- `CHANGELOG.md`: changes across repository versions.

The original source archive contains dataset-derived text and model-derived edits and is not redistributed. Original archive SHA-256: `7c9d8d83c72544f61fa3af9d8d209c613bb997fb53457c2bb5fb3722063696ab`.

### Citation and declarations

Use the repository's **Cite this repository** feature. Published Zenodo preprint: [10.5281/zenodo.24746619](https://doi.org/10.5281/zenodo.24746619).

No research funding or conflicts of interest were reported. AI tools assisted with writing and code analysis. Author-generated materials are CC BY 4.0; dependencies and external resources retain their own terms.

[Fluid Tensors research program](https://github.com/Harmain11/fluid-tensors) · [Paper 1](https://zenodo.org/records/24338059)
