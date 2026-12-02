# Fluid Tensors: Predicting Interactions Between Transformer Weight Edits

Research by **Harmain Dastgir** · [ORCID](https://orcid.org/0009-0004-1090-545X) · Independent researcher

Exploratory analysis of archived NWSC V6 experiments on Qwen2.5-0.5B and SmolLM2-360M. This repository is being prepared for the Paper 2 preprint release.

## What the study found

At edit scale 0.5, Qwen achieved mean NLL R² 0.907791 and sign agreement 0.957522. SmolLM2 achieved 0.937893 and 0.840341. The overall notebook-defined two-model gate failed. Step-size and numerical-precision comparisons reveal important sensitivity.

The study does not establish improved generated-answer accuracy, a practical model-merging advantage, or independent model-side replication. Offline checks recomputed 1,800 metric summaries and 360 precision summaries from saved arrays.

## Availability

The manuscript and public analysis materials are being finalized. The original archive contains dataset-derived text and model-derived edits and is excluded pending review of redistribution terms. No Paper 2 DOI has been published yet.

## Research program

[Fluid Tensors](https://github.com/Harmain11/fluid-tensors) · [Research website](https://harmain11.github.io/fluid-tensors/)

## Declarations

No research funding or conflicts of interest were reported by the author. AI tools assisted with writing and code analysis.
