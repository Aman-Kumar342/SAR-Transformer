# Plan: Project 2 (Capstone) → IEEE Access–style LaTeX (like Project 1)

## Goal

Produce an **IEEE Access–format** article for **ST-SARFormer** / *Deep Learning-Driven Change Detection in Multi-Temporal SAR Imagery for Resilient Urban Planning*, mirroring the structure and tooling used in **Project 1** (`Privacy_Preserving_...zip`: `ieeeaccess` document class, `IEEEtran` bibliography style, `R0_Manuscript.tex`–style front matter).

## Reference inputs

| Source | Role |
|--------|------|
| `_extract_p1/R0_Manuscript.tex` | Template: `\documentclass{ieeeaccess}`, `\history`, `\doi`, `\title`, `\author`, `\markboth`, `\corresp`, `abstract` / `keywords`, `\maketitle`, `\section`, `\bibliographystyle{IEEEtran}`, `\bibliography{...}`, `\IEEEbiographynophoto` |
| `_extract_p1/ieeeaccess.cls`, `IEEEtran.cls` | Bundled in deliverable zip for Overleaf |
| `_extract_p2/thesis_latex/` | **Content** source: `main.tex` title/authors, `frontmatter/abstract.tex`, `chapters/chapter1–6` |
| `references.bib` (thesis) | Bibliography keys already aligned with chapter `\cite{...}` |

## Content mapping (thesis chapter → IEEE article section)

1. **Abstract / Keywords** — Condense `frontmatter/abstract.tex` to IEEE `abstract` + `keywords` environments (remove `\chapter*`, thesis TOC hooks).
2. **Introduction** — `chapter1`: urban monitoring, SAR vs optical, speckle + deployment gap, objectives as contribution bullets.
3. **Related work** — `chapter2`: change detection evolution, deep SAR models, temporal modelling (ConvLSTM~\cite{shi2015convlstm}), edge compression; keep citations from `references.bib` only.
4. **System architecture** — `chapter3`: five-stage pipeline, module decomposition; one architecture figure (`fig_3_1_architecture.png`).
5. **Methodology** — `chapter4`: SpaceNet6~\cite{shermeyer2020spacenet6}, Log–Yeo–Johnson GPU pipeline, MobileNetV3~\cite{howard2019mobilenetv3}, ConvLSTM, Dynamic MoE + KD~\cite{hinton2015distilling,shazeer2017outrageously}, resilience metrics, TensorRT/Jetson note; equation for composite loss.
6. **Experiments** — `chapter5`: metrics (F1, mIoU, AUC), headline table vs U-Net / HRNet / teacher, latency on Xavier NX, ablations ($T{=}4$ vs $T{=}2$, ConvLSTM vs frame difference).
7. **Conclusion** — `chapter6`: summary, challenges, short future work list.
8. **Author bios** — `IEEEbiographynophoto` for three students + advisor (no photo assets required for first compile).

## Figures

The thesis Overleaf project expects PNGs under `thesis_latex/figures/` (e.g. `fig_3_1_architecture.png`, `fig_5_7_f1_bar_chart.png`). Those files were **not** in the downloaded zip in this workspace. The manuscript uses a **`\capstonefig`** helper: if `figures/<name>.png` exists it includes it; otherwise it prints a framed placeholder so **the project still compiles** until you copy PNGs into `ST_SARFormer_IEEE_Access/figures/`.

## Deliverables (repo folder)

| Path | Purpose |
|------|---------|
| `ST_SARFormer_IEEE_Access/ST_SARFormer_Manuscript.tex` | Main article |
| `ST_SARFormer_IEEE_Access/references.bib` | Copied from thesis |
| `ST_SARFormer_IEEE_Access/ieeeaccess.cls`, `IEEEtran.cls` | Same as Project 1 bundle |
| `ST_SARFormer_IEEE_Access/figures/README.txt` | List of expected figure filenames |
| `ST_SARFormer_IEEE_Access.zip` | Upload to Overleaf |

## Overleaf steps (after unzip)

1. New project → Upload `ST_SARFormer_IEEE_Access.zip`.
2. Set **Main document** to `ST_SARFormer_Manuscript.tex`.
3. Compiler: **pdfLaTeX** (default for this template).
4. Copy thesis `figures/*.png` into project `figures/` to replace placeholders.
5. Replace placeholder `\history{...}`, `\doi{...}`, and `\corresp{...}` with venue-appropriate text when submitting.

## Optional follow-ups

- Shorten for **IEEE conference** (`IEEEtran` conference mode) if a venue requires page limits.
- Add `ACCESSeditor` or journal-specific metadata when targeting IEEE Access submission portal.
- Regenerate plots and re-export PNGs at **300 dpi** for final camera-ready.
