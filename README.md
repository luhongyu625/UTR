# UTR: Unbind, Transfer, Rebind — Reproducibility Package

This package contains all code and pre-computed results for:

> **Unbind, Transfer, Rebind: Fixed-Dimensional Superposition Codes against Perceptual Aliasing**

## Supplementary Material

The technical appendix ([supplementary.pdf](supplementary.pdf), 61 pages) contains the full proofs
(Appendices A–C), decoder feasibility and Gram-spectrum analyses (E–F), the neural-analysis protocol
and statistics (G), cross-environment alignment details (I), and all per-experiment hyperparameters.

## Quick Start

```bash
pip install -r requirements.txt
cd code/experiments
python experiment1_cscg_baseline.py
```

## Package Structure

```
utr_aaai2027_reproducibility/
├── code/                           ← All source code
│   ├── utr_core/                   ← UTR core: RFF, CSCG, role codes, loop
│   ├── environments/               ← Grid maze environment definitions
│   ├── experiments/                ← Main experiment scripts
│   │   └── cross_env/              ← Cross-environment transfer scripts
│   ├── decoder_ablation/           ← Decoder ablation (Appendix E)
│   ├── gram_spectrum/              ← Gram matrix spectrum analysis (Appendix F)
│   ├── neural_analysis/            ← Neural data analysis pipeline
│   │   ├── experiment_x_pipeline_bon_v3.py   ← UTR-neural binding pipeline
│   │   ├── experiment_x_placefield_raw.py     ← Place field generation
│   │   ├── _placefield_figure8_v5.py          ← Place field visualization
│   │   ├── effect_size_loo_analysis.py        ← Effect size + leave-one-out (Appendix G)
│   │   ├── representation_control_analysis.py ← CKA/CCA/PCA control analysis (Appendix I)
│   │   └── download_dandi_001701.py           ← DANDI dataset downloader
│   ├── baselines/                  ← Baseline implementations
│   │   ├── wbu_belief/             ← WBU-Belief + GRU + Obs-only ablations
│   │   ├── beta_vae/               ← β-VAE baseline
│   │   ├── deep_sr/                ← Deep SR baseline
│   │   ├── sr_baseline.py          ← Successor Representation baseline
│   │   └── compressors.py          ← PCA and other compressors
│   └── storage_experiment/         ← (removed; not referenced in paper)
├── results/                        ← Pre-computed experimental results
│   ├── experiment1/                ← CSCG baseline results
│   ├── experiment2/                ← RFF capacity results
│   ├── experiment3/                ← UTR dynamic results
│   ├── experiment4/                ← Global transition results
│   ├── decoder_ablation/           ← Decoder ablation results
│   ├── gram_spectrum/              ← Gram spectrum results
│   └── neural_analysis/           ← Neural analysis results
└── README.md                       ← This file
```

## 1. Dependencies

```bash
pip install -r requirements.txt
```

Key packages: numpy, scipy, scikit-learn, torch, matplotlib, dandi, pynwb, statsmodels.

## 2. Neural Data

### DANDI 001701
- Download: `python code/neural_analysis/download_dandi_001701.py`
- Dataset: Aery Jones et al. (2026), "Entorhinal cortex represents task-relevant remote locations"
- ~5.8 GB, 12 mice, MEC + hippocampal Neuropixels

### CRCNS hc-6
- Download: Register at https://crcns.org/data-sets/hc/hc-6
- Download the Bon subset (sessions 3-10)
- Place .mat files in a local data directory and update the path in the pipeline scripts

## 3. Environments

| Environment | Size | Max Alias | Purpose |
|-------------|------|-----------|---------|
| Wall Maze | 8×10 | 8 | Belief recovery, dynamic inference |
| Open Grid | 6×8 | 10 | Belief recovery, dynamic inference |
| Two Corridors | 18 pos | 2 | Belief recovery, dynamic inference |
| Hierarchical Maze | 25×25 | ~60 | Zero-shot transfer |

## 4. Reproducing Experiments

### Experiment 1: CSCG Baseline Training (Table 1)
```bash
cd code/experiments
python experiment1_cscg_baseline.py
```
Results: `results/experiment1/`

### Experiment 2: RFF Capacity Analysis (Appendix A)
```bash
cd code/experiments
python experiment2a_theorem_validation.py    # Theorem 1 SNR validation
python experiment2b_compression_benchmark.py  # Compression benchmark
```
Results: `results/experiment2/`

### Experiment 3: UTR Dynamic Belief Tracking (Table 1, Fig 4)
```bash
cd code/experiments
python experiment3a_d_sensitivity.py   # D sensitivity sweep
python experiment3b_ablation.py         # Ablation study
```
Results: `results/experiment3/`

### Experiment 4: Global Transfer Comparison (Appendix B)
```bash
cd code/experiments
python experiment4_transfer_comparison.py
```
Results: `results/experiment4/`

### Cross-Environment Transfer (Table 3)
```bash
cd code/experiments/cross_env
python phase1_build_library.py       # Train CSCG+UTR on source environments
python phase2_zeroshot_transfer.py   # Zero-shot transfer to target
```

### Decoder Ablation (Appendix E)
```bash
cd code/decoder_ablation
python decoder_ablation.py
```
Results: `results/decoder_ablation/`

### Gram Spectrum Conditioning (Appendix F)
```bash
cd code/gram_spectrum
python gram_spectrum_experiment.py
```
Results: `results/gram_spectrum/`

### Neural Correspondence Analysis (Section 5)

#### Place Field Generation (Fig 5)
```bash
cd code/neural_analysis
# Step 1: Run UTR-neural binding pipeline
python experiment_x_pipeline_bon_v3.py
# Step 2: Place field visualization
python _placefield_figure8_v5.py
python experiment_x_placefield_raw.py
```

#### DANDI 001701 Analysis (Fig 6, Appendix G)
```bash
cd code/neural_analysis
python experiment_x_pipeline_bon_v3.py    # Pipeline
python effect_size_loo_analysis.py         # Effect size + leave-one-out
cd code/experiments
python make_figure_dandi.py                # Generate DANDI figure
```

#### RSA Control Analysis (Appendix I)
```bash
cd code/neural_analysis
python representation_control_analysis.py
```

### Learned Baselines (Table 2, Appendix H)
```bash
# WBU-Belief + GRU + Obs-only ablations
cd code/baselines/wbu_belief
python run_experiment.py
python ablations.py

# β-VAE
cd code/baselines/beta_vae
python evaluate.py

# Deep SR
cd code/baselines/deep_sr
python evaluate.py
```

## 5. Code-to-Paper Mapping

| Paper Section | Code | Results |
|---------------|------|---------|
| Section 3 (Method) | `code/utr_core/` | — |
| Table 1 (Capacity) | `experiments/experiment1_cscg_baseline.py`, `experiment3a_d_sensitivity.py` | `results/experiment1/`, `results/experiment3/` |
| Table 2 (Baselines) | `baselines/wbu_belief/`, `baselines/beta_vae/`, `baselines/deep_sr/`, `baselines/sr_baseline.py`, `baselines/compressors.py` | — |
| Table 3 (Transfer) | `experiments/cross_env/phase1_build_library.py`, `phase2_zeroshot_transfer.py` | — |
| Fig 4 (Ablation) | `experiments/experiment3b_ablation.py` | `results/experiment3/` |
| Fig 5 (Place Fields) | `neural_analysis/experiment_x_pipeline_bon_v3.py`, `_placefield_figure8_v5.py` | `results/neural_analysis/` |
| Fig 6 (DANDI) | `neural_analysis/experiment_x_pipeline_bon_v3.py`, `experiments/make_figure_dandi.py` | `results/neural_analysis/` |
| Appendix A (SNR Bounds) | `experiments/experiment2a_theorem_validation.py` | `results/experiment2/` |
| Appendix B (Transfer Infeasibility) | `experiments/experiment4_transfer_comparison.py` | `results/experiment4/` |
| Appendix C (Multi-Step Error) | `code/utr_core/utr_loop.py` | — |
| Appendix D (Worked Example) | `code/utr_core/rff.py` | — |
| Appendix E (Decoder Ablation + Complexity) | `decoder_ablation/decoder_ablation.py` | `results/decoder_ablation/` |
| Appendix F (Gram Spectrum) | `gram_spectrum/gram_spectrum_experiment.py` | `results/gram_spectrum/` |
| Appendix G (DANDI Details) | `neural_analysis/effect_size_loo_analysis.py` | `results/neural_analysis/` |
| Appendix H (Learned Baselines) | `baselines/wbu_belief/`, `baselines/beta_vae/`, `baselines/deep_sr/` | — |
| Appendix I (RSA Control) | `neural_analysis/representation_control_analysis.py` | `results/neural_analysis/` |

## 6. Notes

1. **Random seeds:** All experiments use seed=42 unless otherwise noted. CSCG training uses multiple restarts.
2. **Neural data:** DANDI 001701 and CRCNS hc-6 require registration. See download instructions above.
3. **Hardware:** All experiments can run on a single CPU. Neural analysis takes ~2 hours. Baseline training (WBU, β-VAE) benefits from GPU.
4. **Expected runtime:**
   - Experiments 1–3: ~5 minutes each
   - Experiment 4: ~10 minutes
   - Cross-env transfer: ~15 minutes
   - Decoder ablation: ~15 minutes
   - Gram spectrum: ~5 minutes
   - Neural analysis (full): ~2 hours
   - Baseline training: ~30 minutes each
