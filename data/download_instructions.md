# Neural Data Download Instructions

## DANDI 001701 Dataset (Aery Jones et al., 2026)

**Title:** "Entorinal cortex represents task-relevant remote locations independent of CA1"

**Description:** MEC + Hippocampal Neuropixels recordings from 12 mice performing a spatial alternation task. Used for the neural correspondence analysis in Section 5 of the main paper.

**Size:** ~5.8 GB (218 NWB files, 12 subjects)

### Option A: Download via provided script

```bash
python code/neural_analysis/download_dandi_001701.py --subjects AppleBottom Curie Franklin
```

Options:
- `--subjects`: Specify subset of subjects (default: all 12)
- `--workers N`: N concurrent download threads (default: 4)
- `--dry-run`: List files without downloading
- `--output-dir PATH`: Custom output directory (default: data/dandi_001701/)

### Option B: Download via DANDI CLI

```bash
pip install dandi
dandi download https://dandiarchive.org/dandiset/001701
```

### Option C: Manual download

Visit: https://dandiarchive.org/dandiset/001701

### Subjects used in the paper

AppleBottom, BaggySweatpants, Curie, Franklin, Lamarr, Lovelace, Noether, Payne, StickPin, StrappyReeboks, TopCoat, TopHat

Place downloaded files under: `data/dandi_001701/sub-<SubjectName>/`

---

## CRCNS hc-6 Dataset (Bon et al.)

**Title:** Human cortical and hippocampal recordings during visual-spatial navigation

**Description:** Hippocampal recordings from 6 human epilepsy patients. Used for the place field analysis in Section 5.1 of the main paper.

**Size:** ~2 GB (210 .mat files)

### Download

1. Register at: https://crcns.org/data-sets/hc/hc-6
2. Accept the data use agreement
3. Download the Bon EEG data archive
4. Place .mat files under: `data/hc-6/data/Bon/EEG/`

### Citation

Bon V. et al. (2026). Data from human cortical and hippocampal recordings during a visual-spatial navigation task. CRCNS.org. hc-6.

---

## Data Usage Note

The raw neural data files are NOT included in this reproducibility package due to their large size (~8 GB total). The provided analysis scripts can reproduce all reported results once the data is downloaded to the appropriate directory structure shown above.

For reviewer convenience, pre-computed analysis results (RSA scores, place field images, statistical summaries) ARE included in `results/neural_analysis/` and `results/pilot_outputs/`, allowing verification of reported numbers without downloading raw data.
