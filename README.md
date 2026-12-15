# fractal-texture-defect-detection

Training-free detection of defects in textures by invariant block matching against a few defect-free reference images.
The detector is derived from the encoder of a fractal (partitioned iterated function system, PIFS) image codec: every block of
a test image is matched against all blocks of the reference in the eight rotations and reflections of the square, with a bounded
least-squares fit of contrast and brightness; the normalised residual of the best match is the anomaly score. It needs no
training, no neural network, no GPU and no pretrained weights.

This repository contains the code, the protocol and the per-tile scores behind the paper

> V. A. Kalinkin, *From fractal image coding to training-free texture defect detection: invariant block matching with a few
> reference images*. Manuscript for Electronic Letters on Computer Vision and Image Analysis (ELCVIA), 2026.

**One code base for everything.** All numbers of the paper (our method, PatchCore, PaDiM, AnomalyDINO-S, the control design,
the ablation, the common pixel-level evaluation, the synthetic experiments) are produced by the ten scripts below (about 1800 lines, no comments in the code). The experiments are
listed in one table (`run.py`), and the tables and intervals are computed from the saved scores by `report.py`.

## Contents

| File | Purpose |
|------|---------|
| `common.py` | AUROC and FPR95, reading the MVTec AD folder layout, the format of the score files |
| `eval_mvtec.py` | **The detector** (`plain`, `affine`, `affine_iso`; variants `plain`, `center`, `light`, `full`) and its evaluation on a dataset in MVTec AD layout |
| `datasets.py` | Data preparation: AITEX (main design and control design, several choices of the reference), MVTec AD under condition shifts, DAGM 2007, illumination measurements |
| `anomalydino.py` | AnomalyDINO-S (DINOv2 ViT-S/14), with and without the eight symmetries in the bank |
| `run_patchcore.py` | PatchCore and PaDiM through anomalib |
| `bootstrap_ci.py` | Paired bootstrap for AUROC and FPR95; resamples whole strips (cluster bootstrap) |
| `pixel_eval.py` | One function for the pixel-level AUROC of all methods, from saved anomaly maps |
| `synthetic.py` | Synthetic experiments of the paper (tables of the synthetic section, figure) |
| `run.py` | Prepares the data and runs all experiments of the table, one process each |
| `report.py` | All tables, intervals and the decision rule, from the saved scores: `results/REPORT.txt` |
| `legacy/` | Designs v1 and v2 of the first submission (history table of the paper only) |
| `PROTOCOL.md`, `PROTOCOL_review.md` | The protocol fixed before the runs, with amendments (the second file is amendment 3, committed before the revised runs) |

The code has no comments; log messages are in Russian, the command-line options are in English.

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt                 # our method, statistics, report
# baselines: install PyTorch for your device first (CUDA build for an NVIDIA GPU), then
pip install -r requirements-baselines.txt       # PatchCore, PaDiM (anomalib), AnomalyDINO-S
```

## Data

The datasets are not redistributed here.

* **AITEX Fabric Image Database** (Silvestre-Blanes et al., Autex Research Journal, 2019): <https://www.aitex.es/afid/>.
  The scripts expect the folders `Defect_images`, `Mask_images` and `NODefect_images/<fabric>` (as in the Kaggle copy).
  The Kaggle copy is licensed CC BY-NC-ND 4.0 (non-commercial, no derivatives), which is why this repository publishes
  scripts and scores but no tiles or other adapted images. Cite the original paper.
* **MVTec AD** (Bergmann et al., CVPR 2019): <https://www.mvtec.com/company/research/datasets/mvtec-ad>, licence CC BY-NC-SA 4.0
  (non-commercial use).
* **DAGM 2007** (optional): Heidelberg HCI; copies exist on Kaggle. `datasets.py dagm` was written for the usual folder layout
  (`ClassN/Train`, `ClassN/Test`, `Label/<name>_label.PNG`); if it does not find it, it prints what it sees.

## Reproducing the paper

```bash
# 1. quick check (one fabric, one reference; minutes)
python run.py --aitex ~/aitex/archive --quick

# 2. the experiments of the paper (groups main ctrl abl mvtec synth): prepares the data and runs everything (hours);
#    finished experiments are skipped on a rerun, so an interrupted run can simply be started again
python run.py --aitex ~/aitex/archive --mvtec ~/mvtec_anomaly_detection

# 2b. optional descriptive experiments (not in the decision rule)
python run.py --aitex ~/aitex/archive --groups sens gain seeds

# 3. tables, intervals, decision rule, pixel-level evaluation -> results/REPORT.txt
python report.py --res results
```

Useful options of `run.py`: `--dry-run` (show the plan), `--groups ...` (run a part; the default is `main ctrl abl mvtec synth`),
`--only "pcA_*"` (name patterns), `--fabrics`, `--textures`, `--device`, `--accelerator`, `--force`.

| Group | Experiments (default groups first; the last four are optional and descriptive) |
|-------|-------------|
| `main` | all methods on the main design of AITEX, 1 and 4 references, with anomaly maps |
| `ctrl` | the control design (defect-free tiles taken from the defective strips) |
| `abl` | ablation of the components of the score |
| `mvtec` | five MVTec AD textures under no shift, an illumination shift and a rotation |
| `synth` | the synthetic experiments (`synthetic.py`) |
| `sens` | sensitivity to block size, stride, contrast bounds and the weight of the brightness term |
| `gain` | invariance to a global gain of the test images |
| `seeds` | five other random choices of the reference |
| `dagm` | DAGM 2007 (exploratory) |

Every experiment writes the score of every test tile to `results/<name>.json` (these small files are committed; the anomaly maps in
`results/maps/` and the logs are not). The score files have the same format as in the first submission (`v3res/`). `results/environment.txt` records the versions and the
devices of the run.

PatchCore and AnomalyDINO-S results depend on the library versions, the device and the coreset sampling, so small differences
from the numbers of the paper are expected; the saved score files are the numbers behind the paper.

## Using the detector on your own images

Arrange the images in the MVTec AD layout

```
<root>/<category>/train/good/*.png          the references (the first --shots images in sorted order are used)
<root>/<category>/test/<type>/*.png         test images; <type> = good for defect-free ones
<root>/<category>/ground_truth/<type>/<name>_mask.png     masks of the defective ones
```

and run the full method with the parameters of the paper:

```bash
python eval_mvtec.py --root <root> --cat <category> --shots 1 --variant full --save-scores scores.json
```

| Variant (`--variant`) | Meaning |
|---------|---------|
| `plain` | Plain pixel matching, no fit |
| `center` | Centring only (contrast fixed to 1) |
| `light` | Bounded fit of contrast and brightness, no isometries, no brightness term |
| `full` | Light + the eight isometries + the local-brightness term (weight 0.1) |

Any parameter can be set separately and overrides the variant: `--block`, `--stride`, `--smin`, `--smax` (`0` removes the upper
bound), `--norm` (divide the residual by the squared contrast), `--mean-w` (weight of the local-brightness term), `--mean-win`.
Images are resized to 256 x 256 grey scale (`--size`). The image score is the maximum of the defect map.

## Limitations

* AITEX is one fabric database with laboratory lighting; the illumination shifts on MVTec AD are synthetic. Design decisions
  were made on MVTec AD, so the MVTec AD results are not confirmatory.
* The one-reference and four-reference settings are not evaluated on identical test sets (a strip used as a reference leaves the
  test set); methods are compared within a setting, on identical tiles.
* The intervals describe one choice of the reference per fabric (the optional `seeds` group measures the spread over the choice).
* Timings are indicative and depend on the machine; `results/environment.txt` records it.
* `anomalydino.py`, `run_patchcore.py` and the DAGM preparation depend on external libraries, weights and files; if one of them fails, the log in `results/logs/` has the full error text.

## Citation

If you use the code or the scores, please cite the paper (see `CITATION.cff`). Please also cite the datasets and, for the
baselines, PatchCore (Roth et al., CVPR 2022), AnomalyDINO (Damm et al., WACV 2025) and anomalib (Akcay et al., ICIP 2022).

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets have their own terms, see above.
