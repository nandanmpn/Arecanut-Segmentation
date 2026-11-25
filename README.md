# Arecanut-Segmentation
Arecanut segmantation using transformers

**Dataset : **https://davangereuniversity.ac.in/arecanut-database/

# Arecanut Bunch Segmentation (5-Fold Cross-Validation)

This repository contains a Google Colab notebook (`Arecanut_Segmentation_5Fold_Colab.ipynb`) for benchmarking four deep learning models on arecanut bunch segmentation using 5-fold cross-validation.

## Models Benchmarked

Each model runs in its own notebook cell with the following default hyperparameters:

| Model | Identifier | Batch Size | Learning Rate |
| :--- | :--- | :---: | :---: |
| **SegFormer-B2** | `segformer_b2` | 16 | `6e-5` |
| **Mask2Former (Swin-T)** | `mask2former_swin_t` | 8 | `3e-5` |
| **DINOv2-S + Conv Head** | `dinov2_small` | 16 | `2e-5` |
| **SAM 2.1 Hiera-T** (fine-tuned, box-prompted) | `sam2_hiera_t` | 6 | `5e-5` |

## Dataset & Experimental Protocol

* **Dataset:** `DU_UBDTCE_Database.zip`
  * Raw images: 1,017
  * Duplicates removed: 274
  * Unique images used: 743 (split across 5 folds: 149, 149, 149, 148, 148)
  * Mean foreground fraction: 0.520 (0 empty masks)
* **Cross-Validation:** 5-fold CV where fold *k* is the test set, fold *k+1* is the validation set (used only to select the best epoch), and the remaining 3 folds form the training set.
* **Training:** 40 epochs per fold for every model (`SEED = 0`, no early stopping). The checkpoint with the highest validation Dice score is restored for test-fold evaluation.

## Quick Start (Google Colab)

1. Open `Arecanut_Segmentation_5Fold_Colab.ipynb` in Google Colab.
2. Enable GPU acceleration via **Runtime ▸ Change runtime type ▸ GPU**.
3. Upload `DU_UBDTCE_Database.zip` to `/content/` (or update `ZIP_PATH` in the Config cell to point to Google Drive).
4. Run **Sections 1–5** once to install dependencies and initialize configuration, data, metrics, training engine, and models.
5. Run the **4 model cells**. Completed folds are saved automatically and skipped on re-run, allowing you to resume across sessions.
6. Run the **final comparison cell** to generate aggregate metrics, statistical tests, figures, and a downloadable zip bundle.

> **Tip:** Set `QUICK = True` in the Config cell to run a fast 1-fold, 2-epoch smoke test. Outputs are written to a separate `_QUICK` directory.

## Key Configuration Options

Adjust these variables in **Section 1 (Config)** as needed:

* `USE_DRIVE = True`: Mounts Google Drive and saves outputs to `/content/drive/MyDrive/arecanut_segmentation_results` so progress survives runtime disconnects.
* `FOLDS = [0, 1, 2, 3, 4]`: Run a subset of folds (e.g., `[0, 1]`) to split training across multiple sessions.
* `SAVE_WEIGHTS = False`: Set to `True` to save the best model weights for every fold.
* `SEG_BS`: Reduce batch sizes if you encounter CUDA out-of-memory (OOM) errors.

## Outputs

All outputs are saved under `arecanut_segmentation_results/`:

* `segmented_images/`: Out-of-fold predictions for every model and image:
  * `<model>__<image>__segmented.png`: RGB image with background removed.
  * `<model>__<image>__mask.png`: Binary segmentation mask.
* `results_json/`: Per-fold and aggregate evaluation metrics.
* `figures/`:
  * **Per-model:** Per-fold metric tables (mean ± SD), training curves, per-fold bar charts, metric distributions, and best/median/worst qualitative examples.
  * **Cross-model comparison:** Summary table (mean ± SD), publication-ready LaTeX table, bar/box/learning-curve/efficiency plots, Friedman + Holm-corrected Wilcoxon statistical tests, side-by-side qualitative comparisons, and a zip archive of all results.

## Dependencies

Installed automatically in the first code cell:
`transformers`, `timm`, `accelerate`, `scikit-learn`, `scipy`, `opencv-python-headless`, `pandas`, `matplotlib`, `seaborn`, `tqdm`.
