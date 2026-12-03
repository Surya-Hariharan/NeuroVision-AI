# NeuroVision AI BraTS training and inference architecture

## Implemented research workflow

The current web path uses one axial FLAIR ResNet34. The ImageNet encoder is frozen and training optimizes its classifier head. See the [training and app commands](../README.md#train-and-run-the-flair-app). The rest of this document is the broader research design for future experiments with 3D localization, uncertainty, and explanation methods.

The first model estimates whether an axial FLAIR slice from a known glioma study has at least 576 mm² of tumor-mask coverage. It establishes whether MRI pixels improve on a strong slice-position baseline. The primary model for the volume viewer is a four-sequence 3D U-Net that predicts a glioma mask. These are two measurable tasks. Patient-level screening requires a separate cohort with tumor-negative exams and representative alternative findings.

Run the dataset audit and slice-position baseline before training. Record the resulting metrics and use the held-out protocol to measure each trained model.

The FLAIR workflow reads explicit patient partitions, scores a separate held-out test set, and uses the same volume preprocessing at inference time. [Training](../src/training/flair_trainer.py) · [Preprocessing](../src/flair.py) · [Inference](../src/app/flair_inference.py)

## Implemented lesion segmentation and data audit

The lesion workflow is a 2.5D RadImageNet ResNet50 U-Net on four sequences. Its settings are in the [README](../README.md#mri-lesion-review) and supersede the 3D design below, which remains a research option.

Voxel-level audit of all 1,251 local patients ([notebook 01](../notebooks/01_data_exploration.ipynb)):

| Finding | Consequence |
| --- | --- |
| One LPS orientation, 240 × 240 × 155, 1 mm | No orientation categories and no per-plane models |
| No exact duplicate T1 volumes or masks | No leakage found by this test |
| 192 float32 and 1,059 int16 patients, spread over all partitions | Likely two source pipelines; reported as a group |
| Foreground intensity scale differs by orders of magnitude | Per-volume, per-sequence normalization |
| A ±5 SD clip removed over 10% of enhancing-tumor voxels in 197 (FLAIR) and 131 (T1ce) patients | Replaced by a 99.95th percentile upper clip |
| 22 patients with brain masks differing by over 1% between FLAIR and another sequence | Flagged for visual review and reported as a group |
| No enhancing tumor in 26 train, 2 validation and 5 test patients | Rare-group sampling; the validation estimate for this group is weak |

Tumor size, position and source are used to sample and report, never as model inputs. Hospital-site analysis needs the TCIA mapping file.

## 1. Freeze the patient partitions

| Experiment | Train | Validation | Test | Purpose |
| --- | ---: | ---: | ---: | --- |
| Patient split | 875 | 188 | 188 | Compare viewing planes and sequences using the same held-out patients |
| Site-held-out split | 724 patients from 19 sites | 145 from four sites | 382 from UCSF-PDGM | Evaluate a separately trained run on an unseen source site within BraTS |

All 1,251 local IDs match the official labeled BraTS 2021 Task 1 training cohort. The four images and mask for each case share a 240 × 240 × 155 grid, 1 mm spacing, and LPS voxel orientation. Axial, coronal, and sagittal are views of that common grid. The source data were co-registered, resampled, and skull-stripped. The two project protocols reuse patients across protocols. Tune, calibrate, and train each protocol independently so the UCSF test site contributes no model-selection information to the site-held-out run. [BraTS benchmark and preprocessing](https://arxiv.org/html/2107.02314#S2) · [TCIA crosswalk and data access](https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/) · [CLAIM partitioning guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)

- Rebuild `artifacts/dataset_split` with the [README commands](../README.md#train-and-run-the-flair-app). For the optional site-held-out run, use the TCIA crosswalk to match BraTS 2021 IDs in the Task 1 Training cohort to their numeric site IDs. Assign site 18 to test, sites 4, 16, 20, and 21 to validation, and all remaining sites to training. Save this as the `train`, `val`, and `test` case lists expected by `src/data/build_brats_index.py --assignments`, then build to a separate output directory. Pin the manifest and index hashes to each run.
- Keep the test labels outside the training, tuning, checkpoint, calibration, and postprocessing entry points. A missing partition or unresolved patient ID is a hard error. Use a seeded, patient-grouped subdivision of validation to separate model selection from calibration and threshold fitting. Record those assignments before tuning.
- Treat tumor volume, location, enhancing-label presence, and source site as reporting groups. Keep them out of the image model's input. A mask-derived location or size would leak the answer at inference time.

## 2. Build one volume preprocessing path

1. Read NIfTI data, sequence names, shape, coded transforms, spacing, and finite voxel values. Reject missing sequences for the selected model, conflicting affine metadata, and image-to-mask grid mismatches. Verify the mask labels `{0, 1, 2, 4}` during training and evaluation. Serving runs on the image volumes alone.
2. Reorient aligned inputs by their affine to one canonical orientation and record the inverse transform. The local BraTS grid only needs axis handling, so this step can preserve the original samples. Map stored plane indexes through that transform or extract them on the original grid. Use synthetic flipped and permuted cases to check axes, neighbors, left/right, and overlay round trips. A v1 serving model trained on this corpus accepts BraTS-style prepared studies. Raw scanner studies require a validated registration, resampling, and brain-extraction pipeline that matches training.
3. Normalize each MRI sequence by the mean and standard deviation of its own finite nonzero brain foreground over the volume. Restore background to zero. Reject empty or effectively constant foreground and record preprocessing version and statistics. Any dataset-level statistics must come from train only. Keep masks discrete and use nearest-neighbor interpolation if a later, validated pipeline resamples them.
4. For the 2.5D slice model, take the previous, center, and next slice in a fixed anatomical order. Repeat the boundary slice when one neighbor is unavailable. Preserve in-plane aspect ratio by padding the shorter side before resizing to 224 × 224. Use the mask area of the original center slice for the label. Apply identical spatial augmentation to the three channels and use train-only, conservative geometric and intensity transforms. Evaluate a brain-containing subset defined by an image foreground rule in addition to the full grid.
5. For 3D training, stream or cache normalized volumes by case and preprocessing version. Sample overlapping 3D patches. Use image foreground for any crop available at serving, and train-only mask-guided sampling to increase tumor patch frequency. Save transforms so the final prediction lands on the original viewing grid. Verify training and serving tensors agree on the same reference case. [BraTS preprocessing](https://arxiv.org/html/2107.02314#S2) · [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z)

## 3. Train the slice benchmark and 3D model

### 2.5D slice benchmark

Use ResNet34 with an ImageNet-initialized encoder and one logit. Start with axial FLAIR, then train coronal and sagittal models with the same sequence, patience, search budget, and patient assignments. Keep the three input channels for adjacent FLAIR slices. Test FLAIR-only versus four-sequence input separately in the 3D experiment so plane and sequence effects stay interpretable.

The primary reference label is `mask_area_mm2 >= 576`. This keeps the previous axial 1% threshold on its 240 × 240 mm grid and defines a constant physical area across other planes. The negative class includes small mask intersections. Report `0 < area < 576 mm²` separately and measure the performance of a separately predeclared any-mask experiment if small-lesion detection is required. The research cutoff has no clinical validation.

The slice-position baseline uses the training positive rate at each indexed slice position. Run `python src/evaluation/slice_position_baseline.py artifacts/dataset_split` after generating the indexes. Pass the corresponding site-held-out index directory for that protocol. Compare the image model with the position-only result on the same slices. [Baseline implementation](../src/evaluation/slice_position_baseline.py)

### 3D localization

Use an nnU-Net-style, full-resolution 3D U-Net with instance normalization and four input channels in a fixed `FLAIR, T1, T1ce, T2` order. Train one multiclass head with contiguous class indices internally and map them back to BraTS labels on export. Start with cross-entropy plus soft Dice over foreground classes and a mix of lesion-centered and unbiased training patches. Derive whole tumor from labels `{1,2,4}`, tumor core from `{1,4}`, and enhancing tumor from `{4}`. Compare FLAIR-only using the same architecture and partitions. Fuse overlapping window scores in the full volume before applying the final decision rule. Start with window overlap 0.5 and Gaussian weighting. [BraTS labels and metrics](https://arxiv.org/html/2107.02314#S2) · [nnU-Net](https://doi.org/10.1038/s41592-020-01008-z) · [MONAI sliding-window inference](https://monai.readthedocs.io/en/stable/modules.html#sliding-window-inference)

## 4. Tune hyperparameters on development data

The search values below are starting hypotheses. Record hardware, effective batch size, seeds, sampling rules, resolved config, optimizer state, and every trial result. Run one short pilot per model to establish memory and step time before booking a full search.

| Setting | 2.5D ResNet34 | 3D U-Net |
| --- | --- | --- |
| Start | AdamW, learning rate `1e-4`, weight decay `1e-4`, dropout `0.2`, effective batch 16, binary cross-entropy with logits | AdamW, learning rate `3e-4`, weight decay `1e-4`, patch `96 × 96 × 96`, batch 2 if memory permits, cross-entropy and soft Dice |
| First tuning pass | Learning rate `{3e-5, 1e-4, 3e-4}` and weight decay `{1e-5, 1e-4, 1e-3}` | Learning rate `{1e-4, 3e-4, 1e-3}` and foreground sampling probability `{0.33, 0.50}` |
| Follow-up | Compare dropout `{0.1, 0.2, 0.4}` on the best settings. Test weighted BCE or focal loss only if error analysis supports it. | Compare patches `{96³, 128³}` only if memory allows. Hold effective batch size and update budget stable where practical. |
| Checkpoint objective | Validation average precision, with sensitivity on smaller lesions reviewed separately | Mean of patient-macro Dice for whole tumor, tumor core, and enhancing tumor, counting metrics only on their prescribed populations |

- Run a deterministic batch and a tiny training-only overfit check first. Require falling loss and nontrivial predictions on those few examples before a full run. A failed check calls for investigating labels, transforms, loss, logits, and optimizer steps.
- Use a fixed optimizer-update budget per trial with the same validation cadence and patience. Start the pilot with evaluation every 1,000 optimizer updates and keep the best checkpoint. Set the full-run budget and patience from pilot learning curves and measured step time before search. Evaluate full volumes at the agreed intervals for the 3D model. Rerun the leading configuration with at least three seeds and report variation. Mixed precision is acceptable after a finite-loss check.
- Compare validation with a fixed, unaugmented subset of training patients using the same metrics and sampling rules. If both remain low, inspect label alignment and sampling, then test learning rate, context and model capacity. If train improves while validation degrades, restore the best checkpoint and compare regularization, augmentation and patient-balanced sampling. A failure concentrated at the held-out site calls for input and site review even when internal curves look good.

## 5. Lock the metric and threshold protocol

- For slice scoring, report average precision and AUROC per plane, then sensitivity, specificity, precision, F1 and the confusion matrix at the locked threshold. Choose the threshold on calibration data to meet a predeclared slice sensitivity goal, then report the resulting false positives. Report prevalence and confidence intervals with each subgroup. Use patient-cluster bootstrap for slice metrics and paired patient bootstrap for comparisons on the same cases. Mark a subgroup metric undefined when it has insufficient class support.
- For segmentation, compute Dice and HD95 in millimeters per patient and region. Prespecify conventions before evaluation. For each region use reference-positive cases for the primary Dice mean, assign Dice zero to missed nonempty regions, and report false-positive regions among reference-empty cases separately. Compute HD95 when both masks are nonempty and report the number of one-empty failures separately. For a challenge comparison, also report the organizer scorer separately so the empty-mask policy is explicit. If reporting lesion-level metrics, freeze connectivity and matching rules first and include false-positive lesions per volume.
- Report the full cohort and subgroups by tumor-volume quartile, location, and enhancing-label presence. Label site-held-out results as single-site generalization within BraTS. Save per-case outputs, failure examples and patient counts. Use the untouched test split once per locked experiment. An independent cohort with true tumor-negative exams is required to estimate patient-level screening specificity. [BraTS evaluation protocol](https://arxiv.org/html/2107.02314#S2.SS3) · [CLAIM evaluation guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/)

## 6. Calibrate probabilities and validate MC dropout

Fit temperature scaling for deterministic slice logits on the calibration patients and compare raw and calibrated Brier score, negative log-likelihood, and reliability plots. If computing ECE, compare the mean positive-class probability in each bin with the observed positive rate. Freeze binning and any calibration transform before testing. Calibrate the MC and deterministic paths separately if both will be served. [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html)

1. Train with dropout present. During MC inference, keep the model in evaluation mode and enable only dropout modules on an isolated model instance. Keep normalization statistics frozen. Add checks for stochastic output, stable normalization state, and unchanged deterministic output after an MC request.
2. Run independent stochastic passes. Test `T = 10, 20, 40` on calibration data for convergence and latency. Compute the mean of probabilities, predictive entropy, and the difference between predictive entropy and mean entropy across draws. Keep these as distinct quantities. Use the same MC mean score for classification and serving. For 3D inference, assemble a full probability volume for each draw before aggregating; patch seams must be checked during validation. Use online aggregation if memory requires it.
3. Compare deterministic, MC, and a simple confidence baseline with error-versus-coverage curves. Choose an abstention threshold on calibration data and propagate an explicit review status through the API and UI. Quantify which patients or slices are deferred, the errors left at each coverage, and the added latency. Deploy MC only if it improves that tradeoff. [Monte Carlo dropout](https://proceedings.mlr.press/v48/gal16.html)

## 7. Validate Grad-CAM++ as an explanation

Compute Grad-CAM++ for the 2.5D classifier using the deterministic forward pass and a fixed final convolutional target. Use the positive class logit when explaining evidence for the slice flag. Keep the output tagged as a positive-class map when inspecting negatives or false negatives. Map the heatmap back through resize, padding, orientation, and slice selection to the center slice. The neighboring slices informed the score, so the center overlay can only approximate which structures contributed. The 3D segmentation mask remains the primary volume localization output. [Grad-CAM++ paper](https://arxiv.org/abs/1710.11063)

Check images of true positives, false positives, and false negatives. On reference-positive slices measure whether the heatmap peak lands in the mask and compare heatmap overlap using a threshold selected on validation. Include a center-prior comparison, saliency parameter randomization, and checks for off-brain activation. Save the source slice, mask, target layer, score, and heatmap together for review. [Saliency sanity checks](https://arxiv.org/abs/1810.03292)

## 8. Package and serve the locked model

1. Package the weights with the architecture, sequence order, preprocessing, manifest hashes, calibration and abstention settings, evaluation report, and software versions. Require a strict checkpoint match and report model readiness separately from server process health.
2. Accept compatible NIfTI studies. Validate required sequences and geometry, share the training preprocess code, and perform batched slice inference or sliding-window 3D inference. Map predictions back to the original input affine. Return the model and preprocessing versions, compatible overlays for NiiVue, and an explicit status for review or invalid input. A single PNG or JPEG has no volume metadata for this trained path.
3. Before switching the app, test valid and incompatible input on the actual entry point, check overlay alignment, verify end-to-end prediction parity against the evaluator, and measure p50/p95 from upload through visualization on target hardware. Time deterministic, MC, and explanations separately. Use de-identified research studies while evaluating the pipeline.

## Implementation order and acceptance

| Stage | Deliverable and acceptance check |
| --- | --- |
| Data | Versioned manifests, volume loader, and shared preprocessing. Check all cases, axis permutations, transform inversion, fixed channel order, and matching train/serve tensors. |
| Slice baseline | Axial ResNet34 with saved checkpoints and validation predictions. Compare against the position-only baseline on identical cases, particularly small or central lesions. |
| 3D baseline | Four-sequence model with whole-volume predictions, a FLAIR-only comparison, and per-region segmentation metrics. Confirm window seams and original-grid overlay alignment. |
| Evaluation | Frozen configs and thresholds, both held-out protocols, paired confidence intervals, and reproducible failure examples. Keep each protocol's development data isolated. |
| Uncertainty and Grad-CAM++ | Calibration results, error-versus-coverage curves, mask alignment and explanation sanity checks. Report the extra latency. |
| App | Volume-based research inference with NiiVue overlays and compatible-model checks. Clinical screening requires external testing in the intended workflow. |
