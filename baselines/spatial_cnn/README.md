# Spatial CNN baseline

This contribution uses the shared TreeSatAI preparation pipeline and evaluates a randomly initialized PyTorch CNN on the same geographic splits as the team's SSL4EO temporal model.

## Run from the repository root

Use the repository's existing Python environment and requirements. If the team has already prepared `data/prepared/x.npy`, `y.npy`, `coords.npy`, and `ids.npy`, run this command in PowerShell.

```powershell
.\.venv\Scripts\python.exe baselines/spatial_cnn/train.py --data data/prepared --reference data/prepared --output runs/spatial_cnn --augment
```

Use a new output directory for each run. The script selects the checkpoint by validation macro-F1 and scores the internal test split once after selection. It writes accuracy, macro-F1, weighted F1, top-3 accuracy, per-class results, confusion matrices, and sample-level predictions using the team's evaluation file names and column conventions.

### Recreate the recorded inputs if the prepared arrays are missing

Put the three original ZIP archives in a local directory such as `course_archives`. The repository records the original source filenames and file sizes. The helper selects matching entries, including exports suffixed `(1)` where the recorded run used that version, and writes the canonical filenames to a new directory. The training command then verifies the regenerated dataset and split indices against the team's committed metadata and loads the team's committed normalization.

```powershell
.\.venv\Scripts\python.exe baselines/spatial_cnn/restore_inputs.py --archives course_archives --output data/recorded_geojson
.\.venv\Scripts\python.exe prepare_data.py --input data/recorded_geojson --output data/prepared_cnn
.\.venv\Scripts\python.exe baselines/spatial_cnn/train.py --data data/prepared_cnn --reference data/prepared --output runs/spatial_cnn --augment
```

The raw patches, cached arrays and output folder are local. Keep the team's tracked `data/prepared` metadata available for verification.

## Model and shared data definition

- The team parser makes one tensor per sample with shape `[8 months, 15 channels, 5 rows, 5 columns]`. It uses March–October 2022 and the following channel order. `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, NDVI, EVI, EVI2, SAVI, NDWI`.
- The baseline reads the same sample labels, normalization file and train/validation/test indices. It applies the team's rule that a month is observed when at least 50% of its spectral pixels are finite. A patch with no observed month is excluded from training/evaluation and receives an `insufficient_observations` status during inference.
- For the CNN, missing values are filled with the shared training mean and each band is standardized with the shared training standard deviation. Unobserved months are zeroed after standardization. The CNN flattens the monthly channels to 120 spatial channels and appends eight observation-mask channels. Its two 3 × 3 convolution blocks, global average pooling and species classifier are trained from scratch at the original 5 × 5 resolution.
- The model uses inverse-square-root class weights, AdamW and optional rotations and flips applied consistently across the patch. This run compares two complete model pipelines on the same inputs and rows. Their differences include architecture, pretraining, feature processing and training objective.

## Predict new locations

```powershell
.\.venv\Scripts\python.exe baselines/spatial_cnn/predict.py --checkpoint runs/spatial_cnn/best.pt --input runs/ssl4eo_temporal/unlabeled_example.geojson --output runs/spatial_cnn/example_predictions.csv
```

The prediction script shares `prepare_data.py` with the temporal model and emits the same columns. A coordinate-only instructor CSV needs the matching Sentinel-2 patches extracted first. Confidence is the highest softmax score.

## Verified comparison

The checked run used the exact fingerprint recorded by the team's temporal experiment at commit `58476882d6e4d26668596c63ee1c31d05889e05c`. Training, validation, and internal test sizes were 26,863, 5,748, and 5,235. The validation and test output rows were verified against the team's saved rows by sample ID, longitude, latitude, and true species, in order.

| Model | Validation accuracy | Validation macro-F1 | Internal test accuracy | Internal test macro-F1 |
|---|---:|---:|---:|---:|
| Spatial CNN from scratch | 69.21% | 0.5727 | 70.81% | 0.5802 |
| Team SSL4EO temporal model | 66.21% | 0.5453 | 67.85% | 0.5466 |

The CNN checkpoint came from epoch 19 of 20, selected by validation macro-F1. The comparison uses the internal geographic test split. The instructor's independent test remains separate.
