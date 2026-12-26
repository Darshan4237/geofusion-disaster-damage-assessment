# Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images

## 1. Project identity

- **Project title:** Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images
- **Student:** DARSHAN N
- **USN:** 4NI25MC012
- **Programme:** Master of Computer Applications
- **Department:** Department of Master of Computer Applications
- **Institution:** The National Institute of Engineering
- **Institution status:** An Autonomous Institute under Visvesvaraya Technological University, Belagavi
- **Campus address used in the report:** NIE North Campus No. 50 (Part), Koorgalli Village, Hootagalli Industrial Area, Mysuru - 570018
- **Academic year used in the report:** 2026-2027 (interpreted from the reference report; confirm this is the correct academic year)
- **Project guide used in the report:** Pavan G (name supplied by the student; official designation was not provided)
- **Head of Department used in the report:** Dr. Ananth G S (taken from the supplied NIE report reference)
- **Principal used in the report:** Dr. Nagendra Parashar (taken from the supplied NIE report reference)
- **Report references:** `4NI23MC002_AbhishekSDeshpande.pdf` and `chethan report part2 v2.pdf`

## 2. Project purpose

The project classifies disaster damage severity from paired street-level and satellite images. It compares single-image classifiers and multimodal fusion models, evaluates predictions on a held-out test set, and explores the geographic distribution of predicted damage. A local web demonstration allows a user to sign in, upload a street/satellite image pair, and view a prediction.

The three output classes are **Minor Damage**, **Moderate Damage**, and **Severe Damage**. These are image-level class labels; the model does not outline individual damaged buildings or estimate exact physical damage boundaries.

## 3. Dataset and preparation

- **Dataset:** CVIAN, a paired street-view and satellite imagery dataset associated with the Hurricane Ian case study.
- **Dataset folders:** `00_SVI` (street-level imagery), `01_Satellite` (satellite imagery), and `02_Position` (geographic metadata and GeoJSON/shapefile).
- **Matched locations:** 4,121 street/satellite image pairs.
- **Image files:** 8,242 total (4,121 street images plus 4,121 satellite images).
- **Geographic records:** 4,121.
- **Duplicate image IDs:** 0 reported for each modality.
- **Conflicting damage labels for the same image ID:** 0 reported.
- **Unmatched pairs / missing GeoJSON records:** 0 reported; all 4,121 pairs matched geographic records.
- **Class mapping:** 0 = Minor Damage; 1 = Moderate Damage; 2 = Severe Damage.

### 3.1 Class counts

| Class | Street images | Satellite images | Matched pairs |
|---|---:|---:|---:|
| Minor Damage | 1,407 | 1,407 | 1,407 |
| Moderate Damage | 1,538 | 1,538 | 1,538 |
| Severe Damage | 1,176 | 1,176 | 1,176 |
| **Total** | **4,121** | **4,121** | **4,121** |

### 3.2 Train/test partition

- **Fit/training observations:** 3,283 (79.67%).
- **Test observations:** 838 (20.33%).
- The split was made by sequence so images from one sequence do not occur in both partitions.
- **Training sequences:** 155.
- **Test sequences:** 39.
- **Overlapping sequences:** 0.

| Class | Fit | Test |
|---|---:|---:|
| Minor Damage | 1,169 | 238 |
| Moderate Damage | 1,242 | 296 |
| Severe Damage | 872 | 304 |
| **Total** | **3,283** | **838** |

### 3.3 Image processing

1. Read the paired image files and their labels/metadata.
2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to the LAB lightness channel; the reported configuration is `clipLimit=2.0` and `tileGridSize=(8, 8)`.
3. Resize each image to 224 × 224 pixels.
4. Convert images to three-channel tensors.
5. Normalize using ImageNet mean and standard deviation.
6. For image-only runs, train and evaluate street and satellite streams separately; for multimodal runs, provide paired tensors for the same location.

Street images are panoramas and the original dimensions shown in the notebook were approximately 1024 × 512. Satellite images were approximately 512 × 512 before resizing.

## 4. Geographic metadata and spatial inputs

The source geographic records contained unique IDs, capture timestamps, compass angles, creator IDs, panorama flags, sequence IDs, longitude, and latitude. The project uses a five-feature geographic vector for the three-branch models:

1. Latitude
2. Longitude
3. Compass-angle sine
4. Compass-angle cosine
5. Panorama flag

Longitude/latitude were originally in EPSG:4326. The spatial-analysis outputs projected them to EPSG:32617 (UTM zone 17N) for distance-based methods. The observed geographic bounds were approximately longitude −82.197829 to −81.829535 and latitude 26.4235035 to 26.728957.

The three-branch geographic encoder reported layers 5→64→128→128, with BatchNorm, ReLU, and 0.2 dropout in the first two blocks. Missing values were reported as zero in the processed fit and test features. The user reported that sequence splits had no overlap. The notebook output states normalization was completed; check the notebook implementation if documenting whether the fitted scaler was restricted to the fit partition.

## 5. Experiment setup

- **Framework:** PyTorch with Torchvision; OpenCLIP was used for the RemoteCLIP run.
- **Runtime used for most model training:** Google Colab with a Tesla T4 GPU and CUDA.
- **Typical image training settings reported:** 10 epochs, learning rate 0.0001, batch size 16 for separate image models.
- **Separate image-model batches:** 206 fit batches and 53 test batches.
- **Fusion batches:** 411 fit batches and 105 test batches, generally using a batch size of 8.
- **Class count:** 3.
- **Main metrics:** Accuracy, macro precision, macro recall, and Macro-F1; confusion matrices and per-class precision/recall/F1 were also reported.
- **Comparison split:** The 838-example test set with class supports Minor 238, Moderate 296, Severe 304.

The results below are the outputs supplied during the experiments. They compare the reported runs on the same named test partition, but they do not isolate architecture alone: initialization, optimization, fusion configuration, and notebook execution can differ by run. Treat small metric differences accordingly.

## 6. Model results

All metrics are shown as percentages. Macro-F1 is the unweighted average of per-class F1 scores.

### 6.1 Consolidated comparison of all reported runs

| Rank by reported Macro-F1 | Backbone | Model/run | Accuracy | Precision | Recall | Macro-F1 |
|---:|---|---|---:|---:|---:|---:|
| 1 | Swin-Tiny | Street Swin-Tiny + CLAHE | 76.13 | 75.95 | 75.84 | 75.88 |
| 2 | Swin-Tiny | Adaptive GeoFusion Swin-Tiny | 73.75 | 74.06 | 73.45 | 73.70 |
| 3 | Swin-Tiny | Three-Branch GeoFusion Swin-Tiny | 72.67 | 73.61 | 72.48 | 72.87 |
| 4 | Swin-Tiny | Cross-Modal GeoFusion Swin-Tiny | 72.67 | 73.44 | 72.44 | 72.80 |
| 5 | EfficientNet-B2 | Street EfficientNet-B2 + CLAHE | 70.88 | 70.70 | 70.65 | 70.66 |
| 6 | EfficientNet-B2 | Adaptive GeoFusion EfficientNet-B2 | 70.88 | 70.99 | 70.51 | 70.65 |
| 7 | DenseNet-121 | Adaptive GeoFusion DenseNet-121 | 71.24 | 70.65 | 71.03 | 70.59 |
| 8 | EfficientNet-B2 | Three-Branch GeoFusion EfficientNet-B2 | 70.88 | 71.23 | 70.24 | 70.55 |
| 9 | ResNeXt-50 32×4d | Street ResNeXt-50 32×4d + CLAHE | 70.05 | 71.45 | 69.79 | 70.25 |
| 10 | ResNet-101 | Three-Branch GeoFusion ResNet-101 | 70.29 | 69.60 | 69.92 | 69.62 |
| 11 | ResNet-101 | Adaptive GeoFusion ResNet-101 | 70.29 | 69.49 | 69.94 | 69.57 |
| 12 | ResNeXt-50 32×4d | Three-Branch GeoFusion ResNeXt-50 32×4d | 69.93 | 69.71 | 69.26 | 69.38 |
| 13 | EfficientNet-B2 | Cross-Modal GeoFusion EfficientNet-B2 | 69.33 | 69.54 | 69.05 | 69.23 |
| 14 | DenseNet-121 | Cross-Modal GeoFusion DenseNet-121 | 70.17 | 70.02 | 69.84 | 69.12 |
| 15 | ResNet-101 | Street ResNet-101 + CLAHE | 69.21 | 69.39 | 68.42 | 68.39 |
| 16 | ResNeXt-50 32×4d | Cross-Modal GeoFusion ResNeXt-50 32×4d | 68.74 | 68.85 | 68.05 | 68.21 |
| 17 | DenseNet-121 | Street DenseNet-121 + CLAHE | 69.21 | 69.57 | 68.77 | 68.14 |
| 18 | ResNet-101 | Cross-Modal GeoFusion ResNet-101 | 68.38 | 68.18 | 67.77 | 67.69 |
| 19 | DenseNet-121 | Three-Branch GeoFusion DenseNet-121 | 68.50 | 68.13 | 68.75 | 66.44 |
| 20 | ResNeXt-50 32×4d | Adaptive GeoFusion ResNeXt-50 32×4d | 65.27 | 66.00 | 64.67 | 64.96 |
| 21 | RemoteCLIP RN50 | Three-Branch GeoFusion RemoteCLIP RN50 | 63.01 | 69.08 | 62.82 | 63.65 |
| 22 | RemoteCLIP RN50 | Cross-Modal GeoFusion RemoteCLIP RN50 | 62.65 | 64.32 | 63.44 | 63.42 |
| 23 | RemoteCLIP RN50 | Adaptive GeoFusion RemoteCLIP RN50 | 62.05 | 65.43 | 61.92 | 62.77 |
| 24 | DenseNet-121 | Satellite DenseNet-121 + CLAHE | 58.59 | 58.50 | 58.29 | 58.32 |
| 25 | ResNeXt-50 32×4d | Satellite ResNeXt-50 32×4d + CLAHE | 57.88 | 57.70 | 58.02 | 57.53 |
| 26 | EfficientNet-B2 | Satellite EfficientNet-B2 + CLAHE | 57.28 | 57.88 | 57.14 | 57.25 |
| 27 | Swin-Tiny | Satellite Swin-Tiny + CLAHE | 55.37 | 57.09 | 55.52 | 55.84 |
| 28 | ResNet-101 | Satellite ResNet-101 + CLAHE | 53.34 | 56.10 | 53.73 | 54.29 |
| 29 | RemoteCLIP RN50 | Satellite RemoteCLIP RN50 + CLAHE | 56.21 | 56.86 | 56.28 | 54.18 |
| 30 | RemoteCLIP RN50 | Street RemoteCLIP RN50 + CLAHE | 50.60 | 62.52 | 53.58 | 48.94 |

### 6.2 Baseline modality results

| Backbone | Street accuracy | Street Macro-F1 | Satellite accuracy | Satellite Macro-F1 |
|---|---:|---:|---:|---:|
| ResNet-101 | 69.21% | 68.39% | 53.34% | 54.29% |
| ResNeXt-50 32×4d | 70.05% | 70.25% | 57.88% | 57.53% |
| EfficientNet-B2 | 70.88% | 70.66% | 57.28% | 57.25% |
| Swin-Tiny | 76.13% | 75.88% | 55.37% | 55.84% |
| DenseNet-121 | 69.21% | 68.14% | 58.59% | 58.32% |
| RemoteCLIP RN50 | 50.60% | 48.94% | 56.21% | 54.18% |

### 6.3 Selected multimodal model

**Adaptive Swin-Tiny GeoFusion** was selected as the strongest reported multimodal model by Macro-F1 among the compared experiments:

- Accuracy: **73.75%**
- Macro precision: **74.06%**
- Macro recall: **73.45%**
- Macro-F1: **73.70%**
- Average learned modality reliability: **60.12% street / 39.88% satellite**
- Street and satellite Swin-Tiny feature tensors: `[batch, 768, 7, 7]`
- Adaptive model trainable parameters reported: 1,086,085

The separate street-only Swin-Tiny classifier had higher test accuracy (76.13%). Therefore, the adaptive Swin-Tiny is the best reported multimodal choice, while street-only Swin-Tiny is the top reported run if the requirement is accuracy regardless of modality.

### 6.4 Adaptive Swin-Tiny class-level results

| Actual class | Precision | Recall | F1-score | Test examples |
|---|---:|---:|---:|---:|
| Minor Damage | 0.7489 | 0.7017 | 0.7245 | 238 |
| Moderate Damage | 0.6447 | 0.6926 | 0.6678 | 296 |
| Severe Damage | 0.8283 | 0.8092 | 0.8186 | 304 |
| **Macro average** | **0.7406** | **0.7345** | **0.7370** | **838** |

Confusion matrix, rows = actual class and columns = predicted class, in order Minor / Moderate / Severe:

```text
[[167,  62,   9],
 [ 49, 205,  42],
 [  7,  51, 246]]
```

Correct predictions: 618 of 838. Incorrect predictions: 220 of 838.

### 6.5 Other reported confusion matrices

Street ResNet-101:

```text
[[142,  77,  19],
 [ 44, 171,  81],
 [  5,  32, 267]]
```

Satellite ResNet-101:

```text
[[139,  73,  26],
 [ 56, 166,  74],
 [ 13, 149, 142]]
```

Adaptive ResNet-101 run reported in the original-recipe session:

```text
[[138,  89,  11],
 [ 58, 178,  60],
 [ 11,  41, 252]]
```

Adaptive ResNeXt-50 32×4d:

```text
[[134,  81,  23],
 [ 45, 209,  42],
 [ 30,  70, 204]]
```

Adaptive EfficientNet-B2:

```text
[[159,  71,   8],
 [ 49, 182,  65],
 [  6,  45, 253]]
```

Cross-modal Swin-Tiny:

```text
[[166,  63,   9],
 [ 48, 207,  41],
 [  6,  62, 236]]
```

## 7. Spatial analysis

Spatial analysis used georeferenced test predictions. It is an exploratory analysis of model outputs and should not be presented as an independently verified damage inventory.

### 7.1 Adaptive Swin-Tiny predictions

- Georeferenced test prediction records: 838.
- Predicted class distribution: Minor 220, Moderate 321, Severe 297 (counts reported across outputs; the held-out actual class counts remain 238 / 296 / 304).
- Coordinate conversion: EPSG:4326 to EPSG:32617.
- Predicted Severe Damage points: 297.
- DBSCAN: 7 clusters and 12 noise/isolated points.
- KDE surface: 200 × 200 grid.
- Getis-Ord Gi* category counts pasted later: 166 Hotspot (99%), 71 Hotspot (95%), 179 Coldspot (99%), 67 Coldspot (95%), and 355 Not Significant. These categories sum to 838, with 483 categorized as significant.
- A separate notebook output stated that significant locations decreased from 528 before correction to 429 after FDR correction. Because 528 conflicts with the later category counts (483 significant), verify which notebook cell/checkpoint generated each total before reporting the pre-correction count.
- Region statistics CSV was generated with 1 km grid regions and severe-damage ratios/priority categories.
- Dashboard summary listed 57 summarized regions.

### 7.2 Other spatial outputs

Reported DBSCAN runs on predicted severe locations:

| Model/run | Severe points | Clusters | Noise points |
|---|---:|---:|---:|
| ResNet-101 spatial run | 354 | 7 | 24 |
| ResNeXt-50 32×4d | 338 | 8 | 20 |
| EfficientNet-B2 | 319 | 8 | 15 |
| Swin-Tiny cross-modal | 286 | 9 | 7 |
| Swin-Tiny adaptive | 297 | 7 | 12 |

The output package also included KDE hotspot maps, FDR-corrected Getis-Ord maps, projected coordinates, cluster GeoJSON, region-level CSV, and interactive HTML maps. OpenStreetMap tile access initially displayed a blocked/access-policy notice in the notebook; an alternate Esri-based basemap and an explanatory damage-class legend were then shown. A later marker/legend repositioning attempt still had a layout overlap, so verify the final HTML map before presenting it.

### 7.3 Adaptive Swin-Tiny files reported in Drive

Folder: `/content/drive/MyDrive/GeoFusion_DamageNet/SwinTiny/`

- `swin_tiny_adaptive_test_predictions.csv`
- `swin_tiny_adaptive_georeferenced_predictions.csv`
- `swin_tiny_adaptive_spatial_results.csv`
- `swin_tiny_adaptive_spatial_results.geojson`
- `swin_tiny_adaptive_severe_damage_clusters.geojson`
- `swin_tiny_adaptive_region_statistics.csv`
- `swin_tiny_adaptive_fdr_hotspots.png`
- Interactive map and final dashboard outputs (exact filenames were shown in Colab output; confirm folder if needed).

## 8. Local demonstration application

The user requested a web UI for demonstrating the project with these functions:

1. Register, sign in, and sign out.
2. Validate user input and uploaded files.
3. Store user login/account information locally.
4. Provide a user/account dashboard.
5. Upload a street-level and a satellite image.
6. Apply CLAHE automatically to the uploaded pair.
7. Run live prediction using the adaptive Swin-Tiny GeoFusion checkpoint.
8. Display predicted damage class, class scores, and modality reliability weights.
9. Show related spatial/map results when geographic coordinates are available.
10. Store and show the signed-in user's prediction history.

The homepage title requested is **Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images**. The latitude/longitude entry fields were explicitly removed at the user's request. Consequently, an arbitrary live upload has no map location unless its coordinates can be obtained from known dataset metadata or another source.

The project was described as a local Flask/SQLite demonstration. Passwords were reported as hashed using scrypt. Uploaded file validation, per-user prediction history, local checkpoint loading, and local map/results displays were part of the app implementation. Treat it as a classroom/local demo, not as a deployed or security-audited service.

## 9. Software/model implementation notes

- ResNet-101 used 2,048-channel feature maps of shape `[batch, 2048, 7, 7]`.
- ResNeXt-50 32×4d also emitted 2,048 channels with 7×7 spatial maps.
- EfficientNet-B2 emitted 1,408 channels with 7×7 maps.
- DenseNet-121 emitted 1,024 channels with 7×7 maps.
- Swin-Tiny emitted 768 channels with 7×7 maps.
- RemoteCLIP RN50 image embeddings were 1,024-dimensional; the modified visual feature path used 2,048 channels for fusion.
- Fusion output shape was three class logits; adaptive and three-branch outputs also returned two modality reliability weights summing to one.
- The geospatial branch used 5 input features; adaptive/reliability weights combined the street and satellite image evidence.
- All separate image backbones used pretrained model weights where reported. RemoteCLIP initialization showed an OpenCLIP “No pretrained weights loaded” warning before the explicit RemoteCLIP state-dict load, which later reported all checkpoint keys matched. Preserve that distinction in any technical write-up.

## 10. Training/evaluation cautions and interpretation

- Fit accuracy approaching 100% for some fusion runs is training-set performance, not test accuracy. Several runs showed extremely low fit loss; use only held-out test results for the headline evaluation.
- The Adaptive Swin-Tiny test Macro-F1 (73.70%) is slightly below the Street Swin-Tiny test Macro-F1 (75.88%). Fusion should therefore be described as the best reported paired-image model, not as outperforming the best single modality.
- Satellite-only performance is lower than street-only performance across these reported runs; it can still contribute complementary evidence in some fused samples.
- Adaptive modality weights vary by sample. They are learned weights, not a causal explanation of which image truly contains the damage.
- Softmax scores close to 100% are not calibrated probabilities and can be confidently wrong.
- A PyTorch DataLoader worker cleanup warning (`can only test a child process`) appeared intermittently after batches/epochs in Colab. The displayed training/evaluation completed in those cases; the warning itself was a worker shutdown issue, not a reported model metric.
- The dataset has one disaster/event region. Results do not prove generalization to other hurricanes, cities, image sources, or geographic areas.
- Check the notebooks for exact optimizer settings, freezing/unfreezing, checkpoint-selection choices, and whether every model run used precisely the same recipe before making architecture-only claims.
- The consolidated comparison includes some test metrics and model runs from separate experiment notebooks. Use the saved original notebook outputs/checkpoints when preparing a formal final results table.

## 11. Project/report status

- The model experiments were carried through image-only baselines, cross-modal fusion, adaptive reliability fusion, and three-branch geographic fusion for the tested backbones.
- Prediction examples, confusion matrices, reliability-weight distributions, georeferenced predictions, DBSCAN/KDE/Getis-Ord analyses, region summaries, and an adaptive Swin-Tiny dashboard were generated.
- The all-backbone comparison was saved in Colab as `/content/drive/MyDrive/GeoFusion_DamageNet/all_backbones_model_comparison.csv`.
- The report draft was created using both supplied report PDFs for formatting guidance.
- The report currently uses Pavan G as guide, Dr. Ananth G S as HOD, Dr. Nagendra Parashar as Principal, and academic year 2026-2027. Confirm these details and required signature/certificate format before final submission.
- The report should be checked against department-specific formatting requirements, guide-approved references, and the final notebook files before submission.

## 12. Short project summary

This project evaluates deep-learning models for three-class disaster damage classification from matched street-level and satellite images in CVIAN. It uses sequence-separated training and test sets, CLAHE image enhancement, ImageNet normalization, and a comparison of ResNet, ResNeXt, EfficientNet, DenseNet, Swin-Tiny, and RemoteCLIP-based models. The best reported multimodal configuration is Adaptive Swin-Tiny GeoFusion at 73.75% test accuracy and 73.70% Macro-F1. A street-only Swin-Tiny baseline scores 76.13% accuracy and 75.88% Macro-F1. The project further creates prediction-based spatial summaries and a local demonstration application for paired image upload and inference.

## 13. Detailed per-backbone results from the shared notebook outputs

This section records the per-class results that were pasted or visible in the shared conversation. Where a run's class-level report was not shared, this file does not invent it.

### 13.1 ResNet-101

**Early validation-split experiment:** This run split the 4,121 pairs into 2,899 fit, 384 validation, and 838 test examples. The user later moved to the original-recipe split (3,283 fit / 838 test) for a fairer comparison. The early run produced the following test reports:

- Street ResNet-101: accuracy 68.62%, macro precision 67.95%, macro recall 68.48%, Macro-F1 68.14%.
- Street class scores: Minor P/R/F1 0.63/0.68/0.66; Moderate 0.60/0.55/0.57; Severe 0.81/0.82/0.81.
- Street confusion matrix: `[[163,70,5],[79,162,55],[15,39,250]]`.
- Satellite ResNet-101: accuracy 54.77%, macro precision 55.63%, macro recall 55.27%, Macro-F1 55.42%.
- Satellite class scores: Minor 0.63/0.63/0.63; Moderate 0.44/0.47/0.45; Severe 0.60/0.57/0.58.
- Satellite confusion matrix: `[[149,57,32],[75,138,83],[12,120,172]]`.
- Early cross-modal fusion: accuracy 65.39%, macro precision 64.34%, macro recall 64.73%, Macro-F1 64.02%. Class scores: Minor 0.65/0.58/0.62; Moderate 0.57/0.47/0.52; Severe 0.71/0.88/0.79. Matrix: `[[139,82,17],[64,140,92],[11,24,269]]`.
- An early adaptive run reported accuracy 67.78%, macro precision 67.19%, macro recall 67.11%, Macro-F1 67.11%. Class scores: Minor 0.64/0.60/0.62; Moderate 0.58/0.58/0.58; Severe 0.80/0.84/0.82. Matrix: `[[142,90,6],[66,172,58],[14,36,254]]`.
- Early adaptive checkpoint: `resnet101_adaptive_fusion_step18.pth`; validation Macro-F1 was 0.7109 in the later original-recipe session. Another resumed adaptive run restored a checkpoint with validation Macro-F1 0.7211. These are validation values and are distinct from test values.

**Original-recipe comparison run:** The final consolidated comparison included Street 69.21% / Macro-F1 68.39%; Satellite 53.34% / 54.29%; Cross-Modal GeoFusion 68.38% / 67.69%; Adaptive GeoFusion 70.29% / 69.57%; Three-Branch GeoFusion 70.29% / 69.62% (Accuracy / Macro-F1). The three-branch per-class report was Minor 0.69/0.67/0.68, Moderate 0.63/0.57/0.60, Severe 0.77/0.86/0.81, with matrix `[[159,65,14],[65,168,63],[7,35,262]]`.

The conversation contains more than one ResNet-101 adaptive result (the earlier 67.78% accuracy run and the later consolidated 70.29% row). Keep these as separate runs unless the exact selected checkpoint and notebook cell confirm they are the same experiment.

### 13.2 ResNeXt-50 32×4d

- Street baseline: accuracy 70.05%, macro precision 71.45%, macro recall 69.79%, Macro-F1 70.25%.
- Street classes: Minor 0.71/0.66/0.68; Moderate 0.59/0.71/0.64; Severe 0.85/0.72/0.78.
- Street matrix: `[[158,70,10],[58,209,29],[8,76,220]]`.
- Satellite baseline: accuracy 57.88%, macro precision 57.70%, macro recall 58.02%, Macro-F1 57.53%.
- Satellite classes: Minor 0.62/0.62/0.62; Moderate 0.53/0.43/0.47; Severe 0.59/0.70/0.64.
- Satellite matrix: `[[147,45,46],[68,126,102],[24,68,212]]`.
- Cross-modal GeoFusion: accuracy 68.74%, macro precision 68.85%, macro recall 68.05%, Macro-F1 68.21%. Per-class: Minor 0.71/0.60/0.65; Moderate 0.62/0.62/0.62; Severe 0.73/0.82/0.77.
- Adaptive GeoFusion: accuracy 65.27%, macro precision 66.00%, macro recall 64.67%, Macro-F1 64.96%. Per-class: Minor 0.64/0.56/0.60; Moderate 0.58/0.71/0.64; Severe 0.76/0.67/0.71. Matrix: `[[134,81,23],[45,209,42],[30,70,204]]`.
- Three-Branch GeoFusion: accuracy 69.93%, macro precision 69.71%, macro recall 69.26%, Macro-F1 69.38%. Per-class: Minor 0.69/0.61/0.65; Moderate 0.62/0.64/0.63; Severe 0.78/0.82/0.80.
- Adaptive test weights averaged 0.3746 street and 0.6254 satellite in the displayed adaptive run. Three-branch test weights averaged 0.2605 street and 0.7395 satellite.
- Reported feature shape: `[batch,2048,7,7]`. Reported three-branch trainable parameters: 1,964,424.

### 13.3 EfficientNet-B2

- Street baseline: accuracy 70.88%, macro precision 70.70%, macro recall 70.65%, Macro-F1 70.66%. Per-class: Minor 0.71/0.69/0.70; Moderate 0.62/0.61/0.62; Severe 0.79/0.82/0.80. Matrix: `[[164,64,10],[58,181,57],[8,47,249]]`.
- Satellite baseline: accuracy 57.28%, macro precision 57.88%, macro recall 57.14%, Macro-F1 57.25%. Per-class: Minor 0.66/0.57/0.61; Moderate 0.49/0.46/0.47; Severe 0.59/0.69/0.63. Matrix: `[[135,67,36],[50,136,110],[20,75,209]]`.
- Cross-Modal GeoFusion: accuracy 69.33%, macro precision 69.54%, macro recall 69.05%, Macro-F1 69.23%. Per-class: Minor 0.73/0.66/0.69; Moderate 0.60/0.61/0.61; Severe 0.76/0.79/0.77. Matrix: `[[158,65,15],[51,182,63],[8,55,241]]`.
- Adaptive GeoFusion: accuracy 70.88%, macro precision 70.99%, macro recall 70.51%, Macro-F1 70.65%. Per-class: Minor 0.74/0.67/0.70; Moderate 0.61/0.61/0.61; Severe 0.78/0.83/0.80. Matrix: `[[159,71,8],[49,182,65],[6,45,253]]`.
- Three-Branch GeoFusion: accuracy 70.88%, macro precision 71.23%, macro recall 70.24%, Macro-F1 70.55%. Per-class: Minor 0.73/0.63/0.68; Moderate 0.61/0.66/0.63; Severe 0.79/0.82/0.81.
- Reported feature shape: `[batch,1408,7,7]`. Adaptive average weights shown: approximately 0.0197 street / 0.9803 satellite. Three-branch trainable parameters: 1,636,744.

### 13.4 Swin-Tiny

- Street baseline: accuracy 76.13%, macro precision 75.95%, macro recall 75.84%, Macro-F1 75.88% (the full class report was not pasted as text in the available conversation).
- Satellite baseline: accuracy 55.37%, macro precision 57.09%, macro recall 55.52%, Macro-F1 55.84% (the full class report was not pasted as text in the available conversation).
- Cross-Modal GeoFusion: accuracy 72.67%, macro precision 73.44%, macro recall 72.44%, Macro-F1 72.80%. Per-class: Minor 0.75/0.70/0.72; Moderate 0.62/0.70/0.66; Severe 0.83/0.78/0.80. Matrix: `[[166,63,9],[48,207,41],[6,62,236]]`.
- Adaptive GeoFusion: accuracy 73.75%, macro precision 74.06%, macro recall 73.45%, Macro-F1 73.70%. Per-class and matrix are in Section 6.4.
- Three-Branch GeoFusion: accuracy 72.67%, macro precision 73.61%, macro recall 72.48%, Macro-F1 72.87%. Per-class: Minor 0.76/0.70/0.73; Moderate 0.62/0.71/0.66; Severe 0.82/0.76/0.79. Matrix visible in the supplied plot: `[[166,63,9],[48,207,41],[6,62,236]]`.
- Street and satellite feature maps: `[batch,768,7,7]`.
- Adaptive model reported trainable parameters: 1,086,085; three-branch model: 1,309,064.
- Adaptive mean weights: 0.6012 street / 0.3988 satellite. Per-sample weights varied substantially; some test examples put almost all weight on one modality.
- Adaptive predicted-test CSV contained 838 rows. Sample image `1000505234720283` was Minor Damage, predicted Minor Damage, confidence ~0.999990, weights approximately 0.621407 street / 0.378593 satellite. Other sample rows showed some Minor Damage examples predicted Moderate Damage with near-1 softmax scores.

### 13.5 DenseNet-121

- Street baseline: accuracy 69.21%, macro precision 69.57%, macro recall 68.77%, Macro-F1 68.14%. Per-class: Minor 0.76/0.66/0.70; Moderate 0.64/0.49/0.56; Severe 0.69/0.92/0.78.
- Satellite baseline: accuracy 58.59%, macro precision 58.50%, macro recall 58.29%, Macro-F1 58.32%. Per-class: Minor 0.61/0.55/0.58; Moderate 0.51/0.50/0.51; Severe 0.64/0.69/0.66.
- Cross-Modal GeoFusion: accuracy 70.17%, macro precision 70.02%, macro recall 69.84%, Macro-F1 69.12%. Per-class: Minor 0.72/0.68/0.70; Moderate 0.67/0.51/0.58; Severe 0.71/0.91/0.80.
- Adaptive GeoFusion: accuracy 71.24%, macro precision 70.65%, macro recall 71.03%, Macro-F1 70.59%. Per-class: Minor 0.70/0.70/0.70; Moderate 0.66/0.56/0.60; Severe 0.76/0.87/0.81.
- Three-Branch GeoFusion: accuracy 68.50%, macro precision 68.13%, macro recall 68.75%, Macro-F1 66.44%. Per-class: Minor 0.64/0.76/0.69; Moderate 0.69/0.39/0.49; Severe 0.71/0.92/0.80. Matrix: `[[159,65,14],[65,168,63],[7,35,262]]`.
- The user restored the three-branch model after Colab runtime reconnect. Restored encoder feature maps were `[batch,1024,7,7]`; three-branch model trainable parameters reported 1,440,136. The adaptive model trainable parameters reported 1,217,157.

### 13.6 RemoteCLIP RN50

- Street baseline: accuracy 50.60%, macro precision 62.52%, macro recall 53.58%, Macro-F1 48.94%.
- Satellite baseline: accuracy 56.21%, macro precision 56.86%, macro recall 56.28%, Macro-F1 54.18%.
- Cross-Modal GeoFusion: accuracy 62.65%, macro precision 64.32%, macro recall 63.44%, Macro-F1 63.42%. Per-class: Minor 0.70/0.74/0.72; Moderate 0.51/0.59/0.55; Severe 0.73/0.57/0.64.
- Adaptive GeoFusion: accuracy 62.05%, macro precision 65.43%, macro recall 61.92%, Macro-F1 62.77%. Per-class: Minor 0.74/0.60/0.66; Moderate 0.50/0.67/0.57; Severe 0.73/0.59/0.65. Matrix: `[[142,82,14],[44,198,54],[6,118,180]]`.
- Three-Branch GeoFusion: accuracy 63.01%, macro precision 69.08%, macro recall 62.82%, Macro-F1 63.65%. Per-class: Minor 0.77/0.59/0.67; Moderate 0.50/0.77/0.60; Severe 0.80/0.53/0.64.
- Adaptive average weights in the reported test run: 0.3746 street / 0.6254 satellite. Three-branch average weights: 0.2605 street / 0.7395 satellite.
- RemoteCLIP-RN50 image embedding test shape: `[2,1024]`; modified visual feature path shape: `[batch,2048,7,7]`.
- The checkpoint was retrieved as `RemoteCLIP-RN50.pt`; a later load reported all keys matched. Earlier attempts gave serialization errors when trying to load an incomplete/wrong file, and the user rebuilt the model/encoders and continued.

## 14. Reported training traces and checkpoint details

The user shared 10-epoch training logs for multiple runs. Full per-epoch histories are saved in the per-model CSVs when listed below; this file keeps only notable endpoints because not every pasted output is represented in tabular form.

- Original-recipe ResNet-101 separate image runs used 10 epochs, learning rate 0.0001, batch size 16 and 206 fit batches. Street fit accuracy rose to 98.54% by epoch 10; satellite fit accuracy rose to 96.59% by epoch 10. The final street checkpoint was `street_resnet101_clahe.pth` under `ResNet101_OriginalRecipe`.
- ResNet-101 early validation split used 2,899 fit / 384 validation / 838 test, with 363 fit batches and batch size 8 for paired training; the best street validation Macro-F1 was 0.6968. The later original-recipe split used 3,283 fit / 838 test.
- ResNeXt-50 32×4d separate models trained 10 epochs; the street training log ended at 97.01% fit accuracy. Batch size 16, fit batches 206.
- EfficientNet-B2 separate model and fusion/adaptive/three-branch runs used the 3,283/838 split; encoders reported 1,408 feature channels.
- Swin-Tiny fusion log showed near-perfect training accuracy (99.2% to 100% during the displayed epochs) and near-zero fit loss, while held-out test accuracy was 72.67%; this gap reinforces that fit accuracy is not the model's generalization result.
- DenseNet-121 fusion training log displayed 100% fit accuracy and near-zero loss over the run; held-out cross-modal accuracy was 70.17%.
- RemoteCLIP street fit accuracy rose from 55.77% in epoch 1 to 79.53% by epoch 10 in the displayed run. Adaptive RemoteCLIP fit accuracy rose to 97.69% by epoch 10.
- Adaptive Swin-Tiny checkpoint name: `swin_tiny_adaptive_reliability.pth`; adaptive history: `swin_tiny_adaptive_training_history.csv`.
- Training checkpoints use `.pth`; training histories/comparisons/predictions are CSV; reports/plots are PNG; interactive maps are HTML; spatial vector outputs are GeoJSON.

### 14.1 Per-model Drive folders and reported key files

- **ResNet-101:** `/content/drive/MyDrive/GeoFusion_DamageNet/ResNet101/` and `/content/drive/MyDrive/GeoFusion_DamageNet/ResNet101_OriginalRecipe/`; baseline, cross-modal, adaptive, georeferenced prediction, map, and final comparison outputs were saved across these folders. One final path is `/content/drive/MyDrive/GeoFusion_DamageNet/ResNet101_OriginalRecipe/resnet101_complete_experiment_comparison.csv` (the earlier aggregate script did not find a similarly named file in the older `ResNet101` folder).
- **ResNeXt-50 32×4d:** `/content/drive/MyDrive/GeoFusion_DamageNet/ResNeXt50_32x4d/`; examples include `street_resnext50_32x4d_clahe.pth`, `satellite_resnext50_32x4d_clahe.pth`, `resnext50_32x4d_cross_modal_fusion.pth`, `resnext50_32x4d_adaptive_reliability.pth`, and `resnext50_32x4d_model_comparison.csv` / complete experiment comparison.
- **EfficientNet-B2:** `/content/drive/MyDrive/GeoFusion_DamageNet/EfficientNetB2/`; examples include `efficientnet_b2_baseline_results.csv`, `efficientnet_b2_cross_modal_fusion.pth`, `efficientnet_b2_adaptive_reliability.pth`, `efficientnet_b2_model_comparison.csv`, `efficientnet_b2_complete_experiment_comparison.csv`, and `efficientnet_b2_georeferenced_damage_predictions.csv`.
- **Swin-Tiny:** `/content/drive/MyDrive/GeoFusion_DamageNet/SwinTiny/`; examples include `street_swin_tiny_clahe.pth`, `satellite_swin_tiny_clahe.pth`, `swin_tiny_cross_modal_fusion.pth`, `swin_tiny_adaptive_reliability.pth`, `swin_tiny_adaptive_test_predictions.csv`, `swin_tiny_adaptive_spatial_results.geojson`, and `swin_tiny_adaptive_region_statistics.csv`.
- **RemoteCLIP:** `/content/drive/MyDrive/GeoFusion_DamageNet/RemoteCLIP/`; examples include `street_remoteclip_rn50_clahe.pth`, `satellite_remoteclip_rn50_clahe.pth`, `remoteclip_rn50_cross_modal_fusion.pth`, `remoteclip_rn50_adaptive_reliability.pth`, `remoteclip_rn50_fusion_training_history.csv`, and `remoteclip_rn50_model_comparison.csv`.
- **DenseNet-121:** `/content/drive/MyDrive/GeoFusion_DamageNet/DenseNet121/`; examples include `street_densenet121_clahe.pth`, `satellite_densenet121_clahe.pth`, `densenet121_cross_modal_fusion.pth`, `densenet121_adaptive_reliability.pth`, `densenet121_model_comparison.csv`, and `densenet121_complete_experiment_comparison.csv`.
- **All backbones:** `/content/drive/MyDrive/GeoFusion_DamageNet/all_backbones_model_comparison.csv`.

The Colab paths above are paths printed by the user's notebooks; they are not local paths on this Windows computer. The local generated report is `output/pdf/DARSHAN_N_GeoFusion_Project_Report_2026-2027.pdf` in the current project workspace.

## 15. Prediction behavior/examples

- The adaptive Swin-Tiny prediction sample `1000505234720283` was correctly classified as Minor Damage, with reported confidence about 100% and weights near 0.6214 street / 0.3786 satellite.
- Multiple other Minor Damage samples were predicted as Moderate Damage with displayed softmax scores near 100%; this demonstrates why confidence scores must not be described as calibrated certainty.
- One EfficientNet-B2 GeoFusion example for ID `1000505234720283` was actually Minor Damage but predicted Moderate Damage, with Moderate score 99.97% in the presented screenshot.
- A ResNeXt-50 32×4d GeoFusion sample with ID `1000505234720283` was shown correctly predicted Minor Damage, confidence 100% in the plotted display.
- Prediction galleries were produced for ResNet-101, ResNeXt-50 32×4d, EfficientNet-B2, and Swin-Tiny. The visual galleries show correct and incorrect examples; they are illustrations, not additional independent test samples.
- Grad-CAM visualizations were produced for street and satellite inputs on adaptive Swin-Tiny. The heatmaps are qualitative attention/activation explanations and do not constitute verified damage localization.

## 16. Notebook/project workflow, in order

1. Mount Google Drive and create a per-model results folder.
2. Check whether the CVIAN dataset is present; download and extract the archive if the Colab runtime is fresh.
3. Find street, satellite, position, and GeoJSON paths and inspect class folders/counts.
4. Match paired images by ID, join geographic metadata, and check duplicates, missing records, and label conflicts.
5. Split by sequence into fit and test, verify zero sequence overlap, and save split CSVs.
6. Create CLAHE image datasets and DataLoaders; verify shapes and counts.
7. Configure device, batch size, epochs, optimizer settings, and model-specific checkpoint names.
8. Train the street-only and satellite-only classifiers; save checkpoints.
9. Evaluate the separate classifiers on the held-out test partition; save metrics/reports/confusion matrices.
10. Restore both trained image encoders and verify their feature shapes.
11. Build and train cross-modal fusion, evaluate test predictions, save checkpoint/history.
12. Build and train adaptive reliability fusion, evaluate predictions and weights, save checkpoint/history.
13. Build and train three-branch GeoFusion using the 5 geographic features, evaluate, and save outputs.
14. Compare all runs by Accuracy/Macro-F1 and select the intended model; distinguish best multimodal from best single-modality model.
15. Generate example predictions, probability displays, and Grad-CAM galleries.
16. Join test predictions to coordinates, project coordinates, run DBSCAN/KDE/Getis-Ord and FDR analysis, then export CSV/GeoJSON/plots/maps.
17. Assemble dashboard and comparison outputs and verify the saved files in Drive.
18. Load the selected checkpoint in the local demonstration app and validate sign-in, upload, preprocessing, prediction, and history flow.

## 17. Known errors, resolutions, and open checks

- **Colab runtime reconnection:** Variables such as `adaptive_model`, `street_encoder`, `fusion_loaders`, `FEATURE_CHANNELS`, and `geo_fusion_model_densenet` disappeared after runtime resets. The user restored checkpoints and rebuilt data/model variables before resuming. A saved `.pth` checkpoint remains in Drive, but Python variables do not persist across runtime resets.
- **RemoteCLIP download/load:** Initial checkpoint load attempts raised `IndexError` / `UnpicklingError`, likely because the fetched file was incomplete or the wrong path was used. A verified checkpoint loaded all state-dict keys after rebuilding the model. The warning about no weights in the initial `open_clip.create_model` call did not mean the subsequently loaded explicit checkpoint was random.
- **Missing Python imports:** Several cells failed because `tqdm`, `copy`, or `numpy as np` had not been imported in the current runtime. Rerun/import the needed dependency cell after resetting runtime.
- **DataLoader worker cleanup messages:** Intermittent destructor/child-process assertion warnings appeared during completed epochs/evaluations. The user-provided logs still showed epoch completion and metrics. They are runtime cleanup warnings and should not be confused with training metric failures.
- **Stale variables after notebook reruns:** Rerunning a model-building cell after a runtime reset requires its upstream classes, encoders, data loaders, and constants to exist again. Re-execution of a class definition alone does not restore variables.
- **Mapping tiles:** CartoDB/OpenStreetMap tiles emitted policy/access warnings. The user switched to an Esri-based map; a separate legend positioning attempt still overlapped map controls in a screenshot. Review the saved HTML before a live presentation.
- **Getis-Ord counts:** Later category counts total 838 and imply 483 significant locations, while another printed output stated 528 significant before FDR. Reconcile from the exact dataframe before finalizing report text.
- **ResNet-101 adaptive result:** The conversation contains early and later adaptive test results. Confirm the selected checkpoint/result row before treating one value as the sole result.
- **Model comparison CSV naming:** Some folders contain `model_comparison`, others `complete_experiment_comparison`; the older ResNet101 folder lacked the exact filename searched by one aggregate cell. Use the actual file inventory and preserve per-model copies.
- **Metadata still to confirm:** Guide's full official name and title/designation; whether 2026-2027 is the intended academic year; whether Dr. Ananth G S and Dr. Nagendra Parashar remain the correct HOD/Principal for the submission year; and the institute's required certificate/signature format.

## 18. Project deliverables

1. Matched CVIAN dataset pair table and saved fit/test splits.
2. Single-modality checkpoints and test evaluations for each backbone.
3. Cross-modal, adaptive, and three-branch GeoFusion checkpoints/evaluations where trained.
4. Per-backbone comparison CSVs and the all-backbone comparison CSV.
5. Test prediction CSVs, georeferenced prediction CSV/GeoJSON, and sample prediction figures.
6. Confusion matrices, training-history plots, modality-weight plots, and Grad-CAM figures.
7. DBSCAN cluster outputs, KDE surfaces, Getis-Ord/FDR maps, regional statistics, and interactive spatial maps.
8. Local Flask/SQLite demonstration app for paired-image inference.
9. Project report PDF and this consolidated project-details file.

## 19. Final project description for reuse

**Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images** is a project for classifying Minor, Moderate, and Severe Damage from matched street-level and satellite imagery. It uses 4,121 CVIAN image pairs, CLAHE enhancement, 224 × 224 ImageNet-normalized inputs, and a sequence-separated fit/test partition of 3,283/838 examples. Experiments compare ResNet-101, ResNeXt-50 32×4d, EfficientNet-B2, DenseNet-121, Swin-Tiny, and RemoteCLIP RN50 across street-only, satellite-only, cross-modal, adaptive, and geographic-fusion configurations. Adaptive Swin-Tiny GeoFusion is the best reported multimodal run (73.75% test accuracy, 73.70% Macro-F1), while street-only Swin-Tiny is the highest-scoring single modality (76.13% accuracy, 75.88% Macro-F1). The project also generates georeferenced prediction analyses and a local web demonstration for paired uploads and live classification.

## 20. From-scratch explanation of the problem

### 20.1 What is being predicted?

For each location, the input is a pair of images:

- `x_street`: a street-level panorama showing the road and surroundings.
- `x_satellite`: an overhead satellite view of the corresponding location.

The target is one class label `y` from `{0,1,2}`:

- `0`: Minor Damage
- `1`: Moderate Damage
- `2`: Severe Damage

The project is a **three-class image classification** problem. The model predicts one label for an image pair; it does not detect individual objects, draw damage polygons, estimate a dollar value, or prove structural safety.

### 20.2 Why use two image views?

Street-level imagery can show facades, debris, trees, roads, and street-side context. Satellite imagery can show a broader overhead view of roofs, blocks, roads, and surrounding land. A fused classifier can, in principle, use evidence from both. The experiments measure whether the paired view helps on this CVIAN test split; the reported results do not establish that fusion always improves performance.

### 20.3 What “GeoFusion” means in this project

The project uses the GeoFusion name for the paired-image classification workflow and its fusion variants. Three image-model configurations were compared:

1. **Single modality:** one backbone receives street images only or satellite images only.
2. **Cross-modal fusion:** separate encoders produce street and satellite representations that are combined by trainable fusion/classification layers.
3. **Adaptive reliability fusion:** the model also predicts two per-example modality weights, one for street and one for satellite. Their sum is 1.

The **three-branch** variant additionally receives a 5-value geographic vector (latitude, longitude, compass sine/cosine, panorama flag) through a geospatial encoder. The logged modality-weight output is still size 2 because those weights refer to the two image modalities; the geographic representation is separately encoded and enters the combined model.

## 21. Detailed data preparation, from archive to examples

### Step 1: Extract the archive and identify the folder layout

The archive was downloaded into the Colab runtime and extracted. Runtime paths varied after reconnects, so the notebook searched for the actual root rather than assuming a fixed parent folder. The resolved dataset root contained:

```text
CVIAN/
  00_SVI/
    0_MinorDamage/
    1_ModerateDamage/
    2_SevereDamage/
  01_Satellite/
    0_MinorDamage/
    1_ModerateDamage/
    2_SevereDamage/
  02_Position/
    CVIAN_position.geojson
    CVIAN_position_shapefile/
```

### Step 2: Count and inspect the images

The folder counts were checked separately for street and satellite. Each modality contained the same class counts: 1,407 minor, 1,538 moderate, and 1,176 severe images. The two image files for a location use the same image ID as their filename stem, which makes pairing possible.

### Step 3: Create paired records

For every street image ID, the notebook looks for the corresponding satellite image and associates the class ID/name. The matching operation should be one-to-one. The shared run reported 4,121 paired records, no duplicate IDs, and no conflicting labels.

Conceptual table row:

```text
image_id | street_image_path | satellite_image_path | class_id | class_name
```

### Step 4: Join position metadata

The GeoJSON is read, its ID converted into the same representation used by image filenames, and joined to the paired-image table. The merged row stores longitude, latitude, sequence ID, compass angle, capture time, and panorama state where available. The reported join yielded 4,121 image pairs with 4,121 geographic records.

### Step 5: Validate integrity

The checks performed/reported included:

- Unique street and satellite IDs.
- Matching IDs across modalities.
- Matching image labels across modalities.
- Matching image IDs to geographic records.
- Missing and invalid latitude/longitude checks.
- Duplicate/conflicting-label checks.
- Class counts before and after splitting.

The checks reported 0 duplicate image IDs, 0 conflicting labels, 0 missing/invalid coordinate records in the validated geography table, and 0 unmatched image pairs.

### Step 6: Split by sequence, not by individual image

Images from the same capture sequence can be geographically and visually related. A random row split could put nearly identical neighboring images into both fit and test sets. Instead, the notebook assigned entire sequence IDs to one partition. It reported 155 fit sequences, 39 test sequences, and zero overlap.

The final original-recipe split is:

```text
Fit: 3,283 locations (79.67%)
Test: 838 locations (20.33%)
```

No separate `train.csv` or `test.csv` was required as an input. These partitions were built from the matched master table and sequence IDs, then saved as split files in the results folder. In the earlier ResNet-101 exploration only, a validation subset of 384 was carved from fit data; that run had 2,899 fit / 384 validation / 838 test. For final original-recipe comparisons, the reported split is 3,283 fit / 838 test.

## 22. Image preprocessing, step by step

1. Open each source image and convert to a consistent RGB representation.
2. Convert RGB into LAB color space.
3. Apply CLAHE to the L (lightness) channel only. This adjusts local contrast while retaining the image's color channels more faithfully than equalizing each RGB channel independently.
4. Merge the enhanced L channel with the original A and B channels.
5. Convert back to RGB.
6. Resize to 224 × 224.
7. Convert the image to a floating point tensor with channels first: `[3,224,224]`.
8. Normalize each channel with ImageNet mean and standard deviation.
9. For training batches, stack samples to `[batch,3,224,224]` and labels to `[batch]`.

Reported CLAHE parameters are clip limit 2.0 and tile grid (8,8). Each batch example printed tensors such as street `[8,3,224,224]`, satellite `[8,3,224,224]`, and labels `[8]`.

The same CLAHE approach was used in the local app for user uploads. The app should use the same ordering and normalization used by the checkpoint. Preprocessing mismatch between training and live prediction can change model behavior.

## 23. How one backbone becomes a classifier

### 23.1 Transfer learning

Torchvision pretrained image networks start with weights learned from a large image classification dataset. For this project, the final generic classifier head is replaced with a 3-class head, while the model learns the damage labels. The architecture-specific classifier details vary, but the same label mapping and image preparation are retained.

The reported models are:

- ResNet-101: residual convolutional network, 2,048 output feature channels.
- ResNeXt-50 32×4d: grouped-convolution residual network, 2,048 channels.
- EfficientNet-B2: compound-scaled convolutional network, 1,408 channels.
- DenseNet-121: densely connected convolutional network, 1,024 channels.
- Swin-Tiny: hierarchical shifted-window transformer, 768 channels.
- RemoteCLIP RN50: remote-sensing contrastive visual model, with a modified visual feature path used for this classifier/fusion setup.

### 23.2 Single-modality fit and test

Train two independent classifiers per backbone:

- Street model: input street image, output 3 logits.
- Satellite model: input satellite image, output 3 logits.

Typical reported separate-model configuration was 10 epochs, learning rate 0.0001, batch size 16, 206 fit batches and 53 test batches. The primary reported classification objective was cross-entropy. The exact optimizer and any freeze/unfreeze details should be taken from the source cell when writing an implementation-specific methods section.

Training proceeds batch-by-batch: calculate logits, compare logits with integer labels using cross-entropy, backpropagate the loss, update trainable parameters, and aggregate fit loss/accuracy. At evaluation, switch to evaluation mode, disable gradient computation, get predictions using the maximum class logit, and compare with the test labels.

### 23.3 Checkpoint contents

Each separate model's state dictionary is saved as `.pth` in the model's Drive folder. A checkpoint should be loaded into the same architecture with the same output class order. After loading, the notebook verifies a sample forward pass and confirms output shape `[batch,3]`.

## 24. Fusion and adaptive fusion, from feature maps to class scores

### 24.1 Reuse the trained single-modality encoders

The separately trained street and satellite encoders are reconstructed and loaded from their checkpoints. The classifier heads are removed or bypassed so each encoder returns a spatial feature map. The shared test observations are passed through both encoders; examples show:

```text
ResNet-101 / ResNeXt-50: [B, 2048, 7, 7]
EfficientNet-B2:         [B, 1408, 7, 7]
DenseNet-121:            [B, 1024, 7, 7]
Swin-Tiny:               [B, 768, 7, 7]
```

The encoders were frozen in the fusion runs that printed low trainable parameter counts (for example, ResNet-101 had about 1.74M trainable fusion parameters compared with about 86.74M total model parameters). This means fusion head training learns how to combine already-trained features; it does not necessarily fine-tune the complete backbone.

### 24.2 Cross-modal fusion

At a high level, feature maps from the two image views are projected/combined by trainable fusion layers and mapped to three class logits. The class head produces a score for Minor, Moderate, and Severe. The fusion model is trained using paired batches, so street image, satellite image, and label must remain in the same row order.

The shared experiment outputs show cross-modal attention/fusion layers and a 3-class prediction head. Exact attention equations, head dimensions, pooling order, and dropout must be copied from the relevant original notebook model class before treating this document as a line-by-line source-code specification.

### 24.3 Adaptive modality reliability

The adaptive model estimates per-sample modality weights:

```text
w = [w_street, w_satellite]
w_street + w_satellite = 1
```

The weights are generated over the two modalities and normalized with softmax. Conceptually, the model combines the view-specific evidence according to those weights before producing 3 logits. For a batch, the notebook output shape is `[B,3]` for class scores and `[B,2]` for reliability weights. Weight-sum checks printed values of 1 for every sample.

These are learned model coefficients. They are not proof that the weighted view is objectively correct or causal. They can collapse strongly toward one modality, as happened in some ResNet/DenseNet/EfficientNet runs.

### 24.4 Three-branch GeoFusion

The geographic input passes through a small MLP. The spatial/geographic representation joins the two image representations in the fusion classifier. The logs confirm inputs street `[B,3,224,224]`, satellite `[B,3,224,224]`, geo `[B,5]`, labels `[B]`, output `[B,3]`, and reliability weights `[B,2]`. Because those weights have two entries, they report image-view reliability, not a three-way probability over street, satellite, and geography.

### 24.5 Fusion model fit and checkpoint selection

The notebooks train fusion layers for 10 epochs in the reported runs, aggregate training history, save model state dictionaries and CSV histories, and evaluate on the test partition. Where a validation partition existed, checkpoint selection used validation Macro-F1; test data remains the final evaluation set. Some runs had training accuracy close to 100%, while test accuracy stayed around 63–74%, which signals that training fit is not a substitute for held-out evaluation.

## 25. Evaluation metrics, exactly what they mean

For a class `k`:

- **Precision:** `TP_k / (TP_k + FP_k)`; among examples predicted as class `k`, the fraction that are class `k`.
- **Recall:** `TP_k / (TP_k + FN_k)`; among actual class `k` examples, the fraction found as class `k`.
- **F1:** harmonic mean `2 × precision × recall / (precision + recall)`.
- **Accuracy:** number of correct predictions divided by all test predictions.
- **Macro precision/recall/F1:** calculate the metric separately for each of the three classes and average them equally. Each class has equal weight in the macro average regardless of support.

The confusion matrix convention in this file is rows = actual class and columns = predicted class, ordered Minor, Moderate, Severe. For example, the selected Adaptive Swin-Tiny matrix has 167 correct Minor, 205 correct Moderate, and 246 correct Severe predictions on the diagonal; off-diagonal values show the errors between class pairs.

The held-out test class supports are 238 Minor, 296 Moderate, and 304 Severe. Because Moderate is the class most often confused with adjacent severity labels, its per-class F1 is lower than Minor/Severe in several strong models. Report the per-class table alongside accuracy so that this weakness remains visible.

## 26. Model-comparison interpretation

### 26.1 Best score depends on the comparison question

- If the project requires **any model with the highest observed accuracy**, the reported answer is Street Swin-Tiny: 76.13% accuracy, 75.88% Macro-F1.
- If the project requires **a model using both image modalities**, the reported answer is Adaptive Swin-Tiny GeoFusion: 73.75% accuracy, 73.70% Macro-F1.
- Adaptive Swin-Tiny is therefore the selected multimodal model for the project demo, not the highest-accuracy configuration overall.

### 26.2 What the results suggest

- Street-level imagery was stronger than satellite-only imagery in the tested split for most backbones.
- Satellite-only models were usually around 53–59% accuracy, below street-only and fused systems.
- Fusion improved on at least some single-modality alternatives, but it did not consistently exceed the best street-only model.
- Adaptive fusion improved over cross-modal fusion for Swin-Tiny and EfficientNet-B2 in the consolidated table, but not for every backbone.
- RemoteCLIP RN50 did not outperform the strongest ImageNet-pretrained vision backbones in these particular experiments.
- These conclusions are specific to this data, split, preprocessing, and recipe; they do not prove a general architecture ranking.

## 27. Geographic analysis, in detail

### 27.1 Attach predictions to locations

The held-out predictions are joined back to `image_id` and geographic metadata. Each row contains at minimum image ID, latitude, longitude, actual class, predicted class, and prediction score; adaptive outputs can also contain street/satellite weights and per-class scores.

### 27.2 Project coordinates

Latitude/longitude are angular values in EPSG:4326. Distance clustering needs linear units, so the points were projected to EPSG:32617. The output contains projected `x`/`y` in metres. Keep the original coordinates when exporting GeoJSON so standard web maps can use geographic coordinate order.

### 27.3 DBSCAN

DBSCAN was run on locations predicted as Severe Damage. It groups nearby points by spatial density and labels isolated points as noise (`cluster_id=-1`). For the Adaptive Swin-Tiny output: 297 predicted severe locations, 7 clusters, and 12 isolated/noise points. Cluster IDs are arbitrary group labels, not damage levels. To reproduce exactly, record the notebook's `eps` and `min_samples`; those parameter values were not present in the shared outputs summarized here.

### 27.4 KDE

Kernel-density estimation places a smoothed density surface over predicted damage points. The shared outputs used a 200 × 200 evaluation grid and a severe-damage weighting for the displayed hotspot map. KDE hot areas depend on bandwidth, point distribution, projection, and weight choice. They are visualization of model output density, not surveyed damage extent.

### 27.5 Getis-Ord Gi* and multiple testing

The Gi* procedure used a spatial weights matrix, calculated z-scores and p-values, assigned hotspot/coldspot/not-significant categories, then applied a false-discovery-rate correction. The reported spatial weights graph had disconnected components; the library warned about them. The user ran an FDR step that reduced the number of significant locations from 528 to 429. A later pasted category output summed to 483 significant and 355 not significant, so the exact dataframe and threshold/correction cell must be checked before publishing a single definitive count.

### 27.6 Region statistics and maps

The region CSV grouped locations into approximately 1-km regions and reported class counts, total locations, severe ratio, and priority labels such as Very High, High, Moderate, Low, and Insufficient Samples. The dashboard displayed 57 summarized regions. Priority is a derived screening category, not an official emergency response designation.

## 28. Local web application, detailed flow

### 28.1 User/account path

1. User opens the project homepage.
2. Registration validates submitted account fields.
3. Password is stored as a scrypt hash in a local SQLite database; plaintext password storage is not intended.
4. Login creates an authenticated session.
5. Protected dashboard/history pages use the current user's account.
6. Logout ends the session.

### 28.2 Prediction path

1. User chooses one street image and one satellite image.
2. The server checks allowed file type, size, and whether each image can be decoded.
3. The two files are preprocessed in the expected order with CLAHE, resize, tensor conversion, and normalization.
4. The app loads the selected Adaptive Swin-Tiny checkpoint and evaluates with gradients disabled.
5. The model returns three class scores plus two modality weights.
6. The UI displays predicted class, class-score chart, and street/satellite reliability weights.
7. The prediction record can be stored in the current user's local history.
8. A map location is shown only if valid coordinates are known/available.

The user explicitly asked to remove manual latitude/longitude fields. Therefore, arbitrary uploaded image pairs cannot automatically be placed on a map unless the app can match them to existing metadata or a separate location source. The map and hotspot outputs generated for the held-out CVIAN test set are not automatically the location of a new live upload.

### 28.3 Demo scope

The application is a local academic demonstration. It was not described as cloud deployed or security audited. Its checkpoint paths, SQLite data, upload storage, map tile sources, and session settings should be reviewed before running it outside the local classroom environment.

## 29. How to reproduce the experiment in a fresh Colab session

This is the order used across the model notebooks. The user should continue using the recipe in the corresponding original notebook when reproducing a particular backbone, rather than mixing settings between notebooks.

1. Open the appropriate model notebook (e.g. `RESNET_101_original_recipe (2).ipynb`, `Swin-Tiny.ipynb`, or the model-specific notebook).
2. Select a GPU runtime and verify the device is CUDA/Tesla T4 if that is the available accelerator.
3. Mount Google Drive and set the model-specific results folder.
4. Check the dataset root. If the runtime is fresh and `/content/CVIAN` is absent, download/extract the CVIAN archive again.
5. Run dataset-path discovery; do not assume the extracted parent folder is identical after every download. Paths observed across sessions included `/content/CVIAN/m1749324/CVIAN` and `/content/m1749324/CVIAN`.
6. Rebuild the paired image/GeoJSON master dataframe from the dataset. Do not expect Python variables to survive a runtime disconnect.
7. Recreate the sequence-group fit/test split and verify counts and zero sequence overlap. Load saved split files if the specific notebook already saved them and their IDs match the intended experiment.
8. Build transforms/datasets/loaders; verify sample shapes and batch counts before starting a long training cell.
9. Run model construction and checkpoint loading. Confirm feature channels and `[B,3]` classifier output.
10. Train the required stages in order: street baseline, satellite baseline, test evaluation, encoder restore, fusion, adaptive fusion, three-branch fusion if required, test evaluation, comparison, and prediction/spatial cells.
11. Save every checkpoint, training history, metric table, predictions, and plot to the model's own Drive folder.
12. After a runtime reconnect, remount Drive, re-extract dataset if needed, rebuild variables and model class definitions, and explicitly restore the saved checkpoint before evaluating or plotting.
13. Never rerun a training cell just to recreate a model object when a checkpoint exists; reconstruct the model architecture and load its state dictionary for inference. If only a feature backbone's checkpoint exists, load that backbone checkpoint before rebuilding fusion.

## 30. Suggested final report chapter mapping

1. **Introduction:** motivation, problem, objectives, scope, and contributions.
2. **Literature Review:** CVIAN and cross-view disaster mapping, image backbones, multimodal fusion, spatial analysis.
3. **System Requirements Specification:** functional and non-functional requirements, users, hardware/software environment.
4. **System Analysis:** existing approach, proposed workflow, feasibility, assumptions, limits.
5. **System Design:** context diagram, paired-image workflow, fusion architecture, database/application flow.
6. **System Implementation:** data preparation, CLAHE, model backbones, fusion variants, geographic feature branch, application modules.
7. **Testing and Results:** test split, metrics, confusion matrices, model comparison, prediction examples, error analysis.
8. **Conclusion and Future Work:** findings, constraints, external validation, calibration, broader datasets, localization.
9. **References and Appendix:** dataset/model/library citations, acronym list, full results, reproducibility notes.

## 31. Important facts to preserve in presentations and viva

- Dataset size is 4,121 matched locations, not 8,242 independent examples; 8,242 counts the two images per location.
- The model task is three-class classification, not pixel-level segmentation.
- The final split uses 3,283 fit and 838 test samples grouped by sequence; no sequence overlap was reported.
- The strongest multimodal result is Adaptive Swin-Tiny GeoFusion: 73.75% accuracy / 73.70% Macro-F1.
- Street-only Swin-Tiny is the top reported individual model: 76.13% accuracy / 75.88% Macro-F1.
- Test supports are Minor 238, Moderate 296, Severe 304.
- Moderate Damage is a comparatively difficult class; include its recall/F1 and confusion counts instead of presenting only overall accuracy.
- Learned reliability weights vary per sample and are not causal explanations.
- Softmax confidence is not calibrated confidence.
- The spatial clusters/hotspots are derived from model predictions; they need external ground survey validation before being treated as real-world damage zones.
- The user-visible demonstration requires paired images; removing the coordinate form means a map cannot locate arbitrary new uploads without metadata.
- Colab's filesystem and Python runtime state can disappear after disconnect; Drive checkpoints persist when they were saved successfully.

## 32. Source of this consolidated record

This file was compiled from the project details, Colab outputs, tables, screenshots, and paths shared in this conversation, plus the two cited report PDFs and the project notebooks previously referenced by the user. It is not a byte-for-byte transcription of every notebook cell. For any implementation detail not explicitly recorded here (such as exact optimizer type, attention-head configuration, DBSCAN radius, KDE bandwidth, or the exact state dict used for a discrepant metric), inspect the matching notebook cell and saved checkpoint before final academic submission.
