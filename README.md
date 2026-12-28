# TwinDrive | g3

TwinDrive predicts drivable area, lane markings and an ego region from a forward-facing camera. The ego head learns the directly drivable region, which can extend beyond a single marked lane. A separate geometry and tracking pipeline selects a target or withholds guidance. Built on [TwinLiteNet](https://github.com/chequanghuy/TwinLiteNet), with the historical baseline in `base_paper/`.

**Research demo.** Guidance can be wrong. Centimetre estimates are uncalibrated. Human lane labels for the IDD-Lite validation set and independent physical offset measurements are still missing.

## Reference configuration

| Setting | Current g3 reference |
| --- | --- |
| Checkpoint | Experiment A, v2lf, seed 42, update 5,480, human supervision only |
| Inference | FP32, batch one, RGB 640 × 360, letterbox, ImageNet normalization |
| Masks | Strict sigmoid > 0.50 per head. HUD and fallback use ego intersected with road |
| Video | TR temporal guards, EMA 0.4, sequential decode and encode, one PyTorch thread by default on CUDA |
| Evaluation | FP32, batch eight, workers zero for reproduction, original `g3` lane targets, raw ego head |
| Alternatives | LR5 at update 4,932 is the lane research checkpoint. Complete ER is an independent guidance option |

## Experiment A distribution

The [model manifest](twin/experiment_a.json), [packaging tool](twin/src/package_model.py) and [tests](twin/tests/test_package_model.py) belong with the source. The versioned ZIP is distributed separately. Reports under `docs/`, raw datasets, run directories and generated bundles stay local. Paths to local reports below are optional references. The older `twin/weights_v2lf_yolop_10ep/best_model.pth` and its log are historical repository files. They cannot substitute for Experiment A.

**Receiving the model.** Use a trusted copy of the project manifest. Place the supplied `twindrive-g3-A-v1.zip` under `outputs/artifacts/` and run these commands from the project root in the configured environment. No original training run or dataset is required for these steps.

```powershell
$py = ".venv/Scripts/python.exe"
& $py -B twin/src/package_model.py verify
if ($LASTEXITCODE -ne 0) { throw "Bundle verification failed" }
& $py -B twin/src/package_model.py unpack
if ($LASTEXITCODE -ne 0) { throw "Model extraction failed" }
```

This creates `outputs/artifacts/experiment_A.pth`. Use `--weights outputs/artifacts/experiment_A.pth` for direct inference, scoring, benchmarking or wrapper demo. Commands without an explicit path still expect the original training checkpoint. The quickstart below handles both paths. The inference file contains 220 model tensors and minimal identity metadata. It cannot resume training. The archive also contains a JSON manifest. It requires the g3 code and dependencies, and includes no training history, optimizer, datasets, source code or ONNX export.

**Rebuilding from the original.** With the original Experiment A checkpoint in its default run directory and the reference environment, run `python -B twin/src/package_model.py build`. The tool checks the original digest before loading, serializes sorted CPU tensors and writes a ZIP with fixed member order and timestamps. It verifies the result against the independent project manifest. Different serialization versions may produce different bytes and fail this check. Do not regenerate the lock to bypass a mismatch.

All actions accept `--bundle PATH`. Unpack also accepts `--output-dir DIR`. Identical existing files are accepted. A different destination file causes an error. The bundle SHA-256 is `31ff3432fec6343fa98a3f2e3de69550c2db4445317e092b5b1bf281694c5300`. A checksum detects mismatches relative to the trusted manifest. It does not authenticate a replacement manifest.

## Quickstart

Run in PowerShell from the folder containing `run_pipeline.py`. Use [setup](#1-setup) first if you need an environment. The commands below use local artifacts. A source checkout alone may lack weights, data, example videos and the supporting reports in `docs/`. There is no automatic download. An alternative checkpoint changes the experiment.

### 1. Check the reference weights and CUDA environment

Keep this PowerShell session open for the following commands. Running the first block again selects a fresh output folder. Replace `$clip` with your own video if the local benchmark clip is absent. LR5 is needed only for the optional comparison.

```powershell
$py = ".venv/Scripts/python.exe"
$out = "outputs/quickstart_" + [guid]::NewGuid().ToString("N")
$clip = "outputs/r345/challenge.mp4"
$lr5 = "twin/weights_v2lf_run_lr5_tv70_seed42/best_model.pth"
$a = "twin/weights_v2lf_run_baseline_A_seed42/best_model.pth"
$sha = "4299d52616511f8cdb85a7e60d7523fb235f4cd517dfb49261b208bef638a6e6"
if (!(Test-Path -LiteralPath $a -PathType Leaf)) {
    $a = "outputs/artifacts/experiment_A.pth"
    $sha = (Get-Content -Raw twin/experiment_a.json | ConvertFrom-Json).weights_sha256
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $a -ErrorAction Stop).Hash -ne $sha) { throw "Expected Experiment A" }
& $py -B setup.py
```

### 2. Preview five images

The default input is `data/processed/g3/val/images`. Add `--source "path/to/images"` to use your own folder or single image without preparing a dataset. The output directory contains `hud_<filename>` images.

```powershell
& $py -B twin/src/infer.py --weights $a --samples 5 --output "$out/images"
```

### 3. Process a video

Skip directly here after step 1 for video-only use. This writes a silent HUD MP4 and a new JSONL decision trace. The source must have fixed even dimensions and a valid frame rate. The HUD FPS measures model execution only.

```powershell
& $py -B twin/src/infer.py --weights $a --video $clip --output "$out/A_tr.mp4" --decision-trace "$out/A_tr.jsonl"
```

Optional research comparison using LR5 and complete ER on the same input. For a controlled comparison change one option at a time. Replace `--weights $lr5` with `--weights $a` to test A with ER or omit `--er-guidance` to test LR5 with TR. Choose new trace and video names each time.

```powershell
& $py -B twin/src/infer.py --weights $lr5 --er-guidance --video $clip --output "$out/LR5_er.mp4" --decision-trace "$out/LR5_er.jsonl"
```

### 4. Score Experiment A

Requires the prepared g3 validation split and manifest. The expected primary population is 454 BDD and 204 IDD-Lite images. Look for a BDD checkpoint score of approximately **0.494233**. The 941 semantic holdout images are separate.

```powershell
& $py -B twin/src/evaluate.py --weights $a --arch v2lf --batch-size 8 --workers 0 --lane-version g3 --eval-json "$out/A.json"
```

### 5. Measure performance

The first command uses validation images. The second processes the video in separate headless, HUD and encoded passes. These examples require CUDA. Each report path must be new.

```powershell
& $py -B twin/src/benchmark.py --weights $a --device cuda --samples 128 --expected-sha256 $sha --report "$out/checkpoint.json"
& $py -B twin/src/benchmark.py --weights $a --mode pipeline --device cuda --video $clip --report "$out/pipeline.json"
```

### Optional wrapper

```powershell
& $py -B run_pipeline.py --weights $a --mode demo --samples 3 --output-dir "$out/demo"
```

The demo runs setup, a checkpoint benchmark and random validation previews. It requires validation images for this example. With `--video` it benchmarks the clip and writes `annotated_hud_video.mp4` under `--output-dir`. Use direct inference for a custom image source, complete ER or a decision trace. Wrapper `eval` also verifies the dataset and can build it if the manifest is absent. Use the direct evaluator above to score an existing split. Avoid `--force-prep` for ordinary use. Both `train` and `full` start training.

## Results

### Current decisions

A remains the reference after the ER review (`docs/g3_er6_er7.md`). LR5 improved lane overlap under common LF2 targets but showed additional temporal switches and ego-fallback errors. Its 52.1622% selection score uses `g3_lane_v1`. Compare checkpoints on the same lane version using the LR6 analysis (`docs/g3_lr6_results.md`). See updated semantic, condition and video results (`docs/g3_v1_v3_er.md`) for A and LR5 with TR and ER where applicable.

On the RTX 2050 with the 251-frame challenge clip, A/TR FP32 reached 38.89 headless, 31.06 HUD and 25.92 encoded FPS. Encoded P95 was 47.54 ms, above the 40 ms budget. No tested configuration met the encoded P95 goal. AMP changed guidance, including a left/right reversal on LR5. Keep FP32. These figures come from O8–O9 (`docs/g3_o8_o9.md`) and vary with operating conditions. Long-duration memory stability remains unverified.

### g3 results · seed 42

**Selected checkpoint · Experiment A.** The four-run comparison (`docs/g3_experiment_comparison.md`) retains the human-label baseline (`docs/g3_experiment_A_results.md`) under the predefined acceptance criteria (`docs/g3_experiment_protocol.md`). C (`docs/g3_experiment_C_results.md`) earned the highest score, but its BDD lane IoU fell 0.1407 percentage points against A. C required an improvement. Both B (`docs/g3_experiment_B_results.md`) and D (`docs/g3_experiment_D_results.md`) lost BDD road mIoU and lane IoU.

All four runs peaked in selection score at update 5,480. Independent FP32 evaluation reproduced all 15 metrics for each run on the same 658 images. Values below are percentages.

| Run | BDD road mIoU | BDD lane IoU | IDD road mIoU | BDD ego mIoU | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · Human labels | 84.5926 | 14.2541 | 90.0554 | 81.6473 | 49.4233 |
| B · Semantic roads | 82.6977 | 13.4300 | 89.2563 | 80.8481 | 48.0638 |
| C · Reviewed YOLOP lanes | 84.8473 | 14.1134 | 90.3193 | 82.0102 | 49.4804 |
| D · Semantic roads and YOLOP lanes | 82.1712 | 13.4156 | 89.2324 | 80.4682 | 47.7934 |

### Historical results

These historical single-run results used the earlier 10,204-image validation set (10,000 BDD100K + 204 IDD-Lite). The g3 experiment protocol (`docs/g3_experiment_protocol.md`) establishes a fresh baseline on the corrected 658-image primary split. Keep the two comparisons separate.

| Model | Epochs | BDD drivable mIoU | BDD lane IoU | IDD drivable mIoU | Ego-lane mIoU | Params | Conv GMACs |
|---|---|---|---|---|---|---|---|
| **TwinDrive v2lf + YOLOP IDD labels** (historical checkpoint) | 10 | **0.897** | **0.219** | **0.871** | **0.880** | 360K | 1.78 |
| TwinDrive v2lf + YOLOP IDD labels | 3 | 0.885 | 0.201 | 0.860 | 0.863 | 360K | 1.78 |
| TwinDrive v2 | 3 | 0.887 | 0.171 | 0.851 | 0.865 | 358K | 1.66 |
| TwinDrive v1 | 3 | 0.881 | 0.159 | 0.863 | — | 329K | 1.74 |
| TwinLiteNet baseline (`base_paper/`) | 3 | 0.891 | 0.214 | 0.826* | — | 440K | 3.72 |

\* The baseline never trained on IDD.

**Caveats:**
- The historical baseline used three epochs. Its training budget differed from the ten-epoch run.
- The HUD shows **uncalibrated** lane estimates in cm and image-only targets in px. An active target can have `offset_cm=None`. Check `lane_center_x` for target availability. See offset fields and limits (`docs/g3_camera_geometry.md#hc3hc5-offset-telemetry`).
- The H6 physical validation protocol and recording sheets (`docs/g3_h6_physical_validation.md`) describe the independent measurements still required to assess physical accuracy.
- Optional `--camera-geometry twin/camera_geometry.example.json` works with both inference entry points for images and video. The [example profile](twin/camera_geometry.example.json) reproduces the defaults. See HC1 and HC2 (`docs/g3_camera_geometry.md`) for coordinate conventions and limitations.
- IDD has no lane labels, so there is no IDD lane score.

The older flow and architecture analyses describe historical implementations. See the g3 documentation index (`docs/README.md`) for current guidance.

---

## Repository layout

```
TwinDrive/
├── README.md
├── run_pipeline.py              automated end-to-end pipeline runner (demo, eval, train, full)
├── setup.py                     environment check + folder skeleton (not a packaging file)
├── base_paper/                  TwinLiteNet re-implementation (baseline), runs from inside this folder
├── twin/
│   ├── requirements.txt
│   ├── weights_v2lf_run_baseline_A_seed42/ selected g3 checkpoint (local experiment artifacts)
│   ├── weights_v2lf_yolop_10ep/ historical v2lf checkpoint
│   └── src/
│       ├── models/
│       │   ├── twindrive_v1.py      TwinDrive v1 (stride 16, single x16 upsample)        --arch v1 / twin
│       │   └── twindrive_v2.py      TwinDrive v2 (stride 8, skip decoders, HFF, coordinate
│       │                            attention, ego head) and v2lf (full-res lane head) --arch v2 / v2lf
│       ├── utils/
│       │   ├── checkpoints.py       shared inference and evaluation checkpoint selection
│       │   ├── prepare_data.py      raw BDD100K + IDD-Lite -> data/processed/g3 (640x360, road void stored as 128)
│       │   ├── make_ego_masks.py    compatibility command to rebuild all aligned masks
│       │   ├── make_yolop_lanes.py  IDD lane pseudo-labels from YOLOP + OpenCV paint detection
│       │   ├── make_pseudo_lanes.py IDD lane pseudo-labels from one of our own checkpoints (self-training)
│       │   ├── dataset.py           loading + augmentation
│       │   ├── metrics.py           dataset-level confusion-matrix metrics
│       │   ├── split_data.py / check_processed.py   split membership, conversion and validation
│       ├── train.py                 training (CLI)
│       ├── evaluate.py              shared evaluator for v1 / v2 / v2lf / base
│       ├── benchmark.py             checkpoint timings and optional architecture comparison
│       ├── infer.py                 images / video -> HUD
│       └── postprocess/trajectory.py  lane-boundary fitting + lateral offset
├── datasets/                    (not in git) BDD100K images and labels
└── data/                        (not in git) raw BDD/IDD-Lite and processed g3 splits
```

---

## 1. Setup

The tested g3 environment used Windows, Python 3.13.2, PyTorch 2.13.0+cu126, torchvision 0.28.0+cu126, OpenCV 5.0.0 and Albumentations 2.0.8. These are observed versions. The requirements specify ranges. Use an existing compatible environment or create a new one. Skip installation in the verified environment.

```powershell
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
```

Choose compatible PyTorch builds for other hardware. CPU inference is supported. On Linux use `.venv/bin/python` and adapt PowerShell variables. Where later examples say `python`, use this environment's interpreter.

## 2. Local resources

[Quickstart](#quickstart) covers inference, evaluation and benchmarking. Bring a compatible checkpoint and your own input for inference. The local documentation index (`docs/README.md`) distinguishes historical reports from current settings. Use [Experiment A distribution](#experiment-a-distribution) for the verified PyTorch package. ONNX export and parity remain separate.

## 3. Data

Choose either the local 10K layout or the full layout. The presence of `datasets/100k` selects the full layout. For the local 10K setup, place `bdd_seg_gt` and `bdd_lane_gt` under `data/raw/` with their train and val subfolders.

| Path | Content | Source |
|---|---|---|
| `datasets/100k/{train,val}/*.jpg` | BDD100K images (70,000 / 10,000) | BDD100K |
| `datasets/bdd_seg_gt/{train,val}/*.png` | BDD drivable masks | TwinLiteNet's preprocessed labels |
| `datasets/bdd_lane_gt/{train,val}/*.png` | BDD lane masks | TwinLiteNet's preprocessed labels |
| `data/raw/bdd100k_drivable_maps/labels/{train,val}/*_drivable_id.png` | BDD official drivable maps (1 = directly drivable, 2 = alternatively drivable) used for the ego region | BDD100K |
| `data/raw/bdd100k_images_10k/10k/{train,val}/*.jpg` | Local 10K image pool | BDD100K |
| `data/raw/bdd100k_seg_maps/labels/{train,val}/*_train_id.png` | Optional semantic road supervision. Both splits use the same suffix. | [BDD100K label definitions](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/label/label.py) |
| `data/raw/idd20k_lite/{leftImg8bit,gtFine}/{train,val}/...` | IDD-Lite images and labels | IDD |

### Building and verifying the local splits

Run from the project root. The main splits are `data/processed/g3/{train,val}`. An optional `val_semantic` directory holds a separate road-only benchmark. The legacy `data/processed/{train,val}` directories contain overlapping examples on this machine. Do not use them for evaluation.

```bash
# First build only. For an existing YOLOP set use the preservation command below.
python twin/src/utils/prepare_data.py
python twin/src/utils/check_processed.py --against-raw
```

* With `datasets/100k`, each image uses the road, lane and direct-area masks from its own split. Otherwise, the full multi-task examples come from `10k/train` joined by exact ID to the official 100K drivable-map split. The matching `data/raw/bdd_seg_gt` and `data/raw/bdd_lane_gt` partitions must agree. This assignment takes priority over semantic labels, preserving the 454 existing BDD validation examples found in the 10K training folder.
* When `bdd100k_seg_maps` exists, the builder requires an exact semantic mask for each 10K train and validation image. Only new training images with no held-out group conflict enter training. The first segment of each BDD stem before the hyphen is a conservative grouping key. Conflicting semantic validation images are excluded. The builder skips dimension mismatches and retains one copy of identical JPEGs in deterministic order. See `g3/semantic_audit.json` for each ID's assignment. The 2,000 test images are never read.
* Semantic road and drivable area have different definitions. The additional examples supervise only the road head. Semantic train ID 0 becomes road, 1–18 become background, and 255 remains ignored. Processed masks store road as 255, background as 0 and void as 128. The loader converts these to 1, 0 and 255 respectively. Color previews never supply training targets. Missing lane and ego targets are ignored. To score semantic road separately, pass `--data-dir data/processed/g3/val_semantic` to `twin/src/evaluate.py`. This split does not affect checkpoint selection.
* IDD-Lite pairs `leftImg8bit/<split>/<sequence>/<frame>_image.jpg` with `gtFine/<split>/<sequence>/<frame>_label.png`. Output names retain the sequence. Instance labels are excluded. IDD class 0 is road, classes 1–6 are background and 255 is void. The processed road mask stores these as 255, 0 and 128. The loader maps them to 1, 0 and 255. Void pixels are excluded from road loss, road metrics and any lane supervision. IDD has zero lane and ego placeholders and no lane or ego scoring. The verifier checks IDD void locations against the raw labels and reports counts at 640 × 360.
* Every conversion builds a new directory with images and all three masks, checks it, then publishes it as `g3`. Any previous g3 directory stays beside it as a hidden backup. The legacy ego and IDD helper commands now rebuild the aligned set together. The manifest lists raw sources and SHA-256 hashes of decoded arrays.
* Training verifies the manifest, corresponding raw sample IDs, exact file sets, image hashes, sequence separation, shapes, mask values and any requested pseudo-label set before opening a training run. Keep the raw directory layout available. The extra `--against-raw` pass also decodes the originals, repeats conversion, compares every pixel and refreshes `verification.json`. Rerun after changing raw data.
* The builder and verifier use [the g3 review list](twin/src/utils/semantic_exclude_train.txt) for semantic-only training frames. It contains one exact processed filename per line. The 30 excluded frames keep their group and duplicate reservations. Their raw files remain available, and their status in `g3/semantic_audit.json` is `review_excluded`. Re-running the exploratory audit under `outputs/` cannot change this list.
* The local training set has 7,914 images (2,976 full BDD, 3,535 semantic BDD, 1,403 IDD). Primary validation has 658 images (454 full BDD, 204 IDD). Semantic validation has 941 images. Of the 8,000 labeled BDD images, 57 have group conflicts, six have incompatible dimensions, one is a duplicate and 30 are excluded after review. This evaluation population differs from the published 10,204-image results above. Avoid resuming or selecting a model using the previous contaminated validation scores.

### Optional LF2 lane masks

Generate or verify the separate LF2 masks (`docs/g3_lane_masks_lf2.md`) from the original
BDD per-image JSONs. Both splits use two-pixel boundary strokes at 640 × 360.
The original g3 targets remain the default. The six LF4 exclusions (`docs/g3_lane_lf4.md`) suppress only LF2 training lane supervision, leaving 2,970 BDD lane examples and all 2,976 BDD road and ego examples. To check an existing LF2 build, run
`python -B twin/src/utils/prepare_lane_masks.py --verify`.

With LF2 and its original JSONs available, run `python -B twin/src/diagnose_lanes.py`
to compare Experiment A with both sets of validation labels (`docs/g3_lane_lf5.md`).
This reports strict scores, spatial tolerance, path coverage and threshold sensitivity
under `outputs/lf5_lane_diagnostics/`. Checkpoint selection and inference defaults stay unchanged.

The L4–L5 audit (`docs/g3_lane_loss_decoder_audit.md`) compares lane loss, class imbalance
and frozen decoder probes for Experiment A and LF2.

Run `python -B twin/src/diagnose_lanes.py --lr` to include LR1–LR3 marking,
sparse-scene and loss diagnostics (`docs/g3_lr1_lr3.md`) for Experiment A. Use
`--weights` and a separate `--out-dir` for another compatible g3 v2lf checkpoint.

The LR4 controlled Tversky protocol (`docs/g3_lr4_protocol.md`) records the LF2 control,
promotion criteria against A, preflight checks and the recipe used for the completed LR5 run.

The LR6 comparison (`docs/g3_lr6_results.md`) recommends LR5 for research and records
the remaining fallback and video stability issues. Inference still defaults to A.

For versioned evaluation (`docs/g3_lane_lf6.md`) without the raw JSONs, run
`python -B twin/src/evaluate.py --arch v2lf --workers 0 --lane-version both`.
This scores the same predictions against `g3` and `g3_lane_v1` in one pass.
Use `--eval-json outputs/lf6_lane_evaluation/experiment_A.json` to save the comparison.
Future TwinDrive runs can opt into `--lane-version g3_lane_v1` for both training and
checkpoint selection. Omitting the flag preserves the original g3 protocol.

### Optional migration of existing YOLOP masks instead of an ordinary build

```bash
python twin/src/utils/prepare_data.py --reuse-yolop-from data/processed/train
```

To preserve the current g3 YOLOP files during a rebuild, run:

```bash
python twin/src/utils/prepare_data.py --reuse-yolop-from data/processed/g3/train
```

The image and road mask must match. The only supported encoding change is migration from a binary road mask that stored void as background. A rebuild from the current g3 training folder checks the entire YOLOP file set byte for byte before publication. Importing an older, separate training folder allows missing pairs and fills them with all-ignore masks. A plain build starts without pseudo labels. Small synthetic regression tests run with `python -m unittest discover -s twin/tests`.

### Optional: IDD lane pseudo-labels (YOLOP teacher)
IDD has no lane labels. Only experiments C and D in the four-run comparison used the reviewed YOLOP masks. Experiment A ignores them.

1. Get YOLOP's `hubconf.py`, `lib/` and `weights/End-to-end.pth` from <https://github.com/hustvl/YOLOP> into a local folder. A sparse clone of `lib/`, plus downloading the 96 MB `.pth` file directly, avoids the large repo zip.
2. Run:
```bash
python twin/src/utils/make_yolop_lanes.py --yolop-dir path/to/yolop_src
```
This writes `data/processed/g3/train/masks_lanes_pseudo_yolop/`. Preserve the reviewed files if they already exist. Run `python twin/src/utils/check_processed.py` to check coverage, mask values and effective supervision counts. Revisit the review decisions (`outputs/yolop_audit/lane_review/decisions.csv`) if masks are regenerated.

---

## 4. Manual Execution Guide

### Images
```bash
python twin/src/infer.py --source path/to/images --samples 20 --output twin/outputs/demo
```
- `--source` can be a folder of PNG or JPEG files or a single image. Use a separate output directory for a folder and a positive sample count. Missing inputs, empty selections, unreadable images and failed writes stop the command with an error. Each completed image is saved independently.
- With the default source, add `--random --bdd-only` to sample BDD validation images.
- v2lf enables guarded ego fallback and the ego overlay by default. Use `--no-ego` to disable both or `--use-ego` to enable them explicitly on v2 or v2lf. See R3–R5 verification (`docs/g3_guidance_r3_r5.md`).

### Video
```bash
python twin/src/infer.py --video path/to/clip.mp4 --output twin/outputs/demo/hud.mp4
```
Both entry points accept `--smooth` from 0 to 1 for video. The default gives the newest frame a weight of 0.4. Set it to 0 to disable smoothing.

Video inference requires a readable file with a positive, finite frame rate and fixed, even dimensions. The MP4 encoder can silently crop an odd row or column, so the pipeline rejects odd dimensions. Choose a different destination from the input. The output uses the reported frame rate and has no audio. Inference checks the decoded count against a positive source frame count when available. It then reads the entire temporary MP4 back to check frame count, dimensions and frame rate before replacing the destination. This verification adds time outside the reported model latency.

### Frame geometry and missing detections

Both entry points default to `--resize-mode letterbox`. A 16:9 frame follows the same direct resize as validation. Other aspect ratios fit inside 640 × 360 with centered padding. Use `--resize-mode stretch` for the previous direct resize on all inputs. This option applies only to inference.

- `predict()` returns model-resolution arrays. Padded probabilities and masks are zero. `prediction.geometry` records the source and content sizes as (width, height) and the padding as (left, top, right, bottom). Use `prediction.geometry.source_mask(prediction.road_mask)` to remove padding and resize a binary mask with nearest-neighbor interpolation.
- The trajectory engine fits only the unpadded content. `process_image()` draws on the original frame. Returned boundary points, `camera_center_x`, `lane_center_x` and `ref_y` use **source pixels**. The dictionary includes `coordinate_space="source"`, `source_size` and `geometry`. Both HUD markers sit on the measurement row. The centimeter estimate remains uncalibrated.
- Fitted lane boundaries take priority. When none qualify, the engine checks the optional ego region, then independently checks the road. Each must have a sufficiently large connected region, continuous coverage near the camera center, plausible width and a supported target. The EF1–EF6 report (`docs/g3_ego_fallback_changes.md`) describes the checks and their trade-offs.
- `DRIVABLE_AREA_ONLY` means road pixels are visible but neither region qualifies for guidance. `NO_DETECTION` means no road or usable lane was detected. In both modes the HUD keeps the segmentation overlay, hides the guidance markers and displays an unavailable offset. Direction is `UNKNOWN` and `lane_center_x`, `ref_y` and `offset_cm` are `None`. The `fallback_rejections` dictionary records reasons for rejected candidates. Smoothing resets on abstention or a mode change.

### Inference thresholds and ego masks

Both `twin/src/infer.py` and `run_pipeline.py` accept `--road-thresh`, `--lane-thresh` and `--ego-thresh` for images and video. Each takes a finite value from 0 to 1 inclusive. A pixel is foreground when its probability is **strictly greater** than its threshold. Keep all three at **0.50** to reproduce Experiment A. The wrapper passes these settings only to inference. Evaluation still scores the raw predictions at the reference threshold. Trajectory fitting separately requires a mean lane probability of at least 0.70 for a fitted line.

```powershell
python twin/src/infer.py --samples 5 --road-thresh 0.50 --lane-thresh 0.50 --ego-thresh 0.50 --use-ego
```

For analysis, call `ADASInferencePipeline.predict(bgr_image)`. It returns a `SegmentationPrediction` without drawing the HUD or updating video smoothing. The arrays have shape (360, 640) in model coordinates.

| Fields | Meaning |
|---|---|
| `road_prob`, `lane_prob`, `ego_prob` | FP32 foreground probabilities |
| `road_mask`, `lane_mask`, `raw_ego_mask` | Independent binary masks (uint8) |
| `constrained_ego_mask` | Intersection of `raw_ego_mask` and `road_mask` |
| `fps` | Model-only frame rate |

The v2 and v2lf models expose both ego masks even with `--no-ego`. The setting controls whether the HUD and trajectory engine receive the constrained mask. The v1 and base models return `None` for all ego fields. The existing `process_image(bgr_image)` call still returns `(hud_frame, trajectory_data, fps)`.

On Experiment A's 454 BDD validation images, 0.50 yielded the highest lane IoU (14.2541%) among the seven thresholds checked (0.30, 0.40, 0.45, 0.50, 0.55, 0.60 and 0.70). At the defaults, intersecting the ego prediction with the road removed 104,255 false positives and 65,749 true positives across 451 images. This raised ego precision from 80.0751% to 80.6309% and lowered recall from 82.3434% to 81.8165%. Use the raw ego mask for comparisons with the saved checkpoint metrics.

### HUD legend
| Colour | Meaning |
|---|---|
| Green | drivable area |
| Red | lane pixels (painted lines and kerbs) |
| Blue-green tint (ego enabled) | predicted ego lane inside the predicted road |
| Cyan curves | fitted lane boundaries |
| Amber curves | edges of the fallback region |
| Red / green dots + yellow line | camera reference, guidance target and their separation on the same image row |

The H4 and H5 HUD (`docs/g3_hud_status.md`) identifies the target source and explains when guidance is withheld. Fit confidence describes the geometric evidence. It is independent of segmentation probabilities and does not establish physical accuracy. Model FPS excludes preprocessing, postprocessing, rendering and video I/O.

Direct inference uses Experiment A by default. With explicit weights, `--arch auto` reads the checkpoint metadata or recognizes the decoder keys of older state dictionaries. The wrapper defaults to `--arch v2lf`. Specify the matching architecture for other models. Explicit architecture mismatches fail before the first forward pass. The v1 default is `twin/weights/best_model.pth`. For v2, supply `--weights`.

To run the historical v2lf model explicitly, use

```powershell
python twin/src/infer.py --weights twin/weights_v2lf_yolop_10ep/best_model.pth --samples 10
```

### Score a checkpoint
```bash
python twin/src/evaluate.py --arch v2lf --batch-size 8 --workers 0
```
`--arch` takes `v1` (or `twin`), `v2`, `v2lf` or `base`.

TwinDrive validation, standalone evaluation and inference on the 16:9 reference images share the 640 × 360 RGB resize, ImageNet normalization and strict FP32 execution with autocast and CUDA TF32 disabled. Non-finite logits raise an error before thresholding. The default mask rule is probability strictly above 0.5. Evaluation scores the raw ego head. The optional HUD ego mask remains constrained to the predicted road. CUDA training retains AMP. Use the same batch size for checkpoint comparisons. The pipeline forwards it to the evaluator. The base-paper model keeps its own input scaling and two-class evaluation rule.

**Experiment A parity check, 22 December 2026.** On the RTX 2050, single-frame inference and batch-eight evaluation produced identical input tensors, raw head probabilities and binary masks across all 658 primary validation images. All 15 metrics and the selection score matched the saved reference (`docs/g3_experiment_A_results.md`) exactly. This comparison covers segmentation before HUD post-processing. The [inference tests](twin/tests/test_inference.py) cover checkpoint selection, overrides, preprocessing, precision and invalid logits without requiring trained weights.

The evaluator returns a metric dictionary and prints the results. The trainer records the same metrics in checkpoint metadata and `train_log.csv` at validation, with `eval_precision=fp32` in the CSV. Each metric uses confusion counts over all labelled pixels in its domain. Void pixels are excluded.

| Target | Metric keys |
| --- | --- |
| BDD drivable | `bdd_da_{miou,iou,precision,recall,pixel_accuracy}` |
| IDD drivable | `idd_da_{miou,iou,precision,recall,pixel_accuracy}` |
| BDD lane markings | `bdd_ll_{iou,precision,recall}` |
| BDD ego lane (v2 and v2lf) | `bdd_ego_{miou,iou}` |

IoU, precision and recall refer to the foreground. mIoU averages background and foreground IoU. The checkpoint score remains the mean of BDD drivable mIoU and BDD lane IoU. To score the semantic holdout separately, append `--data-dir data/processed/g3/val_semantic`. This reports semantic road metrics only and cannot select a checkpoint.

### Reproduce the inference checks

Run from `project/` in the project environment. The first command runs the regular tests with local fixtures. The second runs the [I7 integration tests](twin/tests/inference_regression.py) with the original Experiment A checkpoint and g3 validation split.

```powershell
python -B -m unittest discover -s twin/tests
python -B -m unittest -v twin.tests.inference_regression
```

The second command checks the checkpoint and manifest hashes before inference. It expects the reference CUDA environment for exact numeric comparisons, exercises CPU inference separately and runs the full `demo` wrapper including its benchmark. Generated test media go into temporary directories. See the I7 results and limitations (`docs/g3_inference_regression.md`).

### Semantic road holdout

The V1 audit and five-checkpoint comparison (`docs/g3_v1_semantic_holdout.md`) score 941 semantic-only BDD frames separately from the 658 primary validation images. Run from the project root with fresh output paths. The raw audit requires the original local datasets and training pseudo-labels.

```powershell
python -B -m twin.src.utils.v1_audit outputs/v1_repeat/audit.json
if ($LASTEXITCODE -ne 0) { throw "V1 audit failed" }
python -B twin/src/evaluate_semantic.py outputs/v1_repeat/results.json --device cuda
```

### Condition-specific evaluation

For A and LR5 see updated condition and video validation (`docs/g3_v1_v3_er.md`). See earlier V2 results and reproduction commands (`docs/g3_v2_conditions.md`) and the complete condition tables (`docs/g3_v2_tables.md`) for matched Experiment A and LF2 results on primary BDD, IDD-Lite and the separate semantic holdout.

### Video consistency

See V3 temporal stability and reproduction (`docs/g3_v3_temporal.md`), individual clip results (`docs/g3_v3_tables.md`) and the source manifest (`docs/g3_v3_clips.csv`). The earlier audit compares its original guidance policy with EMA disabled on the same ordered predictions and reports reversals across gaps separately.

For the current video policy see TR1–TR6 temporal regression results (`docs/g3_tr_temporal.md`). The historical V3 capture command retains the earlier transition policy for reproducibility.

### Indian-road lane ground truth

See the V4.1–V4.3 annotation and correspondence audit (`docs/g3_v4_annotation_audit.md`). The 204 IDD-Lite validation frames still require verified human lane labels. Their empty lane arrays represent missing annotations.

### Benchmarking

See [the quickstart](#quickstart) for both real-input modes and O8–O9 (`docs/g3_o8_o9.md`) for the final comparison. Checkpoint mode defaults to 64 inputs, ten warm-up forwards and three blocks of 50 resident forwards. It measures preprocessing and model execution. Pipeline mode additionally measures segmentation, guidance, drawing and video I/O. Both report latency percentiles and memory. Architecture mode uses synthetic tensors.

- Use `--amp` only for experimental CUDA checkpoint or pipeline benchmarks. Direct inference, wrapper and scoring remain FP32.
- Use `--er-guidance` on direct inference or pipeline benchmarks for complete ER. The separate video flag `--stable-promotion` enables only part of this policy.
- CUDA inference and benchmark CLIs default to one PyTorch CPU thread. Override with `--cpu-threads N`. CPU execution retains its existing setting by default.
- O6–O7 (`docs/g3_o6_o7.md`) measured optional ordered video queues. Direct video inference, wrapper video inference and pipeline benchmarks accept `--decode-depth` and `--encode-depth` from 0 through 4. Both default to 0. For offline throughput try `--encode-depth 1`. Queueing can increase latency. The wrapper's separate checkpoint benchmark does not time these queues.

---

## 5. Train Manually

Optional research workflow. A–D and LR5 are complete. Never reuse the reference run directory. Training defaults enable semantic supervision, so explicitly disable it and pseudo-lanes to reproduce A.

### g3 semantic supervision

Both `twin/src/train.py` and the TwinDrive `train` and `full` modes in `run_pipeline.py` accept these options. The separate `--arch base` model has its own training code.

| Option | Eligible training images | Semantic-only road weight |
|---|---:|---:|
| `--no-semantic` or `--semantic-weight 0` | 4,379 | Excluded before subsetting and shuffling |
| `--semantic-weight 0.25` (default) | 7,914 | 0.25 |
| `--semantic-weight 1` | 7,914 | 1.0 |

In each batch, the road loss is the weighted sum of per-image masked BCE plus Dice divided by the sum of weights of images with valid road pixels. Full BDD and IDD have weight 1. A semantic-only batch therefore gives the ordinary mean. An all-void batch contributes zero. Semantic-only examples never supervise lane or ego targets. Validation and checkpoint selection stay unchanged. No dataset rebuild is needed to switch modes.

The baseline excludes 3,535 semantic-only images from the loader. At batch size 8, the baseline has 548 batches per full epoch and the weighted run has 990. For the experiment design, see the annotation audit (`docs/semantic_road_audit.md`).

Direct training defaults to `twin/weights_baseline` for zero weight and `twin/weights` otherwise. The pipeline appends `_baseline` to its usual `twin/weights_<arch>_run` directory for zero weight. Choose a fresh `--out-dir` for manual runs or a unique `--run-name` suffix in the pipeline. Fresh runs refuse nonempty output directories.

### g3 lane supervision

Both entry points default to IDD road supervision only, even when the YOLOP folder exists. Use these independent settings with the same architecture and training recipe. Start each comparison from fresh weights.

| Experiment | Flags | Training images | IDD lane masks |
|---|---|---:|---:|
| A · Clean baseline | `--no-semantic --no-pseudo-lanes` | 4,379 | 0 |
| B · Semantic road only | `--semantic-weight 0.25 --no-pseudo-lanes` | 7,914 | 0 |
| C · YOLOP only | `--no-semantic --yolop --pseudo-weight 0.25` | 4,379 | 417 |
| D · Combined | `--semantic-weight 0.25 --yolop --pseudo-weight 0.25` | 7,914 | 417 |

`--yolop` selects the reviewed folder at relative weight 0.25. Override with `--pseudo-weight W`. Zero disables the teacher. The pipeline generates missing masks only in `full` mode with YOLOP enabled. Direct `--pseudo-lanes` without a directory retains the older self-training teacher and its 0.5 default. The pipeline supports YOLOP only.

The [lane exclusion list](twin/src/utils/yolop_exclude_train.txt) suppresses lane loss on 132 reviewed IDD frames. They and 854 all-ignore frames return an ignored lane tensor and zero lane weight. All 1,403 IDD road targets are preserved. The list applies only to YOLOP. Switching experiments requires no rebuild. The review (`outputs/yolop_audit/lane_review/README.md`) explains the criteria.

The 417 reviewed masks are eligible before augmentation. If a transformed YOLOP mask has no visible lane pixels, the loader sets its lane weight to zero and marks every lane pixel as ignored for that view. The road target stays active. A later view of the same image can still contribute lane supervision. Human-labelled BDD negatives and self-training masks keep their existing behavior. This check runs in memory and leaves the stored masks unchanged.

Default output folders gain a teacher and weight suffix such as `_yolop_0.25` when enabled. Resuming requires the same teacher settings and YOLOP exclusion list. Choose fresh paths for repeated runs.

### Comparing the four g3 experiments

Use the g3 acceptance criteria and experiment protocol (`docs/g3_experiment_protocol.md`) for the preflight checks, four launch commands, output directories, resume instructions and decision table. Start A–D from fresh v2lf weights using fixed task weighting and zero loader workers on the tested laptop.

Select the earliest maximum of `(bdd_da_miou + bdd_ll_iou) / 2` in each run. A candidate must beat A's score. Relative to A, allow at most 0.50 percentage points of loss each on BDD road mIoU and lane IoU, and 1.00 point each on IDD road mIoU, BDD ego mIoU, BDD road precision, lane precision and lane recall. B must improve BDD road mIoU, C must improve BDD lane IoU, and D must preserve or improve both. Choose the highest-scoring passing candidate or retain A if none pass. These criteria govern the comparison after training. The trainer's checkpoint selection remains unchanged.

For a controlled comparison, use the same v2lf recipe, initial seed, batch size and number of successful optimizer updates in every row above. The reference settings are `--batch-size 8 --seed 42 --max-updates 5480 --val-every-updates 548`. The budget matches ten baseline epochs without AMP skips. The semantic runs finish partway through epoch six in that case. Each run gets ten validation opportunities. The cosine schedule advances only on successful updates. Validation also runs at the final update if the budget ends between intervals.

Omitting `--max-updates` retains epoch-based scheduling and validation. The pipeline defaults to 10 epochs and the direct trainer to 30. For example, the following **starts training** when run from `project/`.

```powershell
python run_pipeline.py --mode train --arch v2lf --no-semantic --no-pseudo-lanes --batch-size 8 --workers 0 --seed 42 --max-updates 5480 --val-every-updates 548 --run-name A_repeat01 --output-dir twin/outputs/g3_A_repeat01
```

The sampler uses a reproducible permutation for every epoch. Augmentations depend on the seed, epoch, sample index and filename so worker prefetch cannot move the saved position. Hardware and numerical kernels can still affect results.

**Reading the log.** Each `train_log.csv` row covers the epoch through the recorded batch. Use the last row per epoch for exposure totals, including any partial final epoch. `updates` and `skipped_updates` are cumulative across epochs. `first_lr` and `lr` give the first and most recent successful rates in that epoch. The training statistics include all consumed batches, including AMP skips. Validation columns stay empty at epoch boundaries between scheduled validations.

Each head reports weighted mean loss, eligible images, valid pixels and weight sum over the reporting period, both overall and by domain. For example, `train_idd_lane_weight` counts the IDD lane weight after masking. A zero denominator gives zero reported loss. Training still uses the original minibatch objective. The fixed-weight validation total sums the global head means. Selection uses the mean of BDD road mIoU and BDD lane IoU. Lane precision, recall, IDD road and BDD ego metrics are also logged. The semantic holdout stays separate.

**Resuming.** The trainer writes `run.json` at startup and atomically replaces `latest_model.pth` at validation and epoch boundaries. An interruption propagates to the pipeline. Work after the last saved boundary is replayed. Before the first checkpoint, use a fresh run directory. To resume, invoke `twin/src/train.py` with the original training options and `--resume <original-directory>/latest_model.pth`. The directory is inferred. For pipeline runs, use the trainer arguments printed by the pipeline. Omit `--init-weights` when resuming. The run ID, recipe, runtime versions, dataset manifest and enabled pseudo-mask and review hashes must match. Use older checkpoints for evaluation or as explicit initial weights in a new run.

### Task weighting

The default `--task-weighting fixed` still sums the original masked head losses. Keep this setting for the A–D comparison. The optional `--task-weighting uncertainty` mode in `twin/src/train.py` learns one log variance per head. A head contributes both its scaled loss and its log-variance term only when its effective label weight is positive after masking. Fractional supervision counts. A perfectly predicted, labelled task still participates.

With learned weighting, an absent head's log variance and AdamW state stay unchanged. A batch with no supervised targets skips the optimizer step and counts as a skipped update. Training and validation summaries use the coverage of the entire reporting period. Older uncertainty checkpoints with one shared log-variance vector can supply model weights via `--init-weights`. Exact resume requires the new per-task optimizer state. Fixed-weight checkpoints keep their existing format.

### Training options

Each run writes `best_model.pth` (best on (BDD drivable mIoU + BDD lane IoU) / 2), `latest_model.pth` (for resuming) and `train_log.csv` to `--out-dir`.

| Option | Meaning |
|---|---|
| `--arch v1 \| v2 \| v2lf` | model (v2lf = v2 with a full-resolution lane head; recommended) |
| `--epochs N` | cosine schedule in epochs, mutually exclusive with `--max-updates` |
| `--max-updates N`, `--val-every-updates K` | successful update budget and validation interval (default 548 in update mode) |
| `--seed N` | model, loader and augmentation seed (default 42) |
| `--batch-size 8`, `--lr 5e-4` | defaults |
| `--workers N` | data-loading processes (use 0 for the tested Windows configuration) |
| `--geometric-aug` | random scale / shift / rotate |
| `--lane-loss dice \| tversky`, `--tversky-alpha`, `--tversky-beta` | overlap term of the lane loss (α weights false positives) |
| `--lane-overlap-weight`, `--lane-focal-gamma` | lane Dice/Tversky weight; focal BCE strength (0 = plain BCE) |
| `--task-weighting fixed \| uncertainty` | how the task losses are combined |
| `--pseudo-lanes --pseudo-dir <folder> --pseudo-weight w` | supervise IDD lanes with pseudo-labels |
| `--init-weights ckpt` | fine-tune from a checkpoint |
| `--resume path/to/latest_model.pth` | continue an interrupted g3 run with the same recipe |
| `--max-train-samples N --max-val-samples N` | quick smoke tests |

Training duration depends on the dataset, hardware and update budget. Use the run logs for timing and prevent sleep during long jobs.

---

## 6. Baseline (TwinLiteNet)

Run these from inside `base_paper/`. They expect `base_paper/data/bdd100k/{images,segments,lane}/{train,val}` (junctions or links to the `datasets/` folders). See `base_paper/README.md`.

```bash
cd base_paper
```
```bash
python train.py --max_epochs 3 --num_workers 4 --batch_size 16 --savedir ./test_
```
Then, from the repo root, score it with the same evaluator as TwinDrive:
```bash
python twin/src/evaluate.py --arch base --weights base_paper/test_/model_2.pth
```
