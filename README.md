# ISL sign recognition

## Status (Review 1)

| Part | Status |
|---|---|
| Webcam and video to skeleton | Done |
| OpenHands LSTM checkpoint on full INCLUDE test set | 50.86% (below the paper, being checked) |
| Our pipeline (extraction, ST-GCN training, evaluation, demo) | Written, not yet trained on real data |
| Experiments and live recognition demo | Planned |


Videos -> skeleton points (MediaPipe) -> ST-GCN model (PyTorch) -> results, analysis, live webcam demo.

## 0. Setup (once)

Use the same Python 3.11 environment that already runs your webcam script, then add two libraries:

```
cd path\to\isl_project
..\isl_demo\env\Scripts\Activate.ps1        (or wherever your env is)
pip install torch matplotlib
```

Do not upgrade numpy or mediapipe (keep mediapipe 0.10.21, numpy below 2).

## 1. Put the videos in folders

One folder per sign, folder name = sign name:

```
dataset\
    Dog\   a.mp4  b.mp4 ...
    Cat\   ...
```

For INCLUDE-50 copy only the 50 sign folders you used in Exhibition 1.
Names like "12. Dog" are cleaned to "Dog" automatically.

## 2. Videos -> skeleton files (slow, run once)

```
python extract_keypoints.py --videos dataset --out keypoints --workers 4 --stride 2
```

- It prints a time estimate. It can be stopped and restarted, finished videos are skipped.
- `--stride 2` uses every 2nd frame, which halves the time. Use `--workers` = number of CPU cores minus 1.
- Check afterwards: `keypoints\` should contain one folder per sign with .npy files.

## 3. Train the main model

```
python train.py --keypoints keypoints --out runs\main --face 1 --aug 1
```

CPU is fine but slow. If it is too slow add `--width 32 --epochs 40`.
It prints validation accuracy every 5 epochs and the final TEST accuracy at the end.
It saves `runs\main\model.pt`, the exact train/val/test split (`splits.json`) and test predictions.

## 4. Honest analysis (confusion matrix, worst signs)

```
python evaluate.py --run runs\main
```

## 5. Results table for the report

```
python experiments.py --keypoints keypoints --grid quick     (test first)
python experiments.py --keypoints keypoints --grid full      (for the report)
```

Gives `results.csv`, `fewshot_curve.png` and a markdown table: accuracy with 3, 5, 10 and all
videos per sign, with and without the face points, with and without augmentation.
Run it overnight. It can be stopped and continued.

## 6. Live demo

```
python demo.py --model runs\main\model.pt
```

SPACE starts a recording, SPACE again stops it and shows the guess with its top-3.
Sign slowly, face the camera, keep both hands and shoulders in the frame, good light on your face.

## What to write in the report (limits that must be stated)

- The split is a random stratified split. If the same signers appear in train and test, results are
  optimistic. If you get the official INCLUDE train/test list, save it as JSON
  (`{"train": ["Dog/a.npy", ...], "val": [...], "test": [...]}`) and pass `--split_json`.
- Single signs only, not sentences. Small data, few signers.
- Report the numbers you actually got, with the mean and spread over seeds from `experiments.py`.
- This model is trained from scratch. It is not the OpenHands pretrained model, so do not compare
  it directly with the OpenHands numbers.

## Files

| file | job |
|---|---|
| skeleton.py | point layout, normalisation, augmentation, body graph, splits (no PyTorch) |
| extract_keypoints.py | videos to skeleton files |
| model.py | dataset and the ST-GCN network |
| train.py | training and testing |
| experiments.py | few-video and ablation experiments, plot and table |
| evaluate.py | confusion matrix, per-sign accuracy, most confused pairs |
| demo.py | live webcam demo |
