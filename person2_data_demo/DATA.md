# Data preparation

- Dataset: INCLUDE-50 (subset of INCLUDE, AI4Bharat). Videos are not in this repo (too large).
- Who holds the videos: (teammate name)
- Folder layout: dataset/<sign name>/<video>.mp4
- Extraction command: python extract_keypoints.py --videos dataset --out keypoints --workers 4 --stride 2
- Output: keypoints/<sign>/<video>.npy, shape (frames, 105, 2)
- Status: (for example "12 of 50 signs done")
- Download link for the skeleton files: (Google Drive link, add when ready)