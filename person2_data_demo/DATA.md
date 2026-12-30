# Data preparation

- Dataset: INCLUDE-50 (subset of INCLUDE, AI4Bharat). Videos are not in this repo (too large).
- Who holds the videos: a team member
- Folder layout: dataset/<sign name>/<video>.mp4
- Extraction command: python extract_keypoints.py --videos dataset --out keypoints --workers 4 --stride 2
- Output: keypoints/<sign>/<video>.npy, shape (frames, 105, 2)
- Status: full dataset not converted yet
- Download link for the skeleton files: to be added
