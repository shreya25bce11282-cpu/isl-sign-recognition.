"""
extract_keypoints.py : turn sign videos into skeleton files.

Expected folder layout (one folder per sign, the folder name is the label):
    dataset/
        Dog/      video1.mp4  video2.mp4 ...
        Cat/      ...
Output: one .npy per video, shape (frames, 105, 2), see skeleton.py

Run:  python extract_keypoints.py --videos dataset --out keypoints --workers 4
Safe to stop and run again: videos that are already done are skipped.
"""
import argparse
import os
import re
import time
from multiprocessing import Pool

import cv2
import numpy as np
import mediapipe as mp

from skeleton import FACE_IDS

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def clean_label(name):
    """'12. Dog' -> 'Dog'"""
    return re.sub(r"^\s*\d+[\.\-_\s]*", "", name).strip() or name


def _xy(landmark_list, n=None, ids=None):
    """MediaPipe landmarks -> (k, 2) array; zeros if the body part was not found."""
    k = len(ids) if ids is not None else n
    if landmark_list is None:
        return np.zeros((k, 2), np.float32)
    pts = landmark_list.landmark
    if ids is None:
        return np.array([[p.x, p.y] for p in pts], np.float32)
    return np.array([[pts[i].x, pts[i].y] for i in ids], np.float32)


def frame_points(results):
    """One MediaPipe Holistic result -> (105, 2) array (pose, left hand, right hand, face)."""
    return np.concatenate([
        _xy(results.pose_landmarks, n=33),
        _xy(results.left_hand_landmarks, n=21),
        _xy(results.right_hand_landmarks, n=21),
        _xy(results.face_landmarks, ids=FACE_IDS),
    ])


def process_one(task):
    path, out_path, stride, max_width = task
    try:
        cap = cv2.VideoCapture(path)
        frames, i = [], 0
        # a fresh tracker per video, so one video never affects the next
        with mp.solutions.holistic.Holistic(
                model_complexity=1, min_detection_confidence=0.5,
                min_tracking_confidence=0.5) as holistic:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                i += 1
                if (i - 1) % stride:
                    continue
                h, w = frame.shape[:2]
                if w > max_width:                      # smaller frames = much faster
                    frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
                res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(frame_points(res))
        cap.release()
        if len(frames) < 8:
            return path, "too short (less than 8 frames)"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.save(out_path, np.stack(frames).astype(np.float32))
        return path, None
    except Exception as e:                             # keep going if one video is broken
        return path, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="folder with one sub-folder per sign")
    ap.add_argument("--out", default="keypoints")
    ap.add_argument("--workers", type=int, default=2, help="parallel processes")
    ap.add_argument("--stride", type=int, default=1, help="2 = use every 2nd frame (2x faster)")
    ap.add_argument("--max_width", type=int, default=640)
    args = ap.parse_args()

    tasks = []
    for root, _, files in os.walk(args.videos):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXT):
                rel = os.path.relpath(root, args.videos)
                label = "unlabeled" if rel == "." else clean_label(os.path.basename(root))
                out = os.path.join(args.out, label, os.path.splitext(f)[0] + ".npy")
                if not os.path.exists(out):
                    tasks.append((os.path.join(root, f), out, args.stride, args.max_width))
    print(f"{len(tasks)} videos to process")
    if not tasks:
        return

    t0, failed = time.time(), []
    with Pool(args.workers) as pool:
        for n, (path, err) in enumerate(pool.imap_unordered(process_one, tasks), 1):
            if err:
                failed.append((path, err))
                print("FAILED:", path, err)
            if n % 10 == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"{n}/{len(tasks)} done, {el/60:.1f} min elapsed, "
                      f"about {el/n*(len(tasks)-n)/60:.1f} min left")
    print("finished,", len(failed), "failed")


if __name__ == "__main__":
    main()
