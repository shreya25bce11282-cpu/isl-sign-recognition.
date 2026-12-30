"""
demo.py : live webcam demo.

    python demo.py --model runs/main/model.pt

Controls:  SPACE = start recording a sign, SPACE again = stop and recognise it.   q = quit
Add --auto to try the experimental mode that keeps guessing from the last 3 seconds.
"""
import argparse
import collections
import time

import cv2
import numpy as np
import torch
import mediapipe as mp

from extract_keypoints import frame_points
from model import load_model, clip_to_tensor

mp_h = mp.solutions.holistic
mp_d = mp.solutions.drawing_utils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/main/model.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--min_conf", type=float, default=0.4, help="below this we show 'not sure'")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.model, device)
    classes = ck["classes"]

    def classify(frames):
        x = clip_to_tensor(np.stack(frames), ck["face"], ck["T"]).to(device)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].cpu().numpy()
        top = np.argsort(-p)[:3]
        return [(classes[i], float(p[i])) for i in top]

    cap = cv2.VideoCapture(a.camera)
    recording, frames, result = False, [], None
    buf = collections.deque()                     # (time, points) for --auto mode
    last_auto = 0.0

    with mp_h.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            # note: no mirror flip on purpose, the model was trained on un-mirrored videos
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pts = frame_points(res)

            for lm, con in ((res.pose_landmarks, mp_h.POSE_CONNECTIONS),
                            (res.left_hand_landmarks, mp_h.HAND_CONNECTIONS),
                            (res.right_hand_landmarks, mp_h.HAND_CONNECTIONS)):
                mp_d.draw_landmarks(frame, lm, con)

            now = time.time()
            if a.auto:
                buf.append((now, pts))
                while buf and now - buf[0][0] > 3.0:
                    buf.popleft()
                if now - last_auto > 0.7 and len(buf) >= 15:
                    last_auto = now
                    seen = np.mean([np.abs(p[33:75]).sum() > 0 for _, p in buf])   # hands visible?
                    result = classify([p for _, p in buf]) if seen > 0.4 else None
            elif recording:
                frames.append(pts)

            # ---- on-screen text
            h, w = frame.shape[:2]
            if recording:
                cv2.circle(frame, (25, 25), 10, (0, 0, 255), -1)
                cv2.putText(frame, f"REC {len(frames)} frames (SPACE to stop)", (45, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif not a.auto:
                cv2.putText(frame, "SPACE = start recording a sign", (15, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if result:
                best, conf = result[0]
                title = best if conf >= a.min_conf else "not sure"
                cv2.rectangle(frame, (0, h - 110), (w, h), (0, 0, 0), -1)
                cv2.putText(frame, f"{title}  ({100*conf:.0f}%)", (15, h - 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                alt = "  |  ".join(f"{n} {100*c:.0f}%" for n, c in result[1:])
                cv2.putText(frame, "next: " + alt, (15, h - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("ISL recognition demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not a.auto:
                if not recording:
                    recording, frames, result = True, [], None
                else:
                    recording = False
                    if len(frames) >= 10:
                        result = classify(frames)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
