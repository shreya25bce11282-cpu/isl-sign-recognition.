import cv2
import numpy as np
import mediapipe as mp

VIDEO_IN = "sample.mp4"                  # the video we read
VIDEO_OUT = "sample_side_by_side.mp4"    # new video we create
NUMBERS_OUT = "sample_keypoints.npy"     # the skeleton numbers we save

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils

def to_array(landmarks, n_points):
    # turns detected points into numbers; if nothing detected, fills with zeros
    if landmarks is None:
        return np.zeros((n_points, 2))
    return np.array([[p.x, p.y] for p in landmarks.landmark])

cap = cv2.VideoCapture(VIDEO_IN)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# the new video is twice as wide: original on the left, skeleton on the right
writer = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * 2, h))

all_frames = []   # skeleton numbers of every frame go in this list

with mp_holistic.Holistic(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as holistic:
    while True:
        ok, frame = cap.read()
        if not ok:
            break                                # video finished

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)          # find the skeleton

        # draw the skeleton on a black picture
        canvas = np.zeros_like(frame)
        mp_draw.draw_landmarks(canvas, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_draw.draw_landmarks(canvas, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(canvas, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        writer.write(np.hstack([frame, canvas])) # put the two pictures side by side

        # 33 body points + 21 left hand points + 21 right hand points = 75 points
        pose = to_array(results.pose_landmarks, 33)
        left = to_array(results.left_hand_landmarks, 21)
        right = to_array(results.right_hand_landmarks, 21)
        all_frames.append(np.concatenate([pose, left, right]))

cap.release()
writer.release()

data = np.stack(all_frames)
np.save(NUMBERS_OUT, data)
print("Saved! Shape:", data.shape)
print("Meaning:", data.shape[0], "frames,", data.shape[1], "points per frame,", data.shape[2], "numbers per point")