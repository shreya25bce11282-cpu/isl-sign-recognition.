import cv2
import mediapipe as mp

mp_holistic = mp.solutions.holistic        # MediaPipe's body + hands + face tracker
mp_draw = mp.solutions.drawing_utils       # helper that draws dots and lines

cap = cv2.VideoCapture(0)                  # 0 = your default webcam

with mp_holistic.Holistic(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ok, frame = cap.read()             # read one frame from the camera
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe wants RGB, OpenCV gives BGR
        results = holistic.process(rgb)                # find the skeleton in this frame

        # draw body, left hand and right hand on top of the camera image
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_draw.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        cv2.imshow("Skeleton", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):          # press q to quit
            break

cap.release()
cv2.destroyAllWindows()