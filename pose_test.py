import sys
import time
import cv2
import mediapipe as mp

vision = mp.tasks.vision

options = vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="pose_landmarker_lite.task"),
    running_mode=vision.RunningMode.VIDEO,
)

# Arms, torso and legs, as pairs of landmark indices
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    sys.exit(f"Could not open video source: {source}")

start = time.monotonic()

with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.monotonic() - start) * 1000)
        result = landmarker.detect_for_video(image, timestamp_ms)

        h, w = frame.shape[:2]
        for pose in result.pose_landmarks:
            points = [(int(p.x * w), int(p.y * h)) for p in pose]
            for a, b in CONNECTIONS:
                cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
            for point in points:
                cv2.circle(frame, point, 4, (0, 255, 0), -1)

        cv2.imshow("Pose test (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
