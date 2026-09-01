import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
import time
import os

# ==============================================================================
# CONFIGURATION & HYPERPARAMETERS
# ==============================================================================
# Path to dlib's pre-trained 68-point landmark predictor
LANDMARK_PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

# Thresholds for Eye Aspect Ratio (EAR) blink detection
# When eyes close, vertical distance drops while horizontal distance remains constant.
EAR_THRESHOLD = 0.21        # EAR below 0.21 indicates closed eye
EAR_CONSEC_FRAMES = 2       # Must remain closed for >= 2 consecutive frames to count as a blink

# Liveness state machine rules
REQUIRED_BLINKS = 2         # Must perform 2 distinct blinks to pass
TIMEOUT_SECONDS = 10.0      # Must complete 2 blinks within 10 seconds

# dlib 68-point landmark indices for Left and Right Eyes (0-indexed)
# Left Eye points: 36, 37, 38, 39, 40, 41
# Right Eye points: 42, 43, 44, 45, 46, 47
LEFT_EYE_INDICES = list(range(36, 42))
RIGHT_EYE_INDICES = list(range(42, 48))


def calculate_ear(eye_landmarks: np.ndarray) -> float:
    """
    Calculates the Eye Aspect Ratio (EAR) for a single eye given its 6 landmark points.
    
    Whiteboard Defense:
    - eye_landmarks consists of 6 (x, y) coordinates: P1 through P6.
    - P1 (idx 0) and P4 (idx 3) define the horizontal corners of the eye.
    - P2 (idx 1), P6 (idx 5) define vertical distance 1.
    - P3 (idx 2), P5 (idx 4) define vertical distance 2.
    
    Formula:
        EAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||)
        
    Why this works:
    - When open, vertical distance is high -> EAR ~ 0.30+
    - When blinking, vertical distance drops near 0 -> EAR < 0.21
    """
    # Vertical distances between upper and lower eyelids
    v1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    v2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])

    # Horizontal distance between eye corners
    h = dist.euclidean(eye_landmarks[0], eye_landmarks[3])

    # Avoid division by zero
    if h == 0:
        return 0.0

    # Compute ratio
    ear = (v1 + v2) / (2.0 * h)
    return ear


def main():
    # 1. Load Landmark Predictor and dlib Face Detector
    if not os.path.exists(LANDMARK_PREDICTOR_PATH):
        raise FileNotFoundError(
            f"Landmark model missing: {LANDMARK_PREDICTOR_PATH}. "
            "Download shape_predictor_68_face_landmarks.dat before running."
        )

    print("[INFO] Loading dlib HOG face detector and shape predictor...")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(LANDMARK_PREDICTOR_PATH)

    # 2. Initialize Camera Loop & Liveness Variables
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam could not be accessed.")
        return

    # Tracking state
    blink_counter = 0            # Number of consecutive frames EAR < threshold
    total_blinks = 0             # Total confirmed blinks in current test
    start_time = None            # Time tracking window starts
    liveness_status = "PENDING"  # PENDING | PASSED | FAILED
    failure_reason = ""

    print("[INFO] Starting Blink Liveness Test. Prompt: Blink twice in 10s.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)
        current_time = time.time()

        # Start timer when face is first detected
        if start_time is None and len(faces) > 0 and liveness_status == "PENDING":
            start_time = current_time

        # Calculate time remaining
        elapsed_time = (current_time - start_time) if start_time else 0.0
        time_left = max(0.0, TIMEOUT_SECONDS - elapsed_time)

        # Process detections
        for face in faces:
            # Draw bounding box for context
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            box_color = (0, 255, 0) if liveness_status == "PASSED" else (0, 0, 255) if liveness_status == "FAILED" else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            if liveness_status == "PENDING":
                # Extract 68 landmark coordinates
                shape = predictor(gray, face)
                landmarks = np.array([[p.x, p.y] for p in shape.parts()])

                # Extract eye landmarks
                left_eye = landmarks[LEFT_EYE_INDICES]
                right_eye = landmarks[RIGHT_EYE_INDICES]

                # Compute EAR for both eyes
                left_ear = calculate_ear(left_eye)
                right_ear = calculate_ear(right_eye)
                avg_ear = (left_ear + right_ear) / 2.0

                # Draw landmark points on eyes (visual verification)
                for (x, y) in np.vstack((left_eye, right_eye)):
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                # Blink Detection Logic State Machine
                if avg_ear < EAR_THRESHOLD:
                    blink_counter += 1
                else:
                    # Eye reopened: check if the sequence met minimum frame duration
                    if blink_counter >= EAR_CONSEC_FRAMES:
                        total_blinks += 1
                        print(f"[EVENT] Blink detected! Count: {total_blinks}/{REQUIRED_BLINKS}")
                    blink_counter = 0

                # Check pass condition
                if total_blinks >= REQUIRED_BLINKS:
                    liveness_status = "PASSED"
                    print("[RESULT] Liveness Layer 1: PASSED (Blink check successful)")

        # Timeout Check
        if liveness_status == "PENDING" and start_time and elapsed_time >= TIMEOUT_SECONDS:
            liveness_status = "FAILED"
            failure_reason = "Blink Timeout (Static Photo Suspected)"
            print(f"[RESULT] Liveness Layer 1: FAILED ({failure_reason})")

        # Telemetry and Instructions Overlay
        cv2.putText(frame, "Liveness Layer 1: Blink Verification", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if liveness_status == "PENDING":
            cv2.putText(frame, f"Prompt: BLINK {REQUIRED_BLINKS} TIMES", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Blinks: {total_blinks} / {REQUIRED_BLINKS} | Time: {time_left:.1f}s", (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        elif liveness_status == "PASSED":
            cv2.putText(frame, "STATUS: PASSED (REAL FACE)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, f"STATUS: REJECTED ({failure_reason})", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "Press 'r' to reset test | Press 'q' to quit", (15, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Task 2: Liveness Layer 1 - Blink Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            # Reset test state manually
            total_blinks = 0
            blink_counter = 0
            start_time = None
            liveness_status = "PENDING"
            failure_reason = ""
            print("[INFO] Test state reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()