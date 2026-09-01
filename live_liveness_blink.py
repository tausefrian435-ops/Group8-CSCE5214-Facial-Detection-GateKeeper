import cv2
import numpy as np
import time
import os

# ==============================================================================
# CONFIGURATION & PATHS
# ==============================================================================
# ResNet SSD Model Files (Primary Face Detector)
MODEL_PROTO = "Resnet_SSD_deploy.prototxt"
MODEL_WEIGHTS = "Res10_300x300_SSD_iter_140000.caffemodel"
CONFIDENCE_THRESHOLD = 0.5

# OpenCV Haar Cascade for Eye Detection
# Using cv2.data.haarcascades ensures it loads directly from installed OpenCV
EYE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_eye.xml"

# Liveness Rules
REQUIRED_BLINKS = 2
TIMEOUT_SECONDS = 10.0
MIN_CLOSED_FRAMES = 1  # Minimum consecutive frames without detected eyes to register closure
MIN_OPEN_FRAMES = 2    # Minimum consecutive frames with detected eyes to establish baseline state


def load_resources():
    """Loads ResNet SSD DNN and Haar Eye Cascade Classifier."""
    if not os.path.exists(MODEL_PROTO) or not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(
            f"ResNet SSD model files missing: '{MODEL_PROTO}' or '{MODEL_WEIGHTS}'"
        )

    net = cv2.dnn.readNetFromCaffe(MODEL_PROTO, MODEL_WEIGHTS)
    
    eye_cascade = cv2.CascadeClassifier(EYE_CASCADE_PATH)
    if eye_cascade.empty():
        raise FileNotFoundError(f"Failed to load Haar eye cascade from {EYE_CASCADE_PATH}")

    return net, eye_cascade


def main():
    try:
        net, eye_cascade = load_resources()
        print("[INFO] ResNet SSD and OpenCV Haar Eye Cascade loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    # Liveness State Machine Variables
    eye_state = "UNKNOWN"    # "OPEN" | "CLOSED" | "UNKNOWN"
    open_frame_count = 0
    closed_frame_count = 0
    total_blinks = 0
    
    start_time = None
    liveness_status = "PENDING"  # "PENDING" | "PASSED" | "FAILED"
    failure_reason = ""

    print("[INFO] Starting OpenCV-Only Blink Liveness Test (No dlib required).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current_time = time.time()

        # 1. Detect Face via ResNet SSD
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0, (300, 300),
            (104.0, 177.0, 123.0),
            swapRB=False, crop=False
        )
        net.setInput(blob)
        detections = net.forward()

        face_box = None
        max_conf = 0.0

        # Find highest confidence face detection
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > CONFIDENCE_THRESHOLD and confidence > max_conf:
                max_conf = confidence
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                face_box = box.astype("int")

        # Start timeout clock once face is detected
        if face_box is not None and start_time is None and liveness_status == "PENDING":
            start_time = current_time

        elapsed_time = (current_time - start_time) if start_time else 0.0
        time_left = max(0.0, TIMEOUT_SECONDS - elapsed_time)

        # 2. Process Eye State Machine
        if face_box is not None:
            startX, startY, endX, endY = face_box
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)

            # Draw Face Bounding Box
            box_color = (0, 255, 0) if liveness_status == "PASSED" else (0, 0, 255) if liveness_status == "FAILED" else (0, 255, 255)
            cv2.rectangle(frame, (startX, startY), (endX, endY), box_color, 2)

            if liveness_status == "PENDING":
                # Extract Upper Half Face Region of Interest (ROI) for Eyes
                # Upper 55% of the face region contains eyes; excluding mouth/chin avoids false positives
                roi_h = int((endY - startY) * 0.55)
                roi_gray = gray[startY:startY + roi_h, startX:endX]
                roi_color = frame[startY:startY + roi_h, startX:endX]

                # Draw ROI border (dashed visual reference)
                cv2.rectangle(frame, (startX, startY), (endX, startY + roi_h), (255, 255, 0), 1)

                # Detect Eyes in ROI using Haar Cascade
                # scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
                eyes = eye_cascade.detectMultiScale(
                    roi_gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(20, 20)
                )

                # Visualize detected eyes inside ROI
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

                eyes_detected = len(eyes) > 0

                # State Machine Transition Logic
                if eyes_detected:
                    open_frame_count += 1
                    
                    # If eyes were closed and are now open again, complete the blink transition
                    if eye_state == "CLOSED" and closed_frame_count >= MIN_CLOSED_FRAMES:
                        total_blinks += 1
                        print(f"[EVENT] Blink Registered! Count: {total_blinks}/{REQUIRED_BLINKS}")

                    if open_frame_count >= MIN_OPEN_FRAMES:
                        eye_state = "OPEN"
                        closed_frame_count = 0
                else:
                    closed_frame_count += 1
                    if closed_frame_count >= MIN_CLOSED_FRAMES and eye_state == "OPEN":
                        eye_state = "CLOSED"
                        open_frame_count = 0

                # Check Pass Condition
                if total_blinks >= REQUIRED_BLINKS:
                    liveness_status = "PASSED"
                    print("[RESULT] Liveness Layer 1: PASSED (Blink check successful)")

        # 3. Timeout Check
        if liveness_status == "PENDING" and start_time and elapsed_time >= TIMEOUT_SECONDS:
            liveness_status = "FAILED"
            failure_reason = "Blink Timeout (Static Photo Suspected)"
            print(f"[RESULT] Liveness Layer 1: FAILED ({failure_reason})")

        # 4. Telemetry Overlay
        cv2.putText(frame, "Liveness Layer 1: Blink Verification (OpenCV Pure)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if liveness_status == "PENDING":
            cv2.putText(frame, f"Prompt: BLINK {REQUIRED_BLINKS} TIMES", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Blinks: {total_blinks}/{REQUIRED_BLINKS} | Time: {time_left:.1f}s | Eye State: {eye_state}", (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        elif liveness_status == "PASSED":
            cv2.putText(frame, "STATUS: PASSED (REAL FACE)", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, f"STATUS: REJECTED ({failure_reason})", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "Press 'r' to reset | Press 'q' to quit", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Task 2: OpenCV Blink Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('r'):
            total_blinks = 0
            open_frame_count = 0
            closed_frame_count = 0
            eye_state = "UNKNOWN"
            start_time = None
            liveness_status = "PENDING"
            failure_reason = ""
            print("[INFO] Test state reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()