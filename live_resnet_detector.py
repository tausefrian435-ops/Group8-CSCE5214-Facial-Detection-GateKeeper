import cv2
import numpy as np
import time
import os

# ==============================================================================
# CONFIGURATION & MODEL PATHS
# ==============================================================================
# Paths relative to project root — adjust if your directory structure differs
MODEL_PROTO = "Resnet_SSD_deploy.prototxt"
MODEL_WEIGHTS = "Res10_300x300_SSD_iter_140000.caffemodel"

# Detection confidence threshold (0.5 = 50% minimum confidence)
CONFIDENCE_THRESHOLD = 0.5

# Mean subtraction values required by ResNet-104 SSD (BGR spatial dimensions)
# The model expects images in BGR order with mean (104.0, 177.0, 123.0) subtracted.
SWAP_RB = False
CROP = False
MEAN_VALUES = (104.0, 177.0, 123.0)

# Target input dimensions for ResNet SSD network (300x300 pixels)
INPUT_WIDTH = 300
INPUT_HEIGHT = 300


def load_resnet_model(proto_path: str, weights_path: str) -> cv2.dnn.Net:
    """
    Loads the Caffe-based ResNet SSD face detector into OpenCV's DNN module.
    
    Whiteboard Defense:
    - cv2.dnn.readNetFromCaffe parses the Caffe model architecture (.prototxt)
      and weights (.caffemodel).
    - ResNet SSD operates on 300x300 RGB images and predicts bounding boxes 
      + confidence scores via Single Shot Multibox Detector (SSD) architecture.
    """
    if not os.path.exists(proto_path):
        raise FileNotFoundError(f"Prototxt file not found: {proto_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Caffemodel weights file not found: {weights_path}")
        
    print("[INFO] Loading ResNet SSD model into memory...")
    net = cv2.dnn.readNetFromCaffe(proto_path, weights_path)
    print("[INFO] ResNet SSD model loaded successfully.")
    return net


def main():
    # 1. Load DNN Model
    try:
        net = load_resnet_model(MODEL_PROTO, MODEL_WEIGHTS)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    # 2. Initialize Webcam Capture
    # Index 0 defaults to primary camera input
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("[ERROR] Could not open webcam (camera index 0). Verify hardware access.")
        return

    print("[INFO] Starting live webcam feed. Press 'q' or 'ESC' to exit.")

    # FPS Calculation variables (Exponential Moving Average for smooth reading)
    prev_frame_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame from camera. Exiting loop.")
            break

        # Get frame dimensions for scaling normalized bounding box coordinates
        (h, w) = frame.shape[:2]

        # 3. Preprocess Frame (blobFromImage)
        # Whiteboard Defense:
        # cv2.dnn.blobFromImage performs 4 operations:
        #   1. Resizes input frame to fixed network dimensions (300x300).
        #   2. Scale factor = 1.0 (no scaling applied).
        #   3. Mean subtraction (104.0, 177.0, 123.0) to center pixel intensity values.
        #   4. Swaps channels if needed (OpenCV defaults to BGR, swapRB=False).
        blob = cv2.dnn.blobFromImage(
            image=cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT)),
            scalefactor=1.0,
            size=(INPUT_WIDTH, INPUT_HEIGHT),
            mean=MEAN_VALUES,
            swapRB=SWAP_RB,
            crop=CROP
        )

        # 4. Perform Forward Pass through Neural Network
        net.setInput(blob)
        detections = net.forward()
        
        # Track detection count for display
        faces_detected = 0

        # 5. Process Detection Results
        # Detections matrix shape: [1, 1, N, 7]
        # Index 2: confidence score
        # Index 3-6: normalized bounding box coordinates [startX, startY, endX, endY]
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            # Filter out weak detections below the confidence threshold
            if confidence > CONFIDENCE_THRESHOLD:
                faces_detected += 1

                # Denormalize bounding box coordinates back to original frame dimensions
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                # Ensure bounding boxes stay within frame boundaries
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w - 1, endX), min(h - 1, endY)

                # Draw bounding box (Matrix Green: BGR = (0, 255, 0))
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                # Format label string (e.g., "Face: 98.4%")
                label = f"Face: {confidence * 100:.1f}%"
                
                # Position label text above box (or inside top if near top of window)
                y_label = startY - 10 if startY - 10 > 10 else startY + 20

                # Draw background rectangle for crisp text readability
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                cv2.rectangle(
                    frame,
                    (startX, y_label - text_height - 4),
                    (startX + text_width, y_label + baseline),
                    (0, 0, 0),
                    cv2.FILLED
                )
                
                # Draw label text
                cv2.putText(
                    frame,
                    label,
                    (startX, y_label),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        # 6. Calculate FPS (Frame Rate Metric)
        curr_frame_time = time.time()
        time_diff = curr_frame_time - prev_frame_time
        if time_diff > 0:
            instant_fps = 1.0 / time_diff
            # Exponential Moving Average filter to smooth FPS display fluctuations
            fps = (0.9 * fps) + (0.1 * instant_fps) if fps > 0 else instant_fps
        prev_frame_time = curr_frame_time

        # 7. Render Telemetry Overlay (FPS & Face Counter)
        # Top-left telemetry panel
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        cv2.putText(
            frame,
            f"Faces Detected: {faces_detected}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        cv2.putText(
            frame,
            "Detector: ResNet SSD (OpenCV DNN)",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        # 8. Display Output Window
        cv2.imshow("Task 1: Live ResNet SSD Face Detection", frame)

        # Exit on 'q' or 'ESC' key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("[INFO] User requested exit. Terminating...")
            break

    # 9. Cleanup Resources
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera stream released and windows closed.")


if __name__ == "__main__":
    main()