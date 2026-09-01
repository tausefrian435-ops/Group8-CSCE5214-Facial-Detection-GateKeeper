import os
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# Paths configuration
DATASET_DIR = r"C:\AI_Project\LCC_FASD"
MODEL_SAVE_PATH = r"C:\AI_Project\screen_detector.pkl"
PROTOTXT_PATH = r"C:\AI_Project\Resnet_SSD_deploy.prototxt"
CAFFEMODEL_PATH = r"C:\AI_Project\Res10_300x300_SSD_iter_140000.caffemodel"

# Load ResNet SSD Face Detector once at startup
net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)

def crop_face(image):
    """
    Detects the highest-confidence face using ResNet SSD.
    Returns the cropped face region or None if no face found above 0.5 confidence.
    
    Whiteboard: ResNet SSD takes a 300x300 blob input, runs a forward pass,
    and returns a detection matrix. We pick the highest confidence detection,
    denormalize its bounding box coordinates back to the original image size,
    and crop that region out.
    """
    h, w = image.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    detections = net.forward()

    max_confidence = 0
    best_box = None

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5 and confidence > max_confidence:
            max_confidence = confidence
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            best_box = box.astype("int")

    if best_box is not None:
        (startX, startY, endX, endY) = best_box
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w, endX), min(h, endY)
        face_crop = image[startY:endY, startX:endX]
        if face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
            return face_crop

    return None


def extract_lbp_feature(gray_crop):
    """
    Extracts Local Binary Pattern histogram from a grayscale face crop.
    
    Whiteboard: LBP labels each pixel by comparing its value to its 8 neighbors.
    The result is a binary code that captures local texture patterns.
    Uniform LBP groups these into 10 bins. Real skin has irregular organic
    texture; screens have flat uniform pixel geometry — LBP captures this difference.
    """
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(gray_crop, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


def extract_fft_feature(gray_crop):
    """
    Extracts a single high-frequency energy ratio via 2D FFT.
    
    Whiteboard: FFT converts the image from spatial domain to frequency domain.
    We shift the spectrum so low frequencies are centered, mask them out,
    and measure how much energy remains in the high-frequency outer region.
    Digital screens have periodic pixel grids that show up as high-frequency
    spikes — real faces do not.
    """
    resized = cv2.resize(gray_crop, (128, 128))
    dft = np.fft.fft2(resized)
    fshift = np.fft.fftshift(dft)
    magnitude = np.abs(fshift)

    h, w = resized.shape
    cy, cx = h // 2, w // 2
    r = 16  # radius of low-frequency center to mask out

    y_grid, x_grid = np.ogrid[:h, :w]
    mask = (x_grid - cx) ** 2 + (y_grid - cy) ** 2 <= r ** 2

    total = np.sum(magnitude)
    high = magnitude.copy()
    high[mask] = 0  # zero out low frequencies

    return float(np.sum(high) / total) if total > 0 else 0.0


def extract_combined_features(image_path):
    """
    Full pipeline: load image -> crop face -> extract LBP + FFT features.
    Returns an 11-dimensional feature vector or None if no face detected.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    # Step 1: Crop face — skip images with no detectable face
    face_crop = crop_face(img)
    if face_crop is None:
        return None

    # Step 2: Convert to grayscale for feature extraction
    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

    # Step 3: Extract LBP (10 bins) + FFT scalar (1 value) = 11 features
    lbp_feat = extract_lbp_feature(gray_crop)
    fft_ratio = extract_fft_feature(gray_crop)

    return np.hstack([lbp_feat, fft_ratio])


def main():
    X = []
    y = []

    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory not found: {DATASET_DIR}")
        return

    # Load all image files from the flat LCC_FASD folder
    all_files = [
        f for f in os.listdir(DATASET_DIR)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]
    print(f"[INFO] Found {len(all_files)} images in {DATASET_DIR}")

    skipped = 0
    processed = 0

    for filename in all_files:
        filepath = os.path.join(DATASET_DIR, filename)

        # Label by filename: YOUTUBE in name = spoof (screen attack), otherwise = real
        # LCC_FASD naming convention: spoof images are sourced from YouTube screen recordings
        label = 0 if "YOUTUBE" in filename.upper() else 1

        features = extract_combined_features(filepath)

        if features is not None:
            X.append(features)
            y.append(label)
            processed += 1
        else:
            skipped += 1

        total_done = processed + skipped
        if total_done % 1000 == 0:
            print(f"  Progress: {total_done}/{len(all_files)} | Extracted: {processed} | Skipped: {skipped}")

    print(f"\n[INFO] Complete: {processed} faces extracted, {skipped} skipped (no face detected)")

    X = np.array(X)
    y = np.array(y)

    print(f"[INFO] Dataset size: {len(X)} samples")
    print(f"       Real (1): {np.sum(y == 1)} | Spoof (0): {np.sum(y == 0)}")

    if len(X) == 0:
        print("[ERROR] No samples extracted. Check dataset path and image files.")
        return

    # 80/20 train/test split, stratified to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n--- Phase 2: SVM Classifier Training ---")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),   # normalize features to zero mean, unit variance
        ('svm', SVC(kernel='rbf', C=1.0, random_state=42))  # RBF kernel SVM
    ])

    pipeline.fit(X_train, y_train)
    print("[INFO] Training complete.")

    print("\n--- Phase 3: Evaluation ---")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("=" * 50)
    print(f" TEST ACCURACY: {acc * 100:.2f}%")
    print("=" * 50)
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Spoof (0)", "Real (1)"]))

    joblib.dump(pipeline, MODEL_SAVE_PATH)
    print(f"[SUCCESS] Model saved to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
