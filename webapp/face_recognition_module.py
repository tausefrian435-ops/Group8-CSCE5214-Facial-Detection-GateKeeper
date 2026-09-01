import os
import sqlite3
import pickle
import cv2
import numpy as np

# Paths to the ResNet SSD model files and database
PROTOTXT_PATH = r"C:\AI_Project\Resnet_SSD_deploy.prototxt"
CAFFEMODEL_PATH = r"C:\AI_Project\Res10_300x300_SSD_iter_140000.caffemodel"
DB_PATH = r"C:\AI_Project\assistant.db"

def load_face_net():
    """
    1. Load ResNet SSD Model
    ------------------------
    Loads the Caffe model architecture and pre-trained weights into OpenCV's DNN module.
    Returns the network object for face detection.
    """
    if not os.path.exists(PROTOTXT_PATH) or not os.path.exists(CAFFEMODEL_PATH):
        raise FileNotFoundError("ResNet SSD prototxt or caffemodel file is missing!")
        
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
    return net

def get_face_encoding(image_input, net):
    """
    2. Extract Face Encoding
    ------------------------
    1. Accepts an image path string OR a pre-loaded OpenCV BGR frame.
    2. Runs ResNet SSD to locate the face with highest confidence (> 0.5).
    3. Crops the face bounding box.
    4. Resizes the cropped face to standard 128x128 resolution.
    5. Flattens pixel intensities into a 1D NumPy float array (49,152 features).
    Returns the 1D NumPy encoding array, or None if no face is detected.
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            return None
    else:
        img = image_input

    h, w = img.shape[:2]
    
    # Preprocess image into 300x300 blob for ResNet SSD input
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    max_confidence = 0
    best_box = None

    # Find highest confidence face detection above threshold
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5 and confidence > max_confidence:
            max_confidence = confidence
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            best_box = box.astype("int")

    # If face is found, crop, resize to 128x128, and flatten to 1D vector
    if best_box is not None:
        (startX, startY, endX, endY) = best_box
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w, endX), min(h, endY)

        face_crop = img[startY:endY, startX:endX]
        if face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
            resized_face = cv2.resize(face_crop, (128, 128))
            # Flatten array into 1D float32 vector (49,152 values)
            encoding = resized_face.astype("float32").flatten()
            return encoding

    return None

def init_db():
    """
    3. Initialize SQLite Database
    -----------------------------
    Creates 'assistant.db' and initializes the 'users' table if it does not exist.
    Stores user metadata along with binary face encodings as BLOB data.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            face_encoding BLOB NOT NULL,
            role TEXT DEFAULT 'user',
            kb_assigned TEXT DEFAULT NULL,
            enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()

def save_encoding(name, encoding, role='user', kb_assigned=None):
    """
    4. Save User Encoding to SQLite
    -------------------------------
    1. Serializes the 1D NumPy vector using pickle.dumps().
    2. Inserts user name, binary encoding blob, role, and assigned KB into 'users' table.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Serialize numpy array to binary BLOB
    encoding_blob = pickle.dumps(encoding)
    
    cursor.execute("""
        INSERT INTO users (name, face_encoding, role, kb_assigned)
        VALUES (?, ?, ?, ?)
    """, (name, encoding_blob, role, kb_assigned))
    
    conn.commit()
    conn.close()

def find_match(encoding, threshold=5000.0):
    """
    5. Find Matching User in Database
    ---------------------------------
    1. Fetches all registered users and their face encodings from SQLite.
    2. Deserializes BLOB encodings back to NumPy vectors.
    3. Calculates Euclidean L2 norm distance between current encoding and stored encodings.
    4. Returns user dict for the lowest distance match below threshold, else returns None.
    """
    if encoding is None:
        return None

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT id, name, face_encoding, role, kb_assigned, enrolled_at FROM users")
    rows = cursor.fetchall()
    conn.close()

    best_match = None
    min_distance = float("inf")

    for row in rows:
        user_id, name, blob, role, kb_assigned, enrolled_at = row
        stored_encoding = pickle.loads(blob)
        
        # Calculate Euclidean distance between candidate vector and stored vector
        distance = np.linalg.norm(encoding - stored_encoding)
        
        if distance < min_distance:
            min_distance = distance
            best_match = {
                "id": user_id,
                "name": name,
                "role": role,
                "kb_assigned": kb_assigned,
                "enrolled_at": enrolled_at,
                "distance": distance
            }

    # Verify if best candidate falls within confidence threshold
    if min_distance <= threshold:
        return best_match

    return None

if __name__ == "__main__":
    init_db()
    print("Database assistant.db initialized successfully.")
    net = load_face_net()
    print("ResNet SSD Face Detector loaded successfully.")