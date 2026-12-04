"""
app.py — GateKeeper AI Flask backend (Anthropic API version)

HOW THE SYSTEM WORKS:
  1. Camera is OFF. Door screen shows a bell button.
  2. Visitor presses the bell  -> camera turns ON, scans the face.
  3. Known face   -> continue.  Unknown face -> ask name, ask them to spell it, save face.
  4. Camera turns OFF, a photo is saved for the admin.
  5. Bot asks the purpose of the visit, sends it to the admin panel with the photo.
  6. Bot waits up to 5 minutes for the admin to reply, reminding every 30 seconds.
  7. Admin's reply is REWORDED into third person, then spoken to the visitor.

  Everything from one bell press is saved in ONE row of the visits table.

There is a second copy of this file called app_github.py that uses the
GitHub Models API instead of Anthropic. Only the chat client differs.
"""

import os
import io
import re
import base64
import tempfile
import sqlite3
from datetime import datetime

import cv2
import numpy as np
import joblib
import speech_recognition as sr
from pydub import AudioSegment
from skimage.feature import local_binary_pattern
from gtts import gTTS
from flask import Flask, render_template, request, jsonify, make_response
from anthropic import Anthropic

from face_recognition_module import (
    DB_PATH,
    load_face_net,
    get_face_encoding,
    save_encoding,
    find_match,
    init_db,
    get_all_users,
    delete_user_by_id,
    get_setting,
    get_all_settings,
    set_setting,
    start_visit,
    set_visit_purpose,
    add_extra_message,
    add_conversation_line,
    set_admin_reply,
    set_visit_status,
    get_visit,
    get_waiting_visits,
    get_recent_visits,
)

app = Flask(__name__)

# ---------- Settings you can change ----------

ADMIN_PASSWORD = "admin123"

# Face-match tolerance. Encodings are raw 128x128 pixels, so the distance
# between two frames of the SAME face is usually 8k-20k depending on lighting.
# Max possible distance is about 56k. Tune between 20k and 40k.
MATCH_THRESHOLD = 25000.0

# Screen-spoof detector is off until it is re-tuned on live webcam frames
SPOOF_CHECK_ENABLED = False
SCREEN_DETECTOR_PATH = r"C:\AI_Project\screen_detector.pkl"

# Where visitor photos are saved (inside static/ so the browser can show them)
PHOTO_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "visits")
os.makedirs(PHOTO_FOLDER, exist_ok=True)

# ---------- Startup ----------

init_db()
net = load_face_net()
anthropic_client = Anthropic()

screen_detector = None
if os.path.exists(SCREEN_DETECTOR_PATH):
    screen_detector = joblib.load(SCREEN_DETECTOR_PATH)
    print("[INIT] Screen Detector pipeline loaded.")
else:
    print("[INIT] Warning: screen_detector.pkl not found. Screen liveness check disabled.")


# =====================================================================
# Small helper: ask the language model a question, get text back.
# This is the ONLY function that differs between app.py and app_github.py.
# =====================================================================

def ask_model(system_prompt, user_message, max_tokens=300):
    """Sends a prompt to Claude and returns the reply text."""
    response = anthropic_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}]
    )
    return response.content[0].text.strip()


# =====================================================================
# Liveness — LBP + FFT feature extraction and screen spoof detection
# =====================================================================

def extract_lbp_feature(gray_crop):
    """Extracts a 10-bin uniform LBP histogram from a grayscale face crop."""
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(gray_crop, n_points, radius, method="uniform")
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), range=(0, n_points + 2))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist


def extract_fft_feature(gray_crop):
    """Extracts the high-frequency energy ratio from a 2D FFT magnitude spectrum."""
    resized = cv2.resize(gray_crop, (128, 128))
    dft = np.fft.fft2(resized)
    fshift = np.fft.fftshift(dft)
    magnitude = np.abs(fshift)

    h, w = resized.shape
    cy, cx = h // 2, w // 2
    r = 16
    y_grid, x_grid = np.ogrid[:h, :w]
    mask = (x_grid - cx) ** 2 + (y_grid - cy) ** 2 <= r ** 2

    total = np.sum(magnitude)
    high = magnitude.copy()
    high[mask] = 0
    return float(np.sum(high) / total) if total > 0 else 0.0


def predict_screen_spoof(frame):
    """
    Crops the face, extracts LBP + FFT features, and runs the SVM detector.
    Returns (prediction, face_crop) where prediction is 1 = real, 0 = screen.
    """
    if screen_detector is None:
        return 1, None

    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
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

    if best_box is None:
        return None, None

    startX, startY, endX, endY = best_box
    startX, startY = max(0, startX), max(0, startY)
    endX, endY = min(w, endX), min(h, endY)
    face_crop = frame[startY:endY, startX:endX]

    if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
        return None, None

    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    lbp_feat = extract_lbp_feature(gray_crop)
    fft_ratio = extract_fft_feature(gray_crop)
    features = np.hstack([lbp_feat, fft_ratio]).reshape(1, -1)

    prediction = screen_detector.predict(features)[0]
    return prediction, face_crop


# =====================================================================
# Helpers used by the routes below
# =====================================================================

def decode_base64_frame(image_data):
    """Turns a base64 data URL from the browser canvas into an OpenCV image."""
    img_bytes = base64.b64decode(image_data.split(",")[1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def save_visitor_photo(frame, name):
    """
    Saves the visitor's photo into static/visits/ and returns the web path
    so the admin panel can display it with an <img> tag.
    """
    safe_name = re.sub(r"[^A-Za-z0-9]", "", name) or "visitor"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_name}_{stamp}.jpg"
    full_path = os.path.join(PHOTO_FOLDER, filename)
    cv2.imwrite(full_path, frame)
    return "/static/visits/" + filename


# =====================================================================
# Door screen (the kiosk on the door) and Admin panel (the only real UI)
# =====================================================================

@app.route("/")
def door_screen():
    """The screen on the door: just a bell button and a hidden camera."""
    settings = get_all_settings()
    return render_template("door.html",
                           admin_name=settings.get("admin_name", "the owner"),
                           admin_phone=settings.get("admin_phone", ""),
                           admin_email=settings.get("admin_email", ""))


@app.route("/admin", methods=["GET", "POST"])
def admin_panel():
    """The admin panel — the single UI where the owner sees and answers visitors."""
    auth_pass = request.args.get("password") or request.form.get("password")

    if auth_pass != ADMIN_PASSWORD:
        return """
        <body style="background:#0d0d0d; color:#00ff66; font-family:monospace; padding:40px;">
            <h2>[ GATEKEEPER AI — ADMIN LOGIN ]</h2>
            <form method="POST" action="/admin">
                <label>Enter Admin Password:</label><br><br>
                <input type="password" name="password" style="background:#000; border:1px solid #00ff66; color:#00ff66; padding:8px;" />
                <button type="submit" style="background:#003300; border:1px solid #00ff66; color:#00ff66; padding:8px 16px; cursor:pointer;">LOGIN</button>
            </form>
        </body>
        """, 401

    page = render_template("admin.html",
                           users=get_all_users(),
                           visits=get_recent_visits(limit=50),
                           settings=get_all_settings(),
                           password=ADMIN_PASSWORD)

    # Tell the browser never to keep a copy of this page. Without this the
    # browser can show you an old version of the panel after you edit it.
    response = make_response(page)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# =====================================================================
# Face scanning and enrollment
# =====================================================================

@app.route("/api/verify_face", methods=["POST"])
def verify_face():
    """
    Called repeatedly while the camera is on, right after the bell is pressed.
    Returns 'recognized', 'unknown', 'no_face' or 'spoof_detected'.

    NOTE: this does NOT write to the visit log. Only /api/start_visit does,
    so one bell press produces exactly one log row.
    """
    image_data = (request.json or {}).get("image")
    if not image_data:
        return jsonify({"status": "error", "message": "No image data provided"}), 400

    frame = decode_base64_frame(image_data)

    # Liveness check (screen spoof)
    if SPOOF_CHECK_ENABLED:
        is_real, _ = predict_screen_spoof(frame)
        if is_real is None:
            return jsonify({"status": "no_face"})
        if is_real == 0:
            return jsonify({"status": "spoof_detected"})

    encoding = get_face_encoding(frame, net)
    if encoding is None:
        return jsonify({"status": "no_face"})

    match = find_match(encoding, threshold=MATCH_THRESHOLD)
    if match:
        return jsonify({"status": "recognized", "name": match["name"]})

    return jsonify({"status": "unknown"})


@app.route("/api/enroll_user", methods=["POST"])
def enroll_user():
    """Saves a new visitor's face and name. Visitors are auto-enrolled."""
    data = request.json or {}
    name = data.get("name")
    image_data = data.get("image")

    if not name or not image_data:
        return jsonify({"status": "error", "message": "Missing name or frame"}), 400

    frame = decode_base64_frame(image_data)
    encoding = get_face_encoding(frame, net)

    if encoding is None:
        return jsonify({"status": "error", "message": "Could not detect face for enrollment"}), 400

    save_encoding(name, encoding, role="user", status="approved")
    return jsonify({"status": "success", "name": name})


# =====================================================================
# Understanding what the visitor said
# =====================================================================

@app.route("/api/extract_name", methods=["POST"])
def extract_name():
    """
    Pulls a name out of natural speech.
    People answer in many ways:
        "my name is Alex"     -> Alex
        "you can call me Alex"-> Alex
        "everyone calls me Alex" -> Alex
        "I am Alex"           -> Alex
        "Alex"                -> Alex

    We strip the common lead-in phrases, then take the first word left.
    """
    transcript = (request.json or {}).get("transcript", "").strip()
    if not transcript:
        return jsonify({"status": "error", "message": "Nothing heard"})

    text = transcript.lower()

    # Common ways people introduce themselves — remove these first
    lead_ins = [
        "everyone calls me", "everybody calls me", "people call me",
        "you can call me", "you may call me", "just call me",
        "my name is", "my name's", "the name is",
        "this is", "i am", "i'm", "it's", "its", "call me",
    ]
    for phrase in lead_ins:
        if phrase in text:
            text = text.split(phrase, 1)[1]
            break

    # Keep only letters and spaces
    cleaned = re.sub(r"[^A-Za-z ]", " ", text).strip()
    words = [w for w in cleaned.split() if w]

    # Drop filler words and greetings so "uhh, Alex" gives us Alex, not Uhh
    fillers = {
        "uh", "uhh", "um", "umm", "er", "erm", "ah", "oh", "hi", "hey",
        "hello", "yes", "yeah", "ok", "okay", "so", "well", "sure",
        "good", "morning", "afternoon", "evening", "sir", "maam", "ma",
    }
    words = [w for w in words if w not in fillers]

    if not words:
        return jsonify({"status": "error", "message": "No name found"})

    name = words[0].capitalize()
    return jsonify({"status": "success", "name": name, "heard": transcript})


# When someone spells a name out loud, speech-to-text sometimes writes the
# letters as single characters ("A L E X") and sometimes writes them the way
# they SOUND ("ay el ee ex"). This table converts the sound back to a letter.
PHONETIC_LETTERS = {
    "ay": "a",  "eh": "a",
    "bee": "b", "be": "b",
    "see": "c", "sea": "c",  "cee": "c",
    "dee": "d",
    "ee": "e",
    "ef": "f",  "eff": "f",
    "gee": "g", "jee": "g",
    "aitch": "h", "aych": "h", "haitch": "h",
    "eye": "i", "aye": "i",
    "jay": "j",
    "kay": "k",
    "el": "l",  "ell": "l",
    "em": "m",
    "en": "n",
    "oh": "o",  "ow": "o",
    "pee": "p", "pea": "p",
    "cue": "q", "queue": "q", "kyu": "q",
    "ar": "r",  "are": "r",
    "es": "s",  "ess": "s",
    "tee": "t", "tea": "t",
    "you": "u", "yu": "u",
    "vee": "v",
    "ex": "x",  "eks": "x",
    "why": "y", "wy": "y",
    "zee": "z", "zed": "z",
}


@app.route("/api/parse_spelled_name", methods=["POST"])
def parse_spelled_name():
    """
    Turns a spelled-out transcript into a clean name.

    Speech-to-text gives us the spelling in different shapes:
        "A L E X"       -> single letters
        "a-l-e-x"       -> letters with dashes
        "A. L. E. X."   -> letters with full stops
        "ay el ee ex"   -> the letters written the way they sound

    We handle all four. First we try reading it word by word, treating both
    single letters and phonetic spellings as one letter each. If that does
    not work, we fall back to simply keeping every letter in the transcript.
    """
    transcript = (request.json or {}).get("transcript", "")
    if not transcript.strip():
        return jsonify({"status": "error", "message": "No letters heard"})

    # --- Try reading it word by word ---
    # Split on spaces, dashes and full stops so "a-l-e-x" becomes 4 words
    words = re.split(r"[\s\-\.,]+", transcript.lower())
    words = [w for w in words if w]

    letters_found = []
    all_words_were_letters = True

    for word in words:
        if len(word) == 1 and word.isalpha():
            letters_found.append(word)              # already a single letter
        elif word in PHONETIC_LETTERS:
            letters_found.append(PHONETIC_LETTERS[word])   # sounded out
        else:
            all_words_were_letters = False

    # Use this result only if the visitor really was spelling
    # (every word was a letter, and there are at least 2 of them)
    if all_words_were_letters and len(letters_found) >= 2:
        letters = "".join(letters_found)
    else:
        # --- Fall back: just keep every letter in the transcript ---
        letters = re.sub(r"[^A-Za-z]", "", transcript)

    if not letters:
        return jsonify({"status": "error", "message": "No letters heard"})

    name = letters.capitalize()
    spoken_letters = ", ".join(name.upper())   # "A, L, E, X" for reading back
    return jsonify({"status": "success", "name": name, "letters": spoken_letters})


# =====================================================================
# The visit — one bell press, one row
# =====================================================================

@app.route("/api/start_visit", methods=["POST"])
def start_visit_api():
    """
    Called ONCE per bell press, right after the face is identified or enrolled.
    Saves the visitor's photo and creates the single visit row.
    """
    data = request.json or {}
    name = data.get("name", "Unknown")
    is_new = bool(data.get("is_new_visitor", False))
    image_data = data.get("image")

    photo_path = None
    if image_data:
        frame = decode_base64_frame(image_data)
        photo_path = save_visitor_photo(frame, name)

    visit_id = start_visit(name=name, is_new_visitor=is_new, photo=photo_path)
    return jsonify({"status": "success", "visit_id": visit_id, "photo": photo_path})


@app.route("/api/set_purpose", methods=["POST"])
def set_purpose_api():
    """Saves the visitor's stated purpose onto the visit row."""
    data = request.json or {}
    visit_id = data.get("visit_id")
    purpose = data.get("purpose", "")

    if not visit_id:
        return jsonify({"status": "error", "message": "Missing visit_id"}), 400

    set_visit_purpose(visit_id, purpose)
    return jsonify({"status": "success"})


@app.route("/api/add_message", methods=["POST"])
def add_message_api():
    """
    Visitor double-tapped the bell and recorded an extra message.
    Saves it on the same visit row so the admin sees it in the same card.
    """
    data = request.json or {}
    visit_id = data.get("visit_id")
    message = data.get("message", "")

    if not visit_id or not message:
        return jsonify({"status": "error", "message": "Missing visit_id or message"}), 400

    add_extra_message(visit_id, message)
    return jsonify({"status": "success"})


@app.route("/api/log_line", methods=["POST"])
def log_line_api():
    """
    Adds one line to the visit's conversation transcript.
    The door screen calls this for every thing the bot says and every
    thing the visitor says, so the admin can read the whole exchange.
    """
    data = request.json or {}
    visit_id = data.get("visit_id")
    speaker = data.get("speaker", "BOT")
    text = data.get("text", "")

    if not visit_id or not text:
        return jsonify({"status": "error", "message": "Missing visit_id or text"}), 400

    add_conversation_line(visit_id, speaker, text)
    return jsonify({"status": "success"})


@app.route("/api/end_visit", methods=["POST"])
def end_visit_api():
    """Marks a visit as finished — either 'timeout' or 'cancelled'."""
    data = request.json or {}
    visit_id = data.get("visit_id")
    status = data.get("status", "timeout")

    if not visit_id:
        return jsonify({"status": "error", "message": "Missing visit_id"}), 400

    set_visit_status(visit_id, status)
    return jsonify({"status": "success"})


@app.route("/api/pending_reply/<int:visit_id>", methods=["GET"])
def pending_reply(visit_id):
    """
    The door screen polls this while the visitor waits.
    Returns the reworded reply once the admin has answered.
    """
    visit = get_visit(visit_id)
    if not visit:
        return jsonify({"status": "error", "message": "Visit not found"}), 404

    if visit["status"] == "replied" and visit["spoken_reply"]:
        return jsonify({"status": "replied", "reply": visit["spoken_reply"]})

    return jsonify({"status": "waiting"})


# =====================================================================
# Admin actions
# =====================================================================

@app.route("/api/admin/live_notifications", methods=["GET"])
def live_notifications():
    """Returns every visitor still waiting at the door. Polled by the admin panel."""
    return jsonify({"status": "success", "visits": get_waiting_visits()})


@app.route("/api/admin/panel_data", methods=["GET"])
def panel_data():
    """
    Everything the admin panel needs to redraw itself WITHOUT a page reload:
    the enrolled faces, the visitor log, and the summary counts.

    The panel polls this every few seconds, so when a new visitor presses the
    bell their row appears in the log on its own.
    """
    visits = get_recent_visits(limit=50)
    users = get_all_users()

    return jsonify({
        "status": "success",
        "users": users,
        "visits": visits,
        "summary": {
            "users":   len(users),
            "total":   len(visits),
            "replied": len([v for v in visits if v["status"] == "replied"]),
            "timeout": len([v for v in visits if v["status"] == "timeout"]),
        }
    })


@app.route("/api/admin/reply", methods=["POST"])
def admin_reply():
    """
    Admin typed a reply. We do NOT read it out word for word.
    We reword it into third person first, so the bot reports what the
    admin said instead of pretending to be the admin.

    Admin types: "Hey Alex glad you are here, I will be there in 5 mins."
    Bot says:    "The admin said he is glad you are here. He will be there in 5 minutes."
    """
    data = request.json or {}

    if data.get("password") != ADMIN_PASSWORD:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    visit_id = data.get("visit_id")
    message = data.get("message", "").strip()

    if not visit_id or not message:
        return jsonify({"status": "error", "message": "Missing visit_id or message"}), 400

    visit = get_visit(visit_id)
    if not visit:
        return jsonify({"status": "error", "message": "Visit not found"}), 404

    admin_name = "the admin"   # fixed label for the group demo (no personal name)
    visitor_name = visit["name"]

    # Ask the model to reword the admin's message into reported speech
    system_prompt = (
        f"You are a door intercom relay. The home owner is named {admin_name}. "
        f"The visitor at the door is named {visitor_name}. "
        f"Reword the owner's message into third person so you are REPORTING what "
        f"{admin_name} said, not speaking as {admin_name}. "
        f"Start with '{admin_name} said' or '{admin_name} says'. "
        f"Keep it short, one or two sentences, and keep every detail such as times "
        f"and instructions. Reply with the reworded sentence only, nothing else."
    )

    try:
        spoken_reply = ask_model(system_prompt, message, max_tokens=150)
    except Exception as e:
        # If the model is unreachable, fall back to a simple prefix so the
        # visitor still gets the message.
        print("[WARN] Could not reword admin reply:", e)
        spoken_reply = f"{admin_name} said: {message}"

    set_admin_reply(visit_id, message, spoken_reply)
    add_conversation_line(visit_id, "ADMIN", message)
    add_conversation_line(visit_id, "BOT", spoken_reply)

    return jsonify({"status": "success", "spoken_reply": spoken_reply})


@app.route("/api/admin/settings", methods=["GET", "POST"])
def admin_settings():
    """Reads or saves the admin's name, phone number and email address."""
    if request.method == "GET":
        return jsonify({"status": "success", "settings": get_all_settings()})

    data = request.json or {}
    if data.get("password") != ADMIN_PASSWORD:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    for key in ("admin_name", "admin_phone", "admin_email"):
        if key in data:
            set_setting(key, data[key])

    return jsonify({"status": "success", "settings": get_all_settings()})


@app.route("/api/admin/delete_user/<int:user_id>", methods=["POST"])
def delete_user_api(user_id):
    """Deletes an enrolled user by ID."""
    data = request.json or {}
    if data.get("password") != ADMIN_PASSWORD:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401

    if delete_user_by_id(user_id):
        return jsonify({"status": "success", "message": f"User ID {user_id} deleted."})
    return jsonify({"status": "error", "message": "User ID not found."}), 404


@app.route("/api/admin/clear_log", methods=["POST"])
def clear_log():
    """Clears the whole visitor log. Enrolled faces (the users table) are kept."""
    data = request.json or {}
    if data.get("password") != ADMIN_PASSWORD:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM visits")
        conn.commit()
        conn.close()
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# =====================================================================
# Voice — speech to text and text to speech
# =====================================================================

@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    """
    Speech to text. The browser records WebM/Opus audio, we convert it to
    WAV with pydub and FFmpeg, then run Google Speech Recognition on it.
    """
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    if audio_file.filename == "":
        return jsonify({"error": "Empty audio file"}), 400

    temp_in_path = None
    temp_out_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as temp_in:
            audio_file.save(temp_in.name)
            temp_in_path = temp_in.name

        temp_out_path = temp_in_path.replace(".webm", ".wav")

        sound = AudioSegment.from_file(temp_in_path)
        sound.export(temp_out_path, format="wav")

        recognizer = sr.Recognizer()
        with sr.AudioFile(temp_out_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)

        return jsonify({"text": text})

    except sr.UnknownValueError:
        return jsonify({"text": "", "message": "Could not understand audio"}), 200
    except sr.RequestError as e:
        return jsonify({"error": f"Speech to text failed: {str(e)}"}), 500
    except Exception as e:
        return jsonify({"error": f"Audio processing error: {str(e)}"}), 500
    finally:
        if temp_in_path and os.path.exists(temp_in_path):
            os.remove(temp_in_path)
        if temp_out_path and os.path.exists(temp_out_path):
            os.remove(temp_out_path)


@app.route("/api/tts", methods=["POST"])
def tts():
    """Turns text into speech and returns it as a base64 MP3 the browser can play."""
    text = (request.json or {}).get("text", "")
    if not text:
        return jsonify({"error": "No text provided"}), 400

    tts_obj = gTTS(text=text, lang="en")
    mp3_fp = io.BytesIO()
    tts_obj.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    audio_b64 = base64.b64encode(mp3_fp.read()).decode("utf-8")
    return jsonify({"audio": f"data:audio/mp3;base64,{audio_b64}"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
