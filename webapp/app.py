import os
import io
import time
import base64
import sqlite3
import cv2
import numpy as np
import speech_recognition as sr
from gtts import gTTS
from flask import Flask, render_template, request, jsonify
from anthropic import Anthropic

# Import face recognition module functions from Task 4
from face_recognition_module import (
    load_face_net,
    get_face_encoding,
    save_encoding,
    find_match,
    init_db
)

app = Flask(__name__)

# Initialize DB and Load ResNet SSD Net
init_db()
net = load_face_net()

# Initialize Anthropic Client (uses ANTHROPIC_API_KEY environment variable)
anthropic_client = Anthropic()

@app.route("/")
def index():
    """Renders single-panel Matrix terminal dashboard."""
    return render_template("dashboard.html")

@app.route("/api/verify_face", methods=["POST"])
def verify_face():
    """
    Receives a base64 frame from client webcam.
    Performs face recognition against assistant.db.
    Returns match status: recognized, unknown, or no_face.
    """
    data = request.json
    image_data = data.get("image")
    
    if not image_data:
        return jsonify({"status": "error", "message": "No image data provided"}), 400

    # Decode base64 image frame from browser canvas
    img_bytes = base64.b64decode(image_data.split(",")[1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    # Extract encoding using OpenCV ResNet SSD pipeline
    encoding = get_face_encoding(frame, net)
    if encoding is None:
        return jsonify({"status": "no_face"})

    # Search SQLite database for match
    match = find_match(encoding, threshold=5000.0)
    
    if match:
        return jsonify({
            "status": "recognized",
            "name": match["name"],
            "kb_assigned": match["kb_assigned"]
        })
    else:
        return jsonify({"status": "unknown"})

@app.route("/api/enroll_user", methods=["POST"])
def enroll_user():
    """
    Auto-enrolls a new user: receives name and base64 frame,
    computes face encoding, and saves to assistant.db.
    """
    data = request.json
    name = data.get("name")
    image_data = data.get("image")

    if not name or not image_data:
        return jsonify({"status": "error", "message": "Missing name or frame"}), 400

    img_bytes = base64.b64decode(image_data.split(",")[1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    encoding = get_face_encoding(frame, net)
    if encoding is None:
        return jsonify({"status": "error", "message": "Could not detect face for enrollment"}), 400

    # Save to SQLite
    save_encoding(name, encoding, role="user")
    return jsonify({"status": "success", "name": name})

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Direct Claude API chat endpoint.
    Only called after client successfully completes liveness + authentication.
    """
    data = request.json
    user_message = data.get("message", "")
    user_name = data.get("user_name", "User")

    if not user_message:
        return jsonify({"response": "Please enter a message."})

    # System prompt identifying recognized user
    system_prompt = f"You are a smart AI assistant talking to {user_name}. Be concise, helpful, and direct."

    try:
        response = anthropic_client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=300,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}]
        )
        reply_text = response.content[0].text
        return jsonify({"response": reply_text})
    except Exception as e:
        return jsonify({"response": f"Error communicating with Claude API: {str(e)}"}), 500

@app.route("/api/tts", methods=["POST"])
def tts():
    """Converts text response to speech audio using gTTS."""
    data = request.json
    text = data.get("text", "")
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