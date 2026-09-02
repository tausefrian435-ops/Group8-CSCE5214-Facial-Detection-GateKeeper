# Group 8 : CSCE 5214 Facial Detection GateKeeper AI

## What is this?

GateKeeper AI is a smart door security system that uses a camera to recognize faces. When someone stands in front of the door, the system checks who they are. If it knows them, it says hello and lets them through. If it does not know them, it asks for their name, remembers their face, and keeps a record of the visit. The system can also have a voice conversation with the visitor so the owner can communicate with whoever is at the door without physically being there.

We built this for our Software Development for Artificial Intelligence course at the University of North Texas. The project started from an existing open source face detection project and we turned it into a full working security system by adding recognition, anti-spoofing, voice interaction, and visitor tracking on top of it.

## Our Team

Rian Kh Tausef, Joseph Evans, Michelle Dogo, Benjamin Imhonde
University of North Texas, Fall 2026

## The project we started from

https://github.com/KevinPatel04/FaceDetection

This original project compares six different methods for detecting faces in photos. It works on still images only, has no live camera, cannot tell who a face belongs to, and has no interface of any kind. Everything we built on top of it is new.

## What we added

We started with a system that could only find faces in photos. Here is everything we built on top of that.

We connected it to a live webcam so it works in real time, running at over 20 frames per second. We chose ResNet SSD as our main detector because it was the fastest and most accurate of the six methods the original project compared.

We added face recognition. The system now knows the difference between faces. When it sees someone, it compares their face against everyone it has stored in a database and figures out who they are.

We added protection against fake faces. If someone tries to fool the system by holding up a photo, the system catches it by checking for eye blinks since a printed photo cannot blink. If someone tries to use a video on a phone screen, the system catches that too by analyzing the texture of the face and detecting the pixel patterns that digital screens produce. We actually trained a machine learning model for this using a real dataset of over 18,000 images.

We added automatic learning. When the system sees a face it does not recognize, it asks the person their name, captures their face, and saves them to the database on its own without any manual setup.

We added a visitor log. Every time someone is scanned, the system saves a record with the time, the name if known, and whether they were let through or flagged as unknown.

We added voice interaction powered by Claude AI. The system can speak to visitors through a speaker and listen to their responses. The owner can send spoken replies through the web interface.

We built a web-based control panel with a Matrix-themed terminal look that shows the live camera feed, the conversation log, and the visitor history all in one place.

## The machine learning we did

We used three machine learning components in this project.

The first is the ResNet SSD face detector that came from the original project. It is a deep neural network that finds faces in video frames.

The second is a screen spoofing detector that we trained ourselves. We downloaded the LCC FASD dataset which contains over 18,000 labeled images of real faces and faces displayed on screens. For each image we used the face detector to crop out just the face, then measured two things: the texture pattern of the skin using a method called Local Binary Pattern, and the high frequency energy of the image using a Fourier Transform. Screens have very different texture and frequency patterns compared to real human skin. We trained a Support Vector Machine classifier on these measurements and it achieved 78.55 percent accuracy at telling real faces apart from screen attacks. That jumped up from 45 percent when we were accidentally running the analysis on the whole photo instead of just the face region.

The third is the Claude large language model from Anthropic which handles the natural language conversation in the voice intercom.

## The five course phases

Phase 1 is understanding the original project: we documented its six detection pipelines, how data flows through the code, and what it is missing.

Phase 2 is analyzing the machine learning methods used and designing what GateKeeper AI will look like.

Phase 3 is building the extensions: live recognition, liveness detection, auto-enrollment, visitor logging, and voice chat.

Phase 4 is building the web control panel on top of everything.

Phase 5 is presenting the finished system to the class.

## What is in this repo

live_resnet_detector.py starts the live webcam and draws a box around any face it finds, showing the confidence score and frames per second.

live_liveness_blink.py watches for eye blinks and rejects anything that does not blink within ten seconds.

train_screen_detector.py is the script we used to train our anti-spoofing classifier on the LCC FASD dataset.

face_recognition_module.py handles everything related to storing and matching faces in the database.

blink_detector.py contains the eye detection logic used in the liveness check.

webapp/ is the Flask web app with the terminal interface, face recognition on page load, voice chat, and the visitor log.

## How to run it

Install the packages:

```
py -3.11 -m pip install opencv-python==4.9.0.80 numpy==1.26.4 flask flask-cors anthropic SpeechRecognition gtts scikit-learn scikit-image joblib requests beautifulsoup4
```

Set your Anthropic API key as an environment variable:

```
setx ANTHROPIC_API_KEY "your-key-here"
```

Place these two model files in the project root (available from the OpenCV model zoo):
Resnet_SSD_deploy.prototxt and Res10_300x300_SSD_iter_140000.caffemodel

Start the app:

```
cd webapp
py -3.11 app.py
```

Open http://127.0.0.1:5000 in your browser. The camera will activate and the system will scan your face automatically.
