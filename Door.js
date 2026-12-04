// door.js — GateKeeper AI door screen logic
//
// THE WHOLE FLOW, IN ORDER:
//   1. Idle. Camera is OFF. Bell button is showing.
//   2. Visitor presses the bell.
//   3. Camera turns ON and scans for a face.
//   4. Known face  -> we already have the name.
//      New face    -> ask the name, ask them to spell it, cross match, save the face.
//   5. Take a photo, turn the camera OFF.
//   6. Ask the purpose of the visit.
//   7. Send name + purpose + photo to the admin panel. ONE log row for the whole visit.
//   8. Wait up to 5 minutes. Remind every 30 seconds.
//   9. Admin replies -> the bot speaks the reworded version.
//  10. No reply after 5 minutes -> give the phone number and email, end the session.
//
// Double tapping the bell at any point records an extra message for the admin.


document.addEventListener("DOMContentLoaded", function () {

    // ===== HTML ELEMENTS =====
    var bellButton = document.getElementById("bell-button");
    var cameraWrap = document.getElementById("camera-wrap");
    var video      = document.getElementById("camera-feed");
    var canvas     = document.getElementById("frame-capture");
    var statusLine = document.getElementById("status-line");
    var speechBox  = document.getElementById("speech-box");


    // ===== TIMING SETTINGS (all in milliseconds) =====
    // Change these if visitors need more or less time.

    var LISTEN_NAME_MS    = 8000;    // 8 seconds to say their name
    var LISTEN_SPELL_MS   = 12000;   // 12 seconds to spell it out
    var LISTEN_PURPOSE_MS = 12000;   // 12 seconds to state the purpose
    var LISTEN_MESSAGE_MS = 15000;   // 15 seconds to record an extra message

    var MAX_WAIT_MS       = 300000;  // 5 minutes total wait for the admin
    var REMIND_EVERY_MS   = 30000;   // remind the visitor every 30 seconds
    var POLL_EVERY_MS     = 3000;    // check for the admin's reply every 3 seconds

    var SCAN_ATTEMPTS     = 8;       // how many times we try to find a face
    var SCAN_GAP_MS       = 1500;    // gap between scan attempts
    var DOUBLE_TAP_MS     = 400;     // two taps within this = a double tap


    // ===== SESSION STATE =====
    // These reset at the start of every visit.

    var sessionActive  = false;   // true from bell press until the visit ends
    var visitId        = null;    // the database row for this visit
    var visitorName    = null;    // who is at the door
    var cameraStream   = null;    // the webcam stream (null when the camera is off)
    var audioStream    = null;    // the microphone stream (stays on the whole time)
    var isRecordingMsg = false;   // true while recording a double-tap message
    var tapTimer       = null;    // used to tell a single tap from a double tap
    var botAudio       = new Audio();   // one reusable player, unlocked on the first bell tap
    var SILENT_SOUND   = "data:audio/wav;base64,UklGRrQBAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YZABAACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA";


    // =================================================================
    // SMALL HELPER FUNCTIONS
    // =================================================================

    // Pauses for a number of milliseconds
    function sleep(ms) {
        return new Promise(function (resolve) { setTimeout(resolve, ms); });
    }

    // Updates the status line under the bell
    function setStatus(text, color) {
        statusLine.textContent = text;
        statusLine.className = "status-line " + (color || "");
    }

    // Shows what the bot just said as text on screen
    function showSpeech(text) {
        speechBox.textContent = text;
    }

    // Saves one line of the conversation to the database so the admin
    // can read the whole exchange later in the visitor log.
    function logLine(speaker, text) {
        if (!visitId || !text) return;
        fetch("/api/log_line", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ visit_id: visitId, speaker: speaker, text: text })
        }).catch(function (e) { console.error("Log error:", e); });
    }

    // Speaks text out loud and waits until the audio finishes playing,
    // so we never start listening while the bot is still talking.
    async function speak(text) {
        showSpeech(text);
        logLine("BOT", text);

        try {
            var res = await fetch("/api/tts", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: text })
            });
            var data = await res.json();
            if (!data.audio) return;

            await new Promise(function (resolve) {
                botAudio.src = data.audio;
                botAudio.onended = resolve;
                botAudio.onerror = resolve;
                botAudio.play().catch(function (e) { console.error("Play error:", e); resolve(); });
            });
        } catch (e) {
            console.error("Speak error:", e);
        }
    }

    // Records the microphone for a set time, then sends the audio to the
    // server for transcription. Returns the text, or "" if nothing was heard.
    async function listen(ms) {
        if (!audioStream) return "";
        setStatus("LISTENING...", "yellow");

        var chunks = [];
        var recorder = new MediaRecorder(audioStream);
        recorder.ondataavailable = function (e) { chunks.push(e.data); };

        var finished = new Promise(function (resolve) { recorder.onstop = resolve; });

        recorder.start();
        await sleep(ms);
        recorder.stop();
        await finished;

        setStatus("THINKING...", "yellow");
        return await transcribe(new Blob(chunks, { type: "audio/webm" }));
    }

    // Sends an audio blob to the server and gets back the text
    async function transcribe(blob) {
        var form = new FormData();
        form.append("audio", blob, "speech.webm");
        try {
            var res = await fetch("/api/transcribe", { method: "POST", body: form });
            var data = await res.json();
            return (data.text || "").trim();
        } catch (e) {
            console.error("Transcribe error:", e);
            return "";
        }
    }

    // Grabs the current video frame as a base64 JPEG string
    function captureFrame() {
        if (!video.videoWidth || !video.videoHeight) return null;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
        return canvas.toDataURL("image/jpeg");
    }


    // =================================================================
    // CAMERA ON / OFF
    // The camera is OFF by default and only turns on after the bell.
    // =================================================================

    async function cameraOn() {
        try {
            cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
            video.srcObject = cameraStream;
            cameraWrap.classList.add("on");
            return true;
        } catch (err) {
            console.error("Camera error:", err);
            setStatus("CAMERA NOT AVAILABLE", "red");
            return false;
        }
    }

    function cameraOff() {
        if (cameraStream) {
            // Stop every video track so the camera light goes off
            cameraStream.getTracks().forEach(function (track) { track.stop(); });
            cameraStream = null;
        }
        video.srcObject = null;
        cameraWrap.classList.remove("on");
    }


    // =================================================================
    // MICROPHONE
    // The mic stays on for the whole page so we can record instantly.
    // =================================================================

    async function setupMicrophone() {
        try {
            var stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            audioStream = stream;
        } catch (err) {
            console.error("Microphone error:", err);
            setStatus("MICROPHONE NOT AVAILABLE", "red");
        }
    }

    setupMicrophone();


    // =================================================================
    // THE BELL BUTTON
    // One tap  = start a visit
    // Two taps = record an extra message for the admin
    // =================================================================

    bellButton.addEventListener("click", function () {
        // Unlock audio on the tap. Browsers only allow sound that was started
        // by a real user action, so we play a short silent clip here to open
        // the channel; after this the bot's voice plays on its own.
        try {
            botAudio.src = SILENT_SOUND;
            botAudio.play().then(function () { botAudio.pause(); botAudio.currentTime = 0; }).catch(function () {});
        } catch (e) {}

        // If a tap is already waiting, this is the second tap of a double tap
        if (tapTimer) {
            clearTimeout(tapTimer);
            tapTimer = null;
            handleDoubleTap();
            return;
        }

        // Otherwise wait a moment to see whether a second tap arrives
        tapTimer = setTimeout(function () {
            tapTimer = null;
            handleSingleTap();
        }, DOUBLE_TAP_MS);
    });

    function handleSingleTap() {
        if (sessionActive) return;   // a visit is already running
        startVisit();
    }

    function handleDoubleTap() {
        // Only useful once we have a visit to attach the message to
        if (!visitId || isRecordingMsg) return;
        recordExtraMessage();
    }


    // =================================================================
    // STEP 1 — THE VISIT STARTS
    // =================================================================

    async function startVisit() {
        sessionActive = true;
        visitId = null;
        visitorName = null;

        bellButton.disabled = true;
        bellButton.classList.add("active");

        setStatus("STARTING...", "yellow");

        // --- Turn the camera on ---
        var ok = await cameraOn();
        if (!ok) {
            endSession();
            return;
        }

        // Give the camera a moment to focus
        setStatus("SCANNING...", "yellow");
        await sleep(1500);

        // --- Scan for a face ---
        var result = await scanForFace();

        if (result.status === "no_face") {
            cameraOff();
            await speak("I could not see your face clearly. Please press the bell again and stand in front of the camera.");
            endSession();
            return;
        }

        if (result.status === "spoof_detected") {
            cameraOff();
            await speak("I could not verify that you are a real person. Please press the bell again.");
            endSession();
            return;
        }

        // --- Known face, or a new one? ---
        var isNewVisitor = false;

        if (result.status === "recognized") {
            visitorName = result.name;
            setStatus("RECOGNIZED: " + visitorName.toUpperCase(), "");
        } else {
            // New face — ask for the name and enroll them
            isNewVisitor = true;
            visitorName = await enrollNewVisitor();

            if (!visitorName) {
                cameraOff();
                await speak("I am sorry, I could not get your name. Please press the bell and try again.");
                endSession();
                return;
            }
        }

        // --- Take the photo for the admin, then turn the camera off ---
        var photo = captureFrame();
        cameraOff();
        setStatus("CAMERA OFF", "");

        // --- Create the ONE log row for this visit ---
        try {
            var res = await fetch("/api/start_visit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    name: visitorName,
                    is_new_visitor: isNewVisitor,
                    image: photo
                })
            });
            var data = await res.json();
            visitId = data.visit_id;
        } catch (err) {
            console.error("Start visit error:", err);
        }

        // --- Now the voice conversation begins ---
        // We pass isNewVisitor so the bot can greet a returning visitor
        // differently from someone it just met.
        await askPurpose(isNewVisitor);
    }


    // =================================================================
    // STEP 2 — SCAN FOR A FACE
    // Tries a few times, because the visitor may still be settling.
    // =================================================================

    async function scanForFace() {
        for (var attempt = 1; attempt <= SCAN_ATTEMPTS; attempt++) {
            var frame = captureFrame();

            if (frame) {
                try {
                    var res = await fetch("/api/verify_face", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ image: frame })
                    });
                    var data = await res.json();

                    if (data.status === "recognized") {
                        return { status: "recognized", name: data.name };
                    }
                    if (data.status === "unknown") {
                        return { status: "unknown" };
                    }
                    if (data.status === "spoof_detected") {
                        return { status: "spoof_detected" };
                    }
                    // "no_face" — keep trying
                } catch (err) {
                    console.error("Scan error:", err);
                }
            }

            await sleep(SCAN_GAP_MS);
        }

        return { status: "no_face" };
    }


    // =================================================================
    // STEP 3 — NEW VISITOR: GET THE NAME
    //
    // People answer in all sorts of ways:
    //   "my name is Alex", "you can call me Alex", "everyone calls me Alex"
    // We pull the name out of whatever they said, then ask them to SPELL it
    // so we save the correct spelling. The spelling wins if the two differ.
    // =================================================================

    async function enrollNewVisitor() {
        setStatus("NEW VISITOR", "blue");

        var MAX_TRIES = 3;

        for (var attempt = 1; attempt <= MAX_TRIES; attempt++) {

            // --- Ask for the name ---
            if (attempt === 1) {
                await speak("Hello. I am GateKeeper, a door assistant prototype. I do not recognize you. May I know your name?");
            } else {
                await speak("Let us try once more. May I know your name?");
            }

            var spokenName = await listen(LISTEN_NAME_MS);
            logLine("VISITOR", spokenName || "(nothing heard)");

            if (!spokenName) {
                await speak("I did not catch that.");
                continue;
            }

            // Pull just the name out of the sentence
            var heardName = "";
            try {
                var nameRes = await fetch("/api/extract_name", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ transcript: spokenName })
                });
                var nameData = await nameRes.json();
                if (nameData.status === "success") {
                    heardName = nameData.name;
                }
            } catch (err) {
                console.error("Name extraction error:", err);
            }

            // --- Ask them to spell it ---
            if (heardName) {
                await speak("Thank you " + heardName + ". Could you spell your name for me, one letter at a time?");
            } else {
                await speak("Could you spell your name for me, one letter at a time?");
            }

            var spelled = await listen(LISTEN_SPELL_MS);
            logLine("VISITOR", spelled || "(nothing heard)");

            if (!spelled) {
                await speak("I did not catch the spelling.");
                continue;
            }

            // Turn "A L E X" into "Alex"
            var spelledName = "";
            var spelledLetters = "";
            try {
                var spellRes = await fetch("/api/parse_spelled_name", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ transcript: spelled })
                });
                var spellData = await spellRes.json();
                if (spellData.status === "success") {
                    spelledName = spellData.name;
                    spelledLetters = spellData.letters;
                }
            } catch (err) {
                console.error("Spelling error:", err);
            }

            if (!spelledName) {
                await speak("I did not hear any letters.");
                continue;
            }

            // --- Cross match: does the spelling agree with what we heard? ---
            var finalName = spelledName;   // the spelling is the more reliable one

            if (heardName && heardName.toLowerCase() === spelledName.toLowerCase()) {
                // Both agree — no need to double check
                await speak("Got it, " + finalName + ".");
            } else {
                // They differ, so read the spelling back and confirm
                await speak("I have " + spelledLetters + ". " + finalName + ". Is that correct?");

                var answer = (await listen(5000)).toLowerCase();
                logLine("VISITOR", answer || "(nothing heard)");

                var saidYes = answer.indexOf("yes") >= 0 ||
                              answer.indexOf("yeah") >= 0 ||
                              answer.indexOf("correct") >= 0 ||
                              answer.indexOf("right") >= 0;

                if (!saidYes) {
                    await speak("Sorry about that.");
                    continue;
                }
            }

            // --- Save the face with the confirmed name ---
            var frame = captureFrame();
            try {
                var enrollRes = await fetch("/api/enroll_user", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name: finalName, image: frame })
                });
                var enrollData = await enrollRes.json();

                if (enrollData.status === "success") {
                    return finalName;
                }

                await speak("I could not capture your face clearly. Please look at the camera.");
            } catch (err) {
                console.error("Enroll error:", err);
            }
        }

        return null;   // could not get a name after 3 tries
    }


    // =================================================================
    // STEP 4 — ASK THE PURPOSE, THEN NOTIFY THE ADMIN
    // =================================================================

    async function askPurpose(isNewVisitor) {
        // Someone we have met before gets a warmer "welcome back".
        // Someone we just enrolled has already been greeted during enrollment,
        // so we simply move on to the question.
        if (isNewVisitor) {
            await speak("Thank you " + visitorName + ". May I know the purpose of your visit today?");
        } else {
            await speak("Welcome back " + visitorName + ". What makes you visit today?");
        }

        var purpose = await listen(LISTEN_PURPOSE_MS);
        logLine("VISITOR", purpose || "(nothing heard)");

        var purposeText = purpose || "No purpose stated";

        // Save the purpose onto the same visit row
        try {
            await fetch("/api/set_purpose", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ visit_id: visitId, purpose: purposeText })
            });
        } catch (err) {
            console.error("Set purpose error:", err);
        }

        await speak("Thank you " + visitorName + ". I have notified the admin. Please wait a moment.");

        // Now wait for the admin
        await waitForAdmin();
    }


    // =================================================================
    // STEP 5 — WAIT FOR THE ADMIN (up to 5 minutes)
    //
    // Every 30 seconds we tell the visitor we are still trying, and remind
    // them of the emergency number and the double tap option.
    // =================================================================

    async function waitForAdmin() {
        setStatus("WAITING FOR THE ADMIN", "yellow");

        var waited = 0;
        var sinceLastReminder = 0;

        while (waited < MAX_WAIT_MS) {

            // Don't poll while the visitor is recording a message
            if (!isRecordingMsg) {

                // --- Has the admin replied? ---
                try {
                    var res = await fetch("/api/pending_reply/" + visitId);
                    var data = await res.json();

                    if (data.status === "replied" && data.reply) {
                        setStatus("ADMIN REPLIED", "");
                        await speak(data.reply);
                        await sleep(1500);
                        await speak("Thank you for visiting. Goodbye.");
                        endSession();
                        return;
                    }
                } catch (err) {
                    console.error("Poll error:", err);
                }

                // --- Time for a reminder? ---
                if (sinceLastReminder >= REMIND_EVERY_MS) {
                    sinceLastReminder = 0;
                    await speak(
                        "We are still trying to connect with the admin. " +
                        "If you have an emergency, please call " + spacedDigits(ADMIN_PHONE) + ", " +
                        "or email " + ADMIN_EMAIL + ". " +
                        "Or double tap the bell to record a new message."
                    );
                    setStatus("WAITING FOR THE ADMIN", "yellow");
                }
            }

            await sleep(POLL_EVERY_MS);
            waited += POLL_EVERY_MS;
            sinceLastReminder += POLL_EVERY_MS;
        }

        // --- 5 minutes are up and there was no reply ---
        try {
            await fetch("/api/end_visit", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ visit_id: visitId, status: "timeout" })
            });
        } catch (err) {
            console.error("End visit error:", err);
        }

        setStatus("NO RESPONSE", "red");
        await speak(
            "I am sorry " + visitorName + ", the admin is not available right now. " +
            "You can call " + spacedDigits(ADMIN_PHONE) + ", " +
            "or email " + ADMIN_EMAIL + ". " +
            "Your message has been saved. Thank you for visiting."
        );

        endSession();
    }

    // Phone numbers are read much more clearly if the digits are separated,
    // so "3462566843" becomes "3 4 6 2 5 6 6 8 4 3" for the voice.
    function spacedDigits(phone) {
        return String(phone).split("").join(" ");
    }


    // =================================================================
    // DOUBLE TAP — RECORD AN EXTRA MESSAGE
    // The message is saved onto the same visit row, so the admin sees it
    // in the same notification card and the same log entry.
    // =================================================================

    async function recordExtraMessage() {
        isRecordingMsg = true;

        await speak("Go ahead, I am recording your message now.");

        statusLine.innerHTML = '<span class="rec-dot"></span>RECORDING MESSAGE...';
        statusLine.className = "status-line red";

        var message = await listen(LISTEN_MESSAGE_MS);
        logLine("VISITOR", message || "(nothing heard)");

        if (message) {
            try {
                await fetch("/api/add_message", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ visit_id: visitId, message: message })
                });
            } catch (err) {
                console.error("Add message error:", err);
            }
            await speak("Thank you. Your message has been sent to the admin.");
        } else {
            await speak("I did not hear anything. Double tap the bell to try again.");
        }

        setStatus("WAITING FOR THE ADMIN", "yellow");
        isRecordingMsg = false;
    }


    // =================================================================
    // END THE SESSION — back to idle, camera off, bell ready again
    // =================================================================

    function endSession() {
        cameraOff();

        sessionActive  = false;
        visitId        = null;
        visitorName    = null;
        isRecordingMsg = false;

        bellButton.disabled = false;
        bellButton.classList.remove("active");

        setStatus("Press the bell to begin", "");

        // Clear the last spoken line after a few seconds
        setTimeout(function () { showSpeech(""); }, 6000);
    }

});
