document.addEventListener("DOMContentLoaded", () => {
    const video = document.getElementById("webcam-feed");
    const canvas = document.getElementById("frame-capture");
    const chatWindow = document.getElementById("chat-window");
    const authStatus = document.getElementById("auth-status");
    const micBtn = document.getElementById("mic-btn");
    const textInput = document.getElementById("text-input");
    const sendBtn = document.getElementById("send-btn");

    let currentUser = null;
    let isEnrolling = false;
    let authInterval = null;
    let mediaRecorder = null;
    let audioChunks = [];

    // Append a message block to the terminal chat window
    function appendMessage(sender, text, isSystem = false) {
        const msgDiv = document.createElement("div");
        msgDiv.className = isSystem ? "system-msg" : "chat-msg";
        msgDiv.innerHTML = `<span class="msg-sender">${sender}:</span> ${text}`;
        chatWindow.appendChild(msgDiv);
        chatWindow.scrollTop = chatWindow.scrollHeight;
    }

    // Play base64 audio string returned by gTTS
    function playAudio(audioBase64) {
        const audio = new Audio(audioBase64);
        audio.play().catch(e => console.error("Audio playback error:", e));
    }

    // Enable chat input controls upon successful authentication
    function enableControls() {
        micBtn.disabled = false;
        textInput.disabled = false;
        sendBtn.disabled = false;
        textInput.placeholder = "Type your prompt here...";
    }

    // Capture current video frame to base64 format
    function captureFrame() {
        if (!video.videoWidth || !video.videoHeight) return null;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        return canvas.toDataURL("image/jpeg");
    }

    // Step 1: Start Webcam Feed
    navigator.mediaDevices.getUserMedia({ video: true, audio: true })
        .then(stream => {
            video.srcObject = stream;
            // Setup MediaRecorder for Mic Button
            const audioTrack = stream.getAudioTracks()[0];
            if (audioTrack) {
                const audioStream = new MediaStream([audioTrack]);
                mediaRecorder = new MediaRecorder(audioStream);

                mediaRecorder.ondataavailable = event => {
                    audioChunks.push(event.data);
                };

                mediaRecorder.onstop = async () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
                    audioChunks = [];
                    await processVoiceInput(audioBlob);
                };
            }

            authStatus.textContent = "SCANNING BIOMETRICS...";
            authStatus.className = "status-badge yellow";
            // Check face recognition every 2 seconds
            authInterval = setInterval(verifyFaceFrame, 2000);
        })
        .catch(err => {
            console.error("Camera/Mic access error:", err);
            authStatus.textContent = "CAMERA/MIC ACCESS DENIED";
            authStatus.className = "status-badge red";
            appendMessage("SYSTEM", "Error: Failed to access camera or microphone.", true);
        });

    // Step 2: Periodically verify face against API
    async function verifyFaceFrame() {
        if (currentUser || isEnrolling) return;

        const frameData = captureFrame();
        if (!frameData) return;

        try {
            const res = await fetch("/api/verify_face", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: frameData })
            });
            const data = await res.json();

            if (data.status === "recognized") {
                clearInterval(authInterval);
                currentUser = data.name;
                authStatus.textContent = `AUTHENTICATED: ${currentUser.toUpperCase()}`;
                authStatus.className = "status-badge green";
                
                const identityStatus = document.getElementById("identity-status");
                if (identityStatus) identityStatus.innerHTML = `User: <span class="text-success">${currentUser}</span>`;

                appendMessage("SYSTEM", `Welcome ${currentUser}. Access granted.`, true);
                enableControls();
            } else if (data.status === "unknown") {
                clearInterval(authInterval);
                startEnrollmentFlow();
            }
        } catch (err) {
            console.error("Verification endpoint error:", err);
        }
    }

    // Step 3: Handle Auto-Enrollment Flow for new users
    async function startEnrollmentFlow() {
        isEnrolling = true;
        authStatus.textContent = "UNKNOWN USER - ENROLLING";
        authStatus.className = "status-badge yellow";

        appendMessage("SYSTEM", "Unknown biometric profile. Initiating enrollment protocol...", true);
        
        const userName = prompt("System: Unrecognized user face. Please enter your name to enroll:");
        if (!userName || userName.trim() === "") {
            appendMessage("SYSTEM", "Enrollment canceled. Retrying authentication scan...", true);
            isEnrolling = false;
            authInterval = setInterval(verifyFaceFrame, 2000);
            return;
        }

        const frameData = captureFrame();
        try {
            const res = await fetch("/api/enroll_user", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ name: userName.trim(), image: frameData })
            });
            const data = await res.json();

            if (data.status === "success") {
                currentUser = data.name;
                authStatus.textContent = `ENROLLED: ${currentUser.toUpperCase()}`;
                authStatus.className = "status-badge green";

                appendMessage("SYSTEM", `Welcome ${currentUser}, your face profile has been enrolled. Access granted.`, true);
                enableControls();
            } else {
                appendMessage("SYSTEM", `Enrollment failed: ${data.message}. Retrying scan...`, true);
                isEnrolling = false;
                authInterval = setInterval(verifyFaceFrame, 2000);
            }
        } catch (err) {
            console.error("Enrollment error:", err);
            isEnrolling = false;
            authInterval = setInterval(verifyFaceFrame, 2000);
        }
    }

    // Step 4 & 5: Message Dispatching & Speech Synthesis
    async function sendMessage(text) {
        if (!text || text.trim() === "") return;

        appendMessage(currentUser || "USER", text);
        textInput.value = "";

        try {
            const chatRes = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: text, user_name: currentUser })
            });
            const chatData = await chatRes.json();
            const reply = chatData.response;

            appendMessage("CLAUDE", reply);

            // Fetch TTS audio
            const ttsRes = await fetch("/api/tts", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: reply })
            });
            const ttsData = await ttsRes.json();
            if (ttsData.audio) {
                playAudio(ttsData.audio);
            }
        } catch (err) {
            console.error("Chat communication error:", err);
            appendMessage("SYSTEM", "Error retrieving assistant response.", true);
        }
    }

    // Process recorded audio blob via /api/transcribe endpoint
    async function processVoiceInput(audioBlob) {
        const formData = new FormData();
        formData.append("audio", audioBlob, "speech.wav");

        appendMessage("SYSTEM", "Transcribing audio input...", true);
        try {
            const res = await fetch("/api/transcribe", {
                method: "POST",
                body: formData
            });
            const data = await res.json();

            if (data.text) {
                await sendMessage(data.text);
            } else {
                appendMessage("SYSTEM", "Could not transcribe audio. Please try speaking clearer or typing.", true);
            }
        } catch (err) {
            console.error("STT error:", err);
            appendMessage("SYSTEM", "Error processing voice recording.", true);
        }
    }

    // Event Listener: Send Button
    sendBtn.addEventListener("click", () => {
        sendMessage(textInput.value);
    });

    // Event Listener: Press Enter in Input Field
    textInput.addEventListener("keypress", (e) => {
        if (e.key === "Enter") {
            sendMessage(textInput.value);
        }
    });

    // Event Listener: Hold-to-Talk Mic Button
    micBtn.addEventListener("mousedown", () => {
        if (mediaRecorder && mediaRecorder.state === "inactive") {
            audioChunks = [];
            mediaRecorder.start();
            micBtn.classList.add("recording");
            micBtn.textContent = "RECORDING...";
        }
    });

    micBtn.addEventListener("mouseup", () => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
            mediaRecorder.stop();
            micBtn.classList.remove("recording");
            micBtn.textContent = "HOLD TO TALK";
        }
    });
});