document.addEventListener("DOMContentLoaded", async () => {
    const feed = document.getElementById("notifications-feed");
    try {
        const res = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: "Check all notifications" })
        });
        const data = await res.json();
        
        // Formats notification Markdown output cleanly on panel load
        if (data.reply && typeof marked !== "undefined") {
            feed.innerHTML = marked.parse(data.reply);
        } else {
            feed.innerText = data.reply || "No notifications.";
        }
    } catch (e) {
        feed.innerText = "Failed to load notifications feed.";
    }
});