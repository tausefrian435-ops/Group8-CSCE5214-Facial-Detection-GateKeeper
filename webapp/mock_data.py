# webapp/mock_data.py
# Server-side mock notification dataset used by the check_notifications tool.

MOCK_NOTIFICATIONS = [
    {
        "id": 1,
        "from": "Joseph Evans",
        "source": "outlook",
        "time": "10:15 AM",
        "preview": "Hey Rian, did you get a chance to review the Phase 1 architecture write-up?",
        "unread": True
    },
    {
        "id": 2,
        "from": "Michelle Dogo",
        "source": "teams",
        "time": "11:30 AM",
        "preview": "Can we sync on the UI layout for the dashboard before the lab session?",
        "unread": True
    },
    {
        "id": 3,
        "from": "Benjamin Imhonde",
        "source": "slack",
        "time": "01:05 PM",
        "preview": "Pushed the updated SQLite schema draft to the shared repo.",
        "unread": False
    }
]