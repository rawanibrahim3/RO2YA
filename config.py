# config.py
"""
Configuration file for the Smart Glasses AI System.
Defines API keys, camera source, and Neural Text-to-Speech (TTS) settings.
"""

import os


def _load_env_file():
    """Load KEY=VALUE lines from a .env file next to this file (if it exists).
    Variables already set in Windows (setx) are NOT overridden."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()

# Retrieve API Key from the environment or from the .env file
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Camera input source (0 = default integrated camera, 1 = external USB/glasses camera)
CAMERA_SOURCE = 0

# Neural Text-to-Speech (Edge-TTS) settings
# Arabic Voice: 'ar-SA-ZariyahNeural' (Default) | 'ar-AE-FatimaNeural' | 'ar-EG-ShakirNeural'
TTS_VOICE = os.environ.get("TTS_VOICE", "ar-SA-ZariyahNeural")

# English Voice for reading academic/lecture texts: 'en-US-JennyNeural'
ENGLISH_TTS_VOICE = os.environ.get("ENGLISH_TTS_VOICE", "en-US-JennyNeural")

# Speech Rate: "+0%" corresponds to natural human speaking speed
TTS_RATE = os.environ.get("TTS_RATE", "+0%")