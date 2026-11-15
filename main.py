# main.py
"""
Smart Glasses for the Visually Impaired - Master Application.
Integrates hands-free voice activity detection (VAD), Neural Speech (Edge-TTS),
OpenCV camera streaming, and Google Gemini Multimodal Vision Intelligence.
"""

import sys
import os

# Set UTF-8 encoding for Windows standard output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import cv2
import threading
import time
import queue
import asyncio
import tempfile
import ctypes
import re
import unicodedata
import winsound
import traceback

import sounddevice as sd
import speech_recognition as sr
import numpy as np

from config import CAMERA_SOURCE, GEMINI_API_KEY, TTS_VOICE, TTS_RATE, ENGLISH_TTS_VOICE
from gemini_brain import GeminiVisionBrain

# Check for local operating system Arabic voice as emergency backup
arabic_backup_voice_id = None
try:
    import pyttsx3
    tts_backup = pyttsx3.init()
    tts_backup.setProperty('rate', 150)
    for v in tts_backup.getProperty('voices'):
        v_langs = [str(l).lower() for l in getattr(v, 'languages', [])]
        v_name = getattr(v, 'name', '').lower()
        if any('ar' in l for l in v_langs) or 'arabic' in v_name or 'hoda' in v_name:
            arabic_backup_voice_id = v.id
            break
except Exception:
    tts_backup = None


def normalize_egyptian_for_tts(text):
    """
    Phonetic and grammatical normalization for accurate Egyptian dialect speech synthesis.
    Adjusts sensitive words and chat loanwords to ensure natural human pronunciation.
    """
    if not text:
        return ""

    t = text

    # 1. Letter normalization and common typos in Egyptian dialect
    t = re.sub(r'\bتانى\b', 'تاني', t)
    t = re.sub(r'\bيريت\b', 'يا ريت', t)
    t = re.sub(r'\bياريت\b', 'يا ريت', t)
    t = re.sub(r'\bجماعه\b', 'جماعة', t)

    # 2. English chat loanwords for natural phonetics
    t = re.sub(r'\bبرايفت\b', 'private', t)
    t = re.sub(r'\bكومنت\b', 'comment', t)
    t = re.sub(r'\bكومنتات\b', 'comments', t)
    t = re.sub(r'\bمسدج\b', 'message', t)
    t = re.sub(r'\bمسدجات\b', 'messages', t)
    t = re.sub(r'\bشير\b', 'share', t)
    t = re.sub(r'\bبوست\b', 'post', t)
    t = re.sub(r'\bبوستات\b', 'posts', t)
    t = re.sub(r'\bانبوكس\b', 'inbox', t)
    t = re.sub(r'\bشات\b', 'chat', t)
    t = re.sub(r'\bكول\b', 'call', t)

    # 3. Phonetic diacritics on sensitive Egyptian words to prevent incorrect classical Arabic pronunciation
    egyptian_rules = [
        (r'\bمش\b', 'مِش'),
        (r'\bبرد\b', 'بَرُدّ'),
        (r'\bهرد\b', 'هَرُدّ'),
        (r'\bمحدش\b', 'مَحَدِّش'),
        (r'\bعايز\b', 'عايِز'),
        (r'\bعايزه\b', 'عايزَة'),
        (r'\bعايزة\b', 'عايزَة'),
        (r'\bشايف\b', 'شايِف'),
        (r'\bشايفه\b', 'شايفَة'),
        (r'\bشايفة\b', 'شايفَة'),
        (r'\bعشان\b', 'عَشان'),
        (r'\bعلشان\b', 'عَلَشان'),
        (r'\bكده\b', 'كِدَه'),
        (r'\bكدا\b', 'كِدَه'),
        (r'\bدلوقتي\b', 'دِلوَقْتي'),
        (r'\bالنهارده\b', 'النَّهارْدَة'),
        (r'\bالنهاردة\b', 'النَّهارْدَة'),
        (r'\bامبارح\b', 'إمْبارِح'),
        (r'\bإمبارح\b', 'إمْبارِح'),
        (r'\bبكره\b', 'بُكْرَة'),
        (r'\bبكرا\b', 'بُكْرَة'),
        (r'\bشوية\b', 'شُوَيَّة'),
        (r'\bشويه\b', 'شُوَيَّة'),
        (r'\bكتير\b', 'كِتير'),
        (r'\bقوي\b', 'قَوِي'),
        (r'\bمعلش\b', 'مَعْلِش'),
        (r'\bازاي\b', 'إزَّاي'),
        (r'\bإزاي\b', 'إزَّاي'),
        (r'\bفين\b', 'فِين'),
        (r'\bليه\b', 'لِيه'),
        (r'\bايه\b', 'إيه'),
        (r'\bمفيش\b', 'ما فيش'),
        (r'\bمافيش\b', 'ما فيش'),
        (r'\bيلا\b', 'يَلّا'),
        (r'\bبرضه\b', 'بَرْضُه'),
        (r'\bبرضو\b', 'بَرْضُه'),
        (r'\bطب\b', 'طَب'),
        (r'\bميتين\b', 'مِيتِين'),
        (r'\bجنيه\b', 'جِنيه'),
        (r'\bجنيهات\b', 'جِنيهات'),
        (r'\bفلوس\b', 'فِلوس'),
        (r'\bفكه\b', 'فَكَّة'),
        (r'\bفكة\b', 'فَكَّة'),
    ]
    for pat, rep in egyptian_rules:
        t = re.sub(pat, rep, t)

    # 4. Insert natural breathing pauses (commas) before conjunctions and negations
    t = re.sub(r'(\S+)\s+(مِش|يا ريت|عَشان|عَلَشان|لكن)\b', r'\1، \2', t)
    # Clean redundant punctuation
    t = re.sub(r'([،,])+', '،', t)
    t = re.sub(r'\s+([،,.])', r'\1', t)

    return t


def clean_text_for_speech(text):
    """Sanitize text to guarantee natural speech output without symbols or code leaks."""
    if not text:
        return ""

    cleaned = str(text).strip()

    # Protection against raw technical stack traces or API leaks
    error_signals = [
        "traceback", "exception", "error:", "google.genai", "http:", "https:",
        "status_code", "clienterror", "api_key", "internal server"
    ]
    if any(sig in cleaned.lower() for sig in error_signals):
        print(f"[Audio Protection]: Technical error message blocked from speech output: {cleaned}")
        return "عذراً، حدث تعثر مؤقت أثناء المعالجة، يرجى المحاولة مرة ثانية."

    # Dates, fractions and math symbols: convert to spoken words instead of deleting them
    cleaned = re.sub(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b', r'\1 شهر \2 سنة \3', cleaned)
    cleaned = re.sub(r'\b(\d{1,2})/(\d{4})\b', r'شهر \1 سنة \2', cleaned)
    cleaned = re.sub(r'(\d)\s*/\s*(\d)', r'\1 على \2', cleaned)
    _ar = len(re.findall(r'[\u0600-\u06FF]', cleaned))
    _en = len(re.findall(r'[a-zA-Z]', cleaned))
    if _en > _ar:
        _eq, _plus, _sq, _cu = " equals ", " plus ", " squared", " cubed"
    else:
        _eq, _plus, _sq, _cu = " يساوي ", " زائد ", " تربيع", " تكعيب"
    cleaned = re.sub(r'\^\s*2\b', _sq, cleaned)
    cleaned = re.sub(r'\^\s*3\b', _cu, cleaned)
    cleaned = cleaned.replace("=", _eq).replace("+", _plus).replace("/", " ")

    # Strip markdown and asterisk formatting tokens
    bad_tokens = [
        "*", "#", "_", "`", "~", ">", "[", "]", "\\", "^"
    ]
    for token in bad_tokens:
        cleaned = cleaned.replace(token, " ")

    # Decorative symbols (stars, bullets, emoji, arrows...) must never be spoken
    cleaned = re.sub(r'(?:\b(?:نجمة|نجمه|نجمتين|نجمتان|asterisks?|stars?)\b[\s،,.]*){2,}', ' ', cleaned, flags=re.IGNORECASE)
    allowed_punct = set(".,!?؟،؛:;-()'\"%…")
    cleaned = ''.join(
        ch for ch in cleaned
        if ch in "\n" or (
            unicodedata.category(ch) not in ("So", "Sk", "Sm", "Cf", "Co", "Cs", "Cn")
            and (not unicodedata.category(ch).startswith("P") or ch in allowed_punct)
        )
    )

    # Clean introductory prompt labels
    cleaned = re.sub(r'^(العنوان|المشهد|الوصف|التقرير|الرد)\s*[:\-]\s*', '', cleaned)

    # Apply phonetic normalization for Egyptian dialect
    cleaned = normalize_egyptian_for_tts(cleaned)

    # Normalize whitespace while preserving line breaks for structured text
    cleaned = re.sub(r'[^\S\r\n]+', ' ', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()

    # Ensure natural terminal punctuation for audio engine breathing stops
    if cleaned and not cleaned.endswith(('.', '!', '؟', '?')):
        cleaned += '.'

    return cleaned


def play_instant_beep():
    """Play an instant acoustic cue beep upon command reception."""
    try:
        winsound.Beep(1000, 100)
    except Exception:
        pass


def play_welcome_sound():
    """Play initial greeting from local audio file on startup."""
    def _run():
        welcome_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "welcome.mp3")
        if os.path.exists(welcome_file):
            print("\n[Smart Glasses]: Welcome! Smart Glasses initialized successfully. Speak at any time.\n")
            try:
                alias = f"wel_{int(time.time() * 1000)}"
                mci = ctypes.windll.winmm.mciSendStringW
                mci(f'open "{welcome_file}" type mpegvideo alias {alias}', None, 0, None)
                mci(f'play {alias} wait', None, 0, None)
                mci(f'close {alias}', None, 0, None)
            except Exception as e:
                print(f"[Welcome Audio Error]: {e}")
    t = threading.Thread(target=_run, daemon=True)
    t.start()


def get_speech_segments(text):
    """
    Detect language chunks (Arabic vs English) for seamless bilingual neural voice switching.
    - Pure English passages -> Spoken using native US voice (en-US-JennyNeural).
    - Arabic passages & chat -> Spoken using natural Arabic voice (ar-SA-ZariyahNeural).
    """
    if not text:
        return []

    total_ar = len(re.findall(r'[\u0600-\u06FF]', text))
    total_en = len(re.findall(r'[a-zA-Z]', text))

    # Completely English text
    if total_ar == 0 and total_en > 0:
        return [('en', text)]

    # Completely Arabic text
    if total_en == 0:
        return [('ar', text)]

    # Split text by sentence terminators
    chunks = re.split(r'([\n.?!؛]+)', text)
    segments = []
    current_text = ''

    for chunk in chunks:
        current_text += chunk
        if any(p in chunk for p in ['\n', '.', '!', '?', '؛']):
            s = current_text.strip()
            if s:
                ar_len = len(re.findall(r'[\u0600-\u06FF]', s))
                en_len = len(re.findall(r'[a-zA-Z]', s))
                lang = 'en' if (en_len > 10 and en_len > ar_len * 2) else 'ar'
                segments.append((lang, s))
            current_text = ''

    if current_text.strip():
        s = current_text.strip()
        ar_len = len(re.findall(r'[\u0600-\u06FF]', s))
        en_len = len(re.findall(r'[a-zA-Z]', s))
        lang = 'en' if (en_len > 10 and en_len > ar_len * 2) else 'ar'
        segments.append((lang, s))

    # Merge consecutive same-language segments to reduce file generation overhead
    merged = []
    for lang, part in segments:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, merged[-1][1] + ' ' + part)
        else:
            merged.append((lang, part))

    return merged if merged else [('ar', text)]


class SafeAudioManager:
    """Thread-safe audio manager with queue processing and Edge-TTS neural speech playback."""

    def __init__(self):
        self.speech_queue = queue.Queue()
        self.is_speaking = False  # Signal to prevent glasses from picking up its own voice
        self.worker_thread = threading.Thread(target=self._process_queue, daemon=True)
        self.worker_thread.start()

    def speak(self, text):
        clean_text = clean_text_for_speech(text)
        if clean_text:
            print(f"\n[Glasses Speech]: {clean_text}\n")
            self.speech_queue.put(clean_text)

    def _play_single_audio(self, text, voice=None):
        self.is_speaking = True
        temp_audio = None
        target_voice = voice or TTS_VOICE
        try:
            import edge_tts
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                temp_audio = fp.name

            async def _gen():
                comm = edge_tts.Communicate(text, target_voice, rate=TTS_RATE)
                await comm.save(temp_audio)

            # Generate neural audio with retry
            try:
                asyncio.run(_gen())
            except Exception as e_first:
                print(f"[TTS Retry attempt ({target_voice})]: {e_first}")
                time.sleep(0.3)
                asyncio.run(_gen())

            if os.path.exists(temp_audio) and os.path.getsize(temp_audio) > 0:
                alias = f"aud_{int(time.time() * 1000)}"
                mci = ctypes.windll.winmm.mciSendStringW
                mci(f'open "{temp_audio}" type mpegvideo alias {alias}', None, 0, None)
                mci(f'play {alias} wait', None, 0, None)
                mci(f'close {alias}', None, 0, None)
                return

        except Exception as e:
            print(f"[Edge-TTS Error ({target_voice})]: {e}")
            traceback.print_exc()
        finally:
            self.is_speaking = False
            if temp_audio and os.path.exists(temp_audio):
                try:
                    os.remove(temp_audio)
                except Exception:
                    pass

        # Fallback to system voice only if verified native Arabic is installed
        if tts_backup and arabic_backup_voice_id:
            try:
                self.is_speaking = True
                tts_backup.setProperty('voice', arabic_backup_voice_id)
                tts_backup.say(text)
                tts_backup.runAndWait()
            except Exception as e_bak:
                print(f"[Fallback TTS Error]: {e_bak}")
            finally:
                self.is_speaking = False

    def _process_queue(self):
        while True:
            text = self.speech_queue.get()
            segments = get_speech_segments(text)
            for lang, chunk in segments:
                v = ENGLISH_TTS_VOICE if lang == "en" else TTS_VOICE
                self._play_single_audio(chunk, voice=v)
            self.speech_queue.task_done()


class SmartGlassesApp:
    def __init__(self):
        print("=" * 60)
        print("Smart Glasses AI for the Visually Impaired - System Online")
        print(f"Default Neural Voice: {TTS_VOICE} (Speech Rate: {TTS_RATE})")
        print("=" * 60)

        self.audio = SafeAudioManager()
        self.brain = GeminiVisionBrain(GEMINI_API_KEY)

        # Initialize camera capture
        if sys.platform == "win32":
            self.cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(CAMERA_SOURCE)

        self.is_busy = False
        self.is_running = True
        self.status_text = "Hands-Free Listening Active - Speak or press hotkeys"

        # Start background hands-free voice activity detection (VAD) thread
        self.voice_thread = threading.Thread(target=self._auto_voice_loop, daemon=True)
        self.voice_thread.start()

    def _auto_voice_loop(self):
        """Continuous hands-free voice activity detection (VAD) loop."""
        # Wait for initial welcome audio to complete
        time.sleep(3.5)

        fs = 16000
        chunk_duration = 0.4  # 400ms audio chunk for speech onset detection
        chunk_samples = int(chunk_duration * fs)

        while self.is_running:
            # If glasses are speaking or analyzing, wait quietly
            if self.audio.is_speaking or self.is_busy:
                time.sleep(0.3)
                continue

            try:
                # Capture silent ambient probe in background
                sample = sd.rec(chunk_samples, samplerate=fs, channels=1, dtype='int16')
                sd.wait()

                if self.audio.is_speaking or self.is_busy:
                    continue

                max_amp = np.max(np.abs(sample)) if len(sample) > 0 else 0
                rms = np.sqrt(np.mean(sample.astype(np.float32)**2)) if len(sample) > 0 else 0

                # Human voice energy threshold detection
                if max_amp > 100 or rms > 10.0:
                    self.status_text = "Listening to your voice..."
                    print("\n[Microphone] Voice activity detected... Recording sentence...")

                    # Record remaining speech for 4.5 seconds to capture complete sentence
                    remaining_duration = 4.5
                    remaining_samples = sd.rec(int(remaining_duration * fs), samplerate=fs, channels=1, dtype='int16')
                    sd.wait()

                    # Concatenate onset sample with continuation buffer
                    full_audio = np.concatenate([sample, remaining_samples], axis=0)

                    if not self.audio.is_speaking and not self.is_busy:
                        r = sr.Recognizer()
                        audio_data = sr.AudioData(full_audio.tobytes(), fs, 2)
                        try:
                            spoken_text = r.recognize_google(audio_data, language="ar-EG")
                            spoken = spoken_text.strip()
                            if spoken:
                                print(f"[Recognized Speech]: {spoken}")
                                play_instant_beep()
                                ret, frame = self.cap.read()
                                if ret and frame is not None:
                                    self.process_spoken_command(spoken, frame.copy())
                        except (sr.UnknownValueError, sr.RequestError):
                            # Ignore ambient transients or unintelligible noise
                            pass
            except Exception:
                time.sleep(0.3)

    def record_and_listen(self, duration=5.5, fs=16000, play_beep=True):
        """Manual listen function triggered by Space/Enter key with generous timeout."""
        try:
            if play_beep:
                play_instant_beep()
            self.status_text = "Listening... Speak your command"
            print("\n[Microphone] Listening... Please speak...")

            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
            sd.wait()

            r = sr.Recognizer()
            audio_data = sr.AudioData(recording.tobytes(), fs, 2)
            spoken_text = r.recognize_google(audio_data, language="ar-EG")
            print(f"[Recognized Speech]: {spoken_text}")
            return spoken_text.strip()
        except Exception:
            return ""

    def _run_async_task(self, task_name, frame, query_text=None):
        """Execute asynchronous AI vision task without blocking UI thread."""
        self.is_busy = True
        play_instant_beep()

        try:
            if task_name == "read":
                self.status_text = "Reading Lecture..."
                res = self.brain.read_document(frame)
                self.audio.speak(res)

            elif task_name == "describe":
                self.status_text = "Describing Colors & Scene..."
                res = self.brain.describe_scene(frame)
                self.audio.speak(res)

            elif task_name == "safety":
                self.status_text = "Checking Safety..."
                res = self.brain.check_safety(frame)
                self.audio.speak(res)

            elif task_name == "chair":
                self.status_text = "Finding Chair..."
                res = self.brain.find_empty_chair(frame)
                self.audio.speak(res)

            elif task_name == "explain":
                self.status_text = "Explaining / Translating Lecture..."
                res = self.brain.explain_lecture(frame)
                self.audio.speak(res)

            elif task_name == "money":
                self.status_text = "Counting Egyptian Currency..."
                res = self.brain.count_money(frame)
                self.audio.speak(res)

            elif task_name == "medicine":
                self.status_text = "Checking Medicine & Expiry..."
                res = self.brain.check_medicine(frame)
                self.audio.speak(res)

            elif task_name == "find":
                target = query_text or "الغرض المفقود"
                self.status_text = f"Searching for {target}..."
                res = self.brain.find_lost_item(frame, target)
                self.audio.speak(res)

            elif task_name == "transit":
                self.status_text = "Reading Transit & Signs..."
                res = self.brain.read_transit_and_signs(frame)
                self.audio.speak(res)

            elif task_name == "remember_face":
                person = query_text or "شخص"
                self.status_text = f"Remembering {person}..."
                res = self.brain.remember_face(frame, person)
                self.audio.speak(res)

            elif task_name == "custom":
                self.status_text = "Answering Question..."
                res = self.brain.answer_question(frame, query_text)
                self.audio.speak(res)

        except Exception as e:
            print(f"\n[Unexpected Error during task {task_name}]: {e}")
            traceback.print_exc()
            self.audio.speak("عذراً، حدث تعثر غير متوقع، يرجى المحاولة مرة ثانية.")
        finally:
            self.status_text = "Ready - Speak or press hotkeys"
            self.is_busy = False

    def trigger_task(self, task_name, frame, query_text=None):
        if self.is_busy:
            return
        t = threading.Thread(target=self._run_async_task, args=(task_name, frame, query_text), daemon=True)
        t.start()

    def process_spoken_command(self, voice_text, frame):
        """Intelligent intent classification and voice command dispatcher."""
        t = voice_text.lower().strip()
        print(f"\n[Voice Command Dispatcher]: Received '{voice_text}'")

        # 1. Knowledge base, encyclopedic, historical, or visual Q&A
        knowledge_keywords = [
            "مين", "مين ده", "مين دي", "مين هو", "مين هي", "مين اللي", "عارف مين", "تعرف مين",
            "تاريخ", "ثورة", "حرب", "معركة", "ملك", "فراعنة", "فرعون", "رئيس", "سنة كام", "عام كام",
            "فنان", "فنانة", "ممثل", "ممثلة", "مطرب", "مطربة", "مغني", "مغنية", "ملحن", "مخرج",
            "مسلسل", "مسلسلات", "فيلم", "افلام", "أفلام", "مسرحية", "برنامج", "برامج", "تلفزيون",
            "ماسبيرو", "إذاعة", "اذاعة", "اغنية", "أغنية", "مؤلف", "كاتب", "أديب", "شاعر", "عالم",
            "سياسي", "وزير", "سفير", "قصة", "حكاية", "احكيلي", "كلمني عن", "معلومات عن",
            "سؤال", "سؤالي", "عايز اعرف", "عايز أعرف", "قولي عن", "إيه هو", "ايه هو", "ما هو", "ما هي",
            "حالي", "الحالي", "حاليا", "دلوقتي", "دلوقت", "جديد", "جديدة", "لاعب", "كورة", "كرة", "مدرب",
            "مذيع", "مذيعة", "توك شو", "بودكاست", "يوتيوب", "الدحيح", "صلاح", "مرموش", "صانع محتوى", "تريند",
            "رجل اعمال", "رجال اعمال", "رجل أعمال", "رجال الأعمال", "مستثمر", "مستثمرين", "شركة", "شركات",
            "ملياردير", "ساويرس", "العربي", "طلعت مصطفى", "السويدي", "ابو هشيمة", "أبو هشيمة", "فوري", "اقتصاد"
        ]
        is_knowledge_query = any(k in t for k in knowledge_keywords)

        # --- Matching helpers -------------------------------------------------
        # Spoken digits (Arabic-Indic) -> normal digits, so "٧" and "7" behave the same
        t = t.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        tokens = re.findall(r'\w+', t)
        is_short = len(tokens) <= 3  # number shortcuts only count for very short utterances

        def has_word(*ws):   # whole-word match
            return any(w in tokens for w in ws)

        def has_any(*ws):    # substring match (safe for long, specific words)
            return any(w in t for w in ws)

        def num(*ws):        # "seven", "7"... only when the user said just that (e.g. "سبعة")
            return is_short and has_word(*ws)

        # Face memory intent: remember family or friend
        if has_any("احفظ ده", "احفظ الشخص", "احفظ الوجه", "سجل ده", "سجل الشخص", "احفظ صورتي", "احفظ صوره"):
            print("-> Intent Recognized: [Remember Face]")
            name_match = re.search(r'(?:باسم|اسمه|اسمها|اسم)\s+([^\s]+)', t)
            p_name = name_match.group(1) if name_match else "صديق"
            self.trigger_task("remember_face", frame, query_text=p_name)

        # Pharmacy and medication inspection
        elif num("سبعة", "سبعه", "7", "سابع", "السابع") or has_any(
                "دواء", "دوا", "علاج", "برشام", "شريط", "صلاحية", "تاريخ الصلاحية", "روشتة",
                "قطرة", "مرهم", "حقنة", "مسكن", "الصيدلية", "كبسول", "كبسولات"):
            print("-> Intent Recognized: [Medicine & Expiry Check]")
            self.trigger_task("medicine", frame)

        # Spatial search for lost items
        elif num("ثمانية", "تمانية", "8", "تامن", "التامن") or (
                (has_word("فين", "ضاعت", "ضيعت") or has_any("دور على", "دورلي على"))
                and not has_any("كرسي", "فلوس")):
            print("-> Intent Recognized: [Find Lost Item]")
            found_item = "الغرض المفقود"
            for item_candidate in ["المفاتيح", "مفاتيحي", "المفتاح", "الموبايل", "تليفوني", "التليفون", "المحفظة", "محفظتي", "القلم", "الكوباية", "الكوب", "الساعة", "ساعتي", "النظارة", "نظارتي", "الشاحن", "الريموت", "العكاز", "عكازي", "الشنطة", "شنطتي"]:
                if item_candidate in t:
                    found_item = item_candidate
                    break
            self.trigger_task("find", frame, query_text=found_item)

        # Transit and public street signage
        elif num("تسعة", "تسعه", "9", "تاسع", "التاسع") or has_any(
                "أتوبيس", "اتوبيس", "ميكروباص", "مواصلات", "محطة", "مترو", "يافطة", "لافتة", "شارع"):
            print("-> Intent Recognized: [Transit & Signs]")
            self.trigger_task("transit", frame)

        # Egyptian currency counting & balance calculation
        elif (num("ستة", "سته", "6", "سادس", "السادس")
                or has_any("فلوس", "عدلي", "معايا كام", "كام جنيه", "كم جنيه", "جنيه", "جنيهات",
                           "نقود", "فكة", "فكه", "كام دول", "كام دي", "دي كام")
                or has_word("نقد")
                or (has_word("عد", "احسب") and has_any("فلوس", "جنيه", "معايا"))) and not is_knowledge_query:
            print("-> Intent Recognized: [Currency Counting]")
            self.trigger_task("money", frame)

        # Document & lecture reading
        elif (num("واحد", "1", "اول", "الأول")
                or (has_any("اقرأ", "اقري")
                    and (has_any("ورقة", "ورقه", "صفحة", "مكتوب", "شاشة", "كتاب", "المحاضرة", "محاضرة")
                         or has_word("نص")))) and not is_knowledge_query:
            print("-> Intent Recognized: [Document Reading]")
            self.trigger_task("read", frame)

        # Scene and color description
        elif (num("اثنين", "اتنين", "2", "تاني", "الثاني") or has_any("المكان", "حوالي", "حواليا")) and not is_knowledge_query:
            print("-> Intent Recognized: [Scene & Colors Description]")
            self.trigger_task("describe", frame)

        # Safety hazard detection
        elif (num("ثلاثة", "تلاتة", "3", "تالت", "الثالث")
                or has_any("خطر", "سكين", "سلاح", "أمان", "امان", "حادة")) and not is_knowledge_query:
            print("-> Intent Recognized: [Safety Check]")
            self.trigger_task("safety", frame)

        # Find empty chair
        elif (num("أربعة", "اربعة", "4", "رابع", "الرابع")
                or has_any("كرسي", "اقعد", "أقعد", "مقعد")) and not is_knowledge_query:
            print("-> Intent Recognized: [Find Empty Chair]")
            self.trigger_task("chair", frame)

        # Lecture explanation & translation
        elif (num("خمسة", "5", "خامس", "الخامس")
                or has_any("ترجم", "ترجملي", "ترجمة")
                or (has_any("اشرح", "شرح", "فهمني")
                    and has_any("محاضرة", "المحاضرة", "ورقة", "الورقة", "درس", "الدرس", "مسألة"))) and not is_knowledge_query:
            print("-> Intent Recognized: [Lecture Explanation]")
            self.trigger_task("explain", frame)

        # General encyclopedic knowledge & visual Q&A
        else:
            print("-> Intent Recognized: [Encyclopedic & Visual Q&A]")
            self.trigger_task("custom", frame, query_text=voice_text)

    def run(self):
        if not self.cap.isOpened():
            print("[Error]: Cannot open camera device. Please verify connection and permissions.")
            return

        # Play local welcome greeting on camera ready
        play_welcome_sound()

        while True:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                break

            display = frame.copy()
            h, w = display.shape[:2]

            # Bottom HUD Control Bar
            cv2.rectangle(display, (0, h - 65), (w, h), (25, 25, 25), -1)
            cv2.putText(display, f"Status: {self.status_text}", (15, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(display, "[Space] Speak | [1] Read [2] Describe [3] Safety [4] Chair [5] Explain [6] Money [7] Med [8] Find [9] Bus [Q] Exit",
                        (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)

            cv2.imshow("Smart Glasses AI - Voice & Vision System", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                self.is_running = False
                self.audio.speak("تم إيقاف تشغيل النظارة. مع السلامة!")
                time.sleep(1.5)
                break

            if not self.is_busy:
                # Direct voice question via Space bar or Enter
                if key == 32 or key == 13:
                    spoken = self.record_and_listen()
                    if spoken:
                        self.process_spoken_command(spoken, frame.copy())

                # Quick keyboard shortcuts
                elif key == ord('1') or key == ord('r'):
                    self.trigger_task("read", frame.copy())
                elif key == ord('2') or key == ord('d'):
                    self.trigger_task("describe", frame.copy())
                elif key == ord('3') or key == ord('s'):
                    self.trigger_task("safety", frame.copy())
                elif key == ord('4') or key == ord('c'):
                    self.trigger_task("chair", frame.copy())
                elif key == ord('5') or key == ord('e') or key == ord('t'):
                    self.trigger_task("explain", frame.copy())
                elif key == ord('6') or key == ord('m'):
                    self.trigger_task("money", frame.copy())
                elif key == ord('7') or key == ord('p'):
                    self.trigger_task("medicine", frame.copy())
                elif key == ord('8') or key == ord('f'):
                    self.trigger_task("find", frame.copy(), query_text="المفاتيح")
                elif key == ord('9') or key == ord('b'):
                    self.trigger_task("transit", frame.copy())

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = SmartGlassesApp()
    app.run()
