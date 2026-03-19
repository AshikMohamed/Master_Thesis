from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from transformers import pipeline
import uvicorn
import random
import time
import sqlite3
import os
from collections import Counter
import tempfile
import subprocess 

app = FastAPI(
    title="Emotion Chatbot (Text + Audio + Late Fusion + SQLite Memory)",
    description="Multimodal emotion detection with DistilBERT (text) + HuBERT (audio) + late fusion + per-session memory stored in SQLite",
    version="6.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading DistilBERT emotion model (text)...")
text_classifier = pipeline(
    "text-classification",
    model="bhadresh-savani/distilbert-base-uncased-emotion",
    return_all_scores=True,
)
print("Text model loaded.")

print("Loading HuBERT emotion model (audio)...")
audio_classifier = pipeline(
    "audio-classification",
    model="superb/hubert-base-superb-er",
    return_all_scores=True,
)
print("Audio model loaded.")

# ---------- DB SETUP (SQLite) ----------

DB_PATH = os.path.join(os.path.dirname(__file__), "chat_memory.db")


def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    # NEW schema with text_emotion, audio_emotion, fused_emotion
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            timestamp       REAL NOT NULL,
            user_text       TEXT NOT NULL,
            text_emotion    TEXT NOT NULL,
            audio_emotion   TEXT,
            fused_emotion   TEXT NOT NULL,
            reply           TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def add_message_to_db(
    session_id: str,
    user_text: str,
    text_emotion: str,
    fused_emotion: str,
    reply: str,
    audio_emotion: Optional[str] = None,
):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO messages (session_id, timestamp, user_text, text_emotion, audio_emotion, fused_emotion, reply)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (session_id, time.time(), user_text, text_emotion, audio_emotion, fused_emotion, reply),
    )
    conn.commit()
    conn.close()


def get_history_from_db(session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Return last N messages for this session (oldest to newest).
    """
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT timestamp, user_text, text_emotion, audio_emotion, fused_emotion, reply
        FROM messages
        WHERE session_id = ?
        ORDER BY timestamp ASC
        LIMIT ?
        """,
        (session_id, limit),
    )
    rows = cur.fetchall()
    conn.close()

    history: List[Dict[str, Any]] = []
    for r in rows:
        history.append(
            {
                "timestamp": r["timestamp"],
                "user_text": r["user_text"],
                "text_emotion": r["text_emotion"],
                "audio_emotion": r["audio_emotion"],
                "fused_emotion": r["fused_emotion"],
                "reply": r["reply"],
            }
        )
    return history


def count_messages_for_session(session_id: str) -> int:
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) AS c FROM messages WHERE session_id = ?",
        (session_id,),
    )
    row = cur.fetchone()
    conn.close()
    return int(row["c"] if row else 0)


# initialize DB on startup
init_db()

# ---------- Pydantic models ----------


class TextRequest(BaseModel):
    text: str
    session_id: Optional[str] = None  # identify conversation


@app.get("/health")
def health():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS c FROM messages")
    total = cur.fetchone()["c"]
    conn.close()
    return {"status": "ok", "total_messages": total}


# ---------- Emotion helper functions ----------

def classify_text_emotion(text: str):
    raw = text_classifier(text)[0]  # list[dict]
    sorted_scores = sorted(raw, key=lambda x: x["score"], reverse=True)
    top = sorted_scores[0]
    return top["label"], sorted_scores


def classify_audio_emotion(filepath: str):
    """
    Run HuBERT audio emotion model on a file path.
    Returns (top_label, scores_list) where scores_list is a list of dicts
    like [{"label": "...", "score": 0.123}, ...]
    """
    # Ask the pipeline to return all scores explicitly
    result = audio_classifier(filepath, top_k=None)[0]

    # result can be either:
    # - a list[dict]  -> normal multi-class scores
    # - a single dict -> one top prediction
    if isinstance(result, dict):
        scores = [result]
    else:
        scores = list(result)

    sorted_scores = sorted(scores, key=lambda d: d["score"], reverse=True)
    top = sorted_scores[0]
    return top["label"], sorted_scores


def fuse_emotions(
    text_label: str,
    text_scores: List[Dict[str, Any]],
    audio_label: Optional[str],
    audio_scores: Optional[List[Dict[str, Any]]],
) -> str:
    """
    Simple late fusion:
    - If no audio: fused = text_label
    - If both exist and agree: fused = that label
    - If disagree: pick the one with higher top score
    """
    if audio_label is None or audio_scores is None:
        return text_label

    t_top = text_scores[0]
    a_top = audio_scores[0]

    if t_top["label"] == a_top["label"]:
        return t_top["label"]

    # Different labels -> choose higher confidence
    return t_top["label"] if t_top["score"] >= a_top["score"] else a_top["label"]


# ---------- Memory-aware reply helpers (use fused_emotion) ----------

def detect_topic(text_lower: str) -> str:
    if any(
        w in text_lower
        for w in ["exam", "test", "school", "university", "college", "marks", "grades"]
    ):
        return "school"
    if any(
        w in text_lower
        for w in ["job", "work", "office", "boss", "colleague", "salary"]
    ):
        return "work"
    if any(
        w in text_lower
        for w in [
            "friend",
            "friends",
            "boyfriend",
            "girlfriend",
            "relationship",
            "bf",
            "gf",
            "family",
            "parents",
            "mom",
            "dad",
            "brother",
            "sister",
        ]
    ):
        return "relationships"
    if any(
        w in text_lower
        for w in ["health", "sick", "ill", "doctor", "hospital", "pain"]
    ):
        return "health"
    return "general"


def compute_emotion_summary(history: List[Dict[str, Any]], last_n: int = 20):
    """
    Build a small emotional summary over the last N turns using fused_emotion.
    Returns (dist, dominant_emotion)
    """
    if not history:
        return {}, None

    subset = history[-last_n:]
    counts = Counter(h["fused_emotion"] for h in subset)
    total = sum(counts.values()) or 1
    dist = {emo: c / total for emo, c in counts.items()}
    dominant = max(dist, key=dist.get) if dist else None
    return dist, dominant


def build_reply_with_memory(
    fused_emotion_label: str,
    user_text: str,
    history: List[Dict[str, Any]],
) -> str:
    label = fused_emotion_label.lower()
    text_lower = user_text.lower()
    topic = detect_topic(text_lower)

    prev_item = history[-1] if history else None
    prev_emotion = prev_item["fused_emotion"] if prev_item else None
    prev_topic = detect_topic(prev_item["user_text"].lower()) if prev_item else None

    recent_emotions = [h["fused_emotion"] for h in history[-3:]] if history else []
    same_emotion_streak = (
        len(recent_emotions) >= 2
        and all(e == recent_emotions[0] for e in recent_emotions)
        and recent_emotions[0] == fused_emotion_label
    )

    emotion_dist, dominant_past_emotion = compute_emotion_summary(history, last_n=20)

    replies: List[str] = []

    # ---- Cross-emotion memory comments ----
    if dominant_past_emotion and dominant_past_emotion != fused_emotion_label:
        if "joy" in label and "sad" in dominant_past_emotion.lower():
            replies.append(
                "It’s nice to see a more positive moment after so much sadness we talked about before 💙 What helped you feel a bit better?"
            )
        elif "sad" in label and "joy" in dominant_past_emotion.lower():
            replies.append(
                "Earlier you sounded happier, and now there’s more sadness 😔 Do you know what changed for you?"
            )
        elif "fear" in label and "anger" in dominant_past_emotion.lower():
            replies.append(
                "Before there was a lot of anger, and now I hear more fear or worry. That kind of shift can feel confusing. What’s on your mind?"
            )

    # ---- Topic continuity comment ----
    if prev_item and prev_topic == topic and topic != "general":
        topic_phrase = {
            "school": "your studies and exams",
            "work": "your work situation",
            "relationships": "your relationships",
            "health": "your health",
        }.get(topic, "this situation")
        replies.append(
            f"We’ve been talking about {topic_phrase} for a bit now. How do you feel about it compared to when you first mentioned it?"
        )

    # ---- Joy / happiness ----
    if "joy" in label or "happy" in label:
        if prev_emotion and prev_emotion != fused_emotion_label:
            replies.append(
                f"I'm glad to see your mood shifted from {prev_emotion.lower()} to something more positive 😊 What changed for you?"
            )

        if topic == "school":
            replies += [
                "Nice, sounds like something went well at school 🎓 What exactly happened?",
                "That’s awesome about your studies! 😊 What are you most proud of?",
                "Love hearing good news about school. Anything you want to celebrate specifically?",
            ]
        elif topic == "work":
            replies += [
                "Sounds like work went well today 💼 What made your day better?",
                "Great to hear good work vibes! 😄 Did something special happen at your job?",
                "Nice! Work wins feel so good. What was the highlight?",
            ]
        elif topic == "relationships":
            replies += [
                "Happy feelings about people in your life are the best 💕 What happened?",
                "That sounds lovely 🥰 Who or what are you feeling this happiness about?",
                "I’m glad things are going well with people around you. Want to tell me more?",
            ]
        elif topic == "health":
            replies += [
                "I’m glad you’re feeling good physically 🩺 Has your health been better recently?",
                "That’s great about your health 😊 Anything change in your routine?",
                "Nice! Feeling good in your body makes such a difference.",
            ]
        else:
            replies += [
                "That sounds great! 😊 What made you feel this way?",
                "I’m really glad you’re feeling good 😄 Want to share what happened?",
                "Love that energy ✨ Tell me a bit more about what’s going on.",
            ]

    # ---- Sadness ----
    elif "sad" in label:
        if same_emotion_streak:
            replies += [
                "You’ve been feeling sad for a few messages now 💙 It sounds really heavy. Has anything changed since you first mentioned it?",
                "I notice this sadness has been with you for a while 😔 What do you wish could be different right now?",
            ]
        else:
            replies += [
                "I’m sorry you’re feeling this way 💙 Do you want to tell me more about what happened?",
                "That sounds really heavy… 😔 What part of it hurts the most right now?",
                "It’s okay to feel sad. If you’d like, you can tell me what’s going on.",
            ]

    # ---- Anger ----
    elif "anger" in label or "angry" in label:
        if topic == "relationships":
            replies += [
                "Conflicts with people close to us can really sting 😠 What did they do that upset you the most?",
                "It sounds like you’re really upset with someone important to you. Do you want to talk about what happened?",
            ]
        else:
            replies += [
                "It sounds like you’re really upset 😠 What triggered this feeling?",
                "That frustration sounds strong. Want to talk about what happened?",
                "Being angry can be exhausting. What’s the main thing on your mind right now?",
            ]

    # ---- Fear / anxiety ----
    elif "fear" in label or "anxiety" in label:
        if topic == "school":
            replies += [
                "Exams can be really stressful 😟 What about this exam worries you the most?",
                "It makes sense to be nervous about exams. Are you more worried about the result or the exam itself?",
            ]
        else:
            replies += [
                "That does sound worrying 😟 What are you most afraid might happen?",
                "Anxiety can feel overwhelming. What’s the thought that keeps coming back?",
                "I hear your fear. Do you want to break it down together a bit?",
            ]

    # ---- Love ----
    elif "love" in label:
        replies += [
            "That sounds really warm and caring 💕 Who or what are you feeling this about?",
            "Love is a powerful feeling. Want to tell me more about them?",
            "That’s sweet 🥰 What makes this person/thing so special to you?",
        ]

    # ---- Surprise ----
    elif "surprise" in label:
        replies += [
            "Wow, that sounds surprising 😮 Was it a good surprise or a bad one?",
            "I wasn’t expecting that either! How did you react when it happened?",
            "Sounds like it really caught you off guard. What went through your mind first?",
        ]

    # ---- Neutral ----
    elif "neutral" in label:
        replies += [
            "Got it. Is there anything in particular on your mind right now?",
            "Okay, thanks for sharing. What would you like to talk about more?",
            "I hear you. Do you want to dive deeper into anything specific?",
        ]

    # Intro if this is the first message in session
    if not history:
        replies.insert(
            0,
            "Thanks for sharing that with me. 🌱 I’m here to listen, so feel free to say whatever is on your mind.",
        )

    if not replies:
        return f"I sense some {fused_emotion_label} in what you said. Tell me more about it."

    return random.choice(replies)


# ---------- Endpoints ----------

@app.post("/api/emotion")
def text_only_emotion(payload: TextRequest) -> Dict[str, Any]:
    """
    Text-only endpoint (no audio). Uses text emotion as fused emotion.
    Useful for debugging from /docs.
    """
    session_id = payload.session_id or "default_session"
    history = get_history_from_db(session_id, limit=20)

    text_label, text_scores = classify_text_emotion(payload.text)
    fused_label = text_label   # no audio

    reply = build_reply_with_memory(fused_label, payload.text, history)

    add_message_to_db(
        session_id=session_id,
        user_text=payload.text,
        text_emotion=text_label,
        fused_emotion=fused_label,
        reply=reply,
        audio_emotion=None,
    )
    turns_in_session = count_messages_for_session(session_id)

    return {
        "text": payload.text,
        "text_emotion": text_label,
        "audio_emotion": None,
        "fused_emotion": fused_label,
        "reply": reply,
        "turns_in_session": turns_in_session,
    }

@app.post("/api/multimodal")
async def multimodal_emotion(
    text: str = Form(...),
    session_id: Optional[str] = Form(None),
    file: UploadFile = File(None),
) -> Dict[str, Any]:
    """
    Multimodal endpoint: text + optional audio (webm/ogg/wav).
    We:
      - classify text emotion
      - if audio is present, convert WebM -> WAV with ffmpeg
      - classify audio emotion on WAV
      - fuse text+audio
      - reply using fused emotion + memory
      - store in SQLite
    """
    session_id = session_id or "default_session"
    history = get_history_from_db(session_id, limit=20)

    # 1) Text emotion (always)
    text_label, text_scores = classify_text_emotion(text)

    audio_label = None
    audio_scores = None

    # 2) Optional audio emotion
    if file is not None:
        try:
            # Save uploaded file (likely WebM) to temp
            with tempfile.NamedTemporaryFile(suffix=file.filename, delete=False) as tmp:
                content = await file.read()
                tmp.write(content)
                tmp_path = tmp.name  # e.g. ...\tmpabcd.webm

            # Convert to WAV (16kHz mono) using ffmpeg HuBERT model does NOT understand WebM, so must convert WebM → WAV
            wav_path = tmp_path + ".wav"
            cmd = [
                "ffmpeg",
                "-y",          # overwrite if exists writen yes
                "-i", tmp_path,
                "-ar", "16000",
                "-ac", "1",   #single or mono channel
                wav_path,
            ]
            # Suppress ffmpeg console spam
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,  #standard output. DEVNULL means Throw this output in the trash
                stderr=subprocess.DEVNULL,  #standard error. DEVNULL means Throw this output in the trash
                check=True,
            )

            # Classify on WAV
            audio_label, audio_scores = classify_audio_emotion(wav_path)

        except Exception as e:
            # Do not crash – just log and continue with text-only
            print("Audio emotion error:", e)
            audio_label = None
            audio_scores = None

    # 3) Late fusion
    fused_label = fuse_emotions(text_label, text_scores, audio_label, audio_scores)

    # 4) Memory-aware reply
    reply = build_reply_with_memory(fused_label, text, history)

    # 5) Store in DB
    add_message_to_db(
        session_id=session_id,
        user_text=text,
        text_emotion=text_label,
        fused_emotion=fused_label,
        reply=reply,
        audio_emotion=audio_label,
    )
    turns_in_session = count_messages_for_session(session_id)

    return {
        "text": text,
        "text_emotion": text_label,
        "audio_emotion": audio_label,
        "fused_emotion": fused_label,
        "reply": reply,
        "turns_in_session": turns_in_session,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
