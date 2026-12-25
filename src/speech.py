"""
speech.py - turn a voice recording into text (the microphone option).

Uses a Whisper speech-to-text model through the same OpenAI-compatible provider
and key as the LLM (LLM_API_KEY / LLM_BASE_URL). Whisper understands English,
Hindi and Marathi. Set LLM_STT_MODEL to change the model.

Flow:  microphone -> WAV audio bytes -> Whisper -> text -> the normal secure pipeline
So a spoken question goes through exactly the same guardrails as a typed one.
"""
import os

# Codes Whisper understands. "auto" lets the model detect the language itself.
LANGUAGE_CODES = {"auto": None, "en": "en", "hi": "hi", "mr": "mr"}


class SpeechToText:
    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    @classmethod
    def from_env(cls):
        """Return a transcriber if LLM_API_KEY is set, otherwise None."""
        key = os.getenv("LLM_API_KEY")
        if not key:
            return None
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)
        return cls(client, os.getenv("LLM_STT_MODEL", "whisper-large-v3"))

    def transcribe(self, audio_bytes: bytes, language: str = "auto") -> str:
        options = {}
        code = LANGUAGE_CODES.get(language)
        if code:
            options["language"] = code
        result = self.client.audio.transcriptions.create(
            model=self.model, file=("voice.wav", audio_bytes), **options)
        text = (getattr(result, "text", result) or "").strip()
        if not text:
            raise RuntimeError("no speech was detected")
        return text
