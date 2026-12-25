"""The microphone widget must render without errors when a speech service is available."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeSTT:
    def transcribe(self, data, language="auto"):
        return "How many days of sick leave do employees get?"


def test_app_renders_with_voice_enabled():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.session_state["speech"] = FakeSTT()
    at.run()
    assert not at.exception
