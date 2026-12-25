"""
text_utils.py - helpers for Hindi / Marathi (Devanagari script) text.

Why needed: Python's default word-splitting treats the small vowel signs
(matras) in Devanagari as non-letters and cuts words in half. We therefore
normalise text ourselves before searching.
"""
import re
import unicodedata

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")            # Devanagari digits -> 0-9
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)   # zero-width characters


def has_devanagari(text: str) -> bool:
    """True if the text contains any Hindi/Marathi (Devanagari) characters."""
    return bool(_DEVANAGARI.search(text))


def normalize_for_search(text: str) -> str:
    """Make equal-looking text compare as equal: same Unicode form, no invisible
    characters, ASCII digits, lower case. Used only for searching, never for display."""
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE).translate(_DIGITS)
    return text.lower()


# Very common words that carry no topic (English, Hindi, Marathi). Removing them
# stops "what is ..." / "क्या है" / "काय आहे" from matching everything.
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_HI_MR_STOP = set("""
है हैं था थी थे हो होता होती होते क्या कौन कब कहाँ कहां कैसे कितना कितने कितनी कितनों
का की के को से में पर और या एवं भी तो ही नहीं यह वह ये वे इस उस इन उन लिए साथ द्वारा
कर करें करना करता करती करते किया जाता जाती जाते सकता सकती सकते चाहिए होना
आहे आहेत होते होती होता नाही काय कोण कधी कुठे कसे कसा कशी किती चा ची चे च्या चा
ला ना ने नी नं मध्ये वर आणि किंवा सुद्धा पण हा ही हे तो ती ते या त्या हे
साठी सोबत द्वारे करा करावे करू शकतो शकते शकतात
""".split())
_STOP = _HI_MR_STOP | set(ENGLISH_STOP_WORDS)
_SPLIT = re.compile(r"[\s\.,;:!?()\[\]{}\"'\-\u2013\u2014/\\\u0964\u0965|]+")


def strip_stopwords(text: str) -> str:
    """Drop filler words so only topic words are compared."""
    return " ".join(w for w in _SPLIT.split(text) if w and w not in _STOP)


def prepare_for_char_search(text: str) -> str:
    return strip_stopwords(normalize_for_search(text))
