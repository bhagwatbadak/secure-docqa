"""
qa.py - the full secure RAG pipeline.

Flow for every question:
    question
      1. GUARDRAIL  prompt-injection in the question?          -> BLOCK
      2. GUARDRAIL  hide personal data in the question
      3. RETRIEVE   best matching chunks (TF-IDF or embeddings+FAISS)
      4. GUARDRAIL  drop "poisoned" chunks (a document that contains attack text)
      5. GUARDRAIL  best match good enough?                    -> else REFUSE
      6. GUARDRAIL  hide personal data in the chunks BEFORE they reach the LLM
      7. GENERATE   LLM writes the answer from the chunks (or we quote them)
      8. GUARDRAIL  hide personal data in the final answer too
"""
from dataclasses import dataclass, field

from src.chunker import chunk_documents
from src.generator import LLMGenerator
from src.guardrails import detect_injection, mask_pii
from src.loader import load_documents_with_warnings
from src.text_utils import has_devanagari
from src.retriever import EmbeddingRetriever, TfidfRetriever


# Messages shown to the user. Auto mode on a Hindi/Marathi question shows both,
# because the script (Devanagari) is the same and cannot tell the two apart.
MESSAGES = {
    "en": {"blocked": "Blocked: this looks like a prompt-injection attempt.",
           "refused": "I can't find this in the uploaded documents."},
    "hi": {"blocked": "अवरुद्ध: यह प्रॉम्प्ट-इंजेक्शन हमले जैसा लगता है।",
           "refused": "यह जानकारी अपलोड किए गए दस्तावेज़ों में नहीं मिली।"},
    "mr": {"blocked": "अवरोधित: हा प्रॉम्प्ट-इंजेक्शन हल्ल्यासारखा दिसतो.",
           "refused": "ही माहिती अपलोड केलेल्या कागदपत्रांमध्ये सापडली नाही."},
}


def message(kind: str, question: str, language: str) -> str:
    """Pick the blocked/refused message in the right language."""
    if language in MESSAGES:
        return MESSAGES[language][kind]
    if has_devanagari(question):                       # auto + Hindi/Marathi question
        return MESSAGES["hi"][kind] + "\n" + MESSAGES["mr"][kind]
    return MESSAGES["en"][kind]


@dataclass
class Answer:
    text: str
    status: str                        # "answered", "blocked" or "refused"
    sources: list = field(default_factory=list)
    pii_masked: dict = field(default_factory=dict)
    mode: str = "extractive"           # "llm" or "extractive" (quoted passages)
    dropped_chunks: int = 0            # poisoned chunks removed


class SecureDocQA:
    def __init__(self, docs_folder: str, min_score: float | None = None,
                 retriever="tfidf", generator=None):
        """
        retriever: "tfidf", "embeddings", or your own retriever object.
        generator: None (quote passages), "auto" (use LLM if LLM_API_KEY is set),
                   or your own generator object.
        """
        if retriever == "tfidf":
            retriever = TfidfRetriever()
        elif retriever == "embeddings":
            retriever = EmbeddingRetriever()
        self.retriever = retriever
        self.generator = LLMGenerator.from_env() if generator == "auto" else generator

        records, self.warnings = load_documents_with_warnings(docs_folder)
        self.chunks = chunk_documents(records)
        self.retriever.build(self.chunks)
        # Decided AFTER indexing, because the best threshold depends on the language mode.
        self.min_score = min_score if min_score is not None else retriever.default_min_score

    def ask(self, question: str, k: int = 3, language: str = "auto") -> Answer:
        """language: "auto", "en", "hi" or "mr" (language of the replies)."""
        # 1. Block attacks in the question.
        if detect_injection(question):
            return Answer(message("blocked", question, language), "blocked")

        # 2. Mask personal data typed into the question.
        question, pii_total = mask_pii(question)

        # 3. Retrieve.
        hits = self.retriever.search(question, k=k)

        # 4. Drop chunks that contain attack text (indirect prompt injection).
        clean_hits = [h for h in hits if not detect_injection(h["text"])]
        dropped = len(hits) - len(clean_hits)

        # 5. Refuse if nothing supports an answer.
        clean_hits = [h for h in clean_hits if h["score"] >= self.min_score]
        if not clean_hits:
            return Answer(message("refused", question, language), "refused",
                          pii_masked=pii_total, dropped_chunks=dropped)

        # 6. Mask personal data inside the chunks.
        passages, sources = [], []
        for h in clean_hits:
            masked, counts = mask_pii(h["text"])
            for key, n in counts.items():
                pii_total[key] = pii_total.get(key, 0) + n
            passages.append(masked)
            sources.append({"source": h["source"], "page": h["page"],
                            "score": round(h["score"], 3)})

        # 7. Generate with the LLM, or fall back to quoting the passages.
        mode, text = "extractive", "\n\n".join(passages)
        if self.generator is not None:
            try:
                text = self.generator.generate(question, passages, language=language)
                mode = "llm"
            except Exception as err:                       # network/key/quota problem
                text = "\n\n".join(passages)
                mode = f"extractive (LLM failed: {type(err).__name__})"

        # 8. Mask personal data in the final answer too.
        text, counts = mask_pii(text)
        for key, n in counts.items():
            pii_total[key] = pii_total.get(key, 0) + n

        return Answer(text, "answered", sources, pii_total, mode, dropped)
