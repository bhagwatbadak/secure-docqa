# SecureDocQA - Secure RAG Assistant with Guardrails

Ask questions about your documents. The assistant answers only from the documents,
blocks prompt-injection attacks and hides personal data (email, phone, Aadhaar, PAN, card).

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate           # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.cli --docs docs --ask "How many sick leave days do I get?"
python -m src.cli --docs docs          # interactive mode
pytest                                 # tests
python -m src.evaluate                 # attack block rate and retrieval hit rate
```
Put your own PDF/TXT files in `docs/`.

## Web interface
```bash
streamlit run app.py        # opens http://localhost:8501
```
Upload PDFs in the sidebar, chat in the Chat tab, watch blocked attacks and hidden personal data in the Security log tab.

## Roadmap
- [x] Week 1: loader, chunking, TF-IDF retrieval, guardrails (injection + PII), refusal, tests, evaluation
- [x] Week 2: embeddings + FAISS vector store, LLM answer generation with citations, poisoned-document guard
- [ ] Week 3: FastAPI backend, JWT login with roles, Streamlit UI, LangGraph agent
- [ ] Week 4: Docker, GitHub Actions CI, deployment, query/attack logging dashboard

## Using real RAG (Week 2)
```bash
pip install -r requirements-rag.txt
python -m src.cli --docs docs --retriever embeddings --ask "How much holiday time do I get?"
```
To let an LLM write the answers, set these before running (PowerShell):
```powershell
$env:LLM_API_KEY="your-key"
$env:LLM_BASE_URL="https://api.groq.com/openai/v1"   # any OpenAI-compatible endpoint
$env:LLM_MODEL="model-name-from-your-provider"
python -m src.cli --docs docs --retriever embeddings --llm --ask "How much holiday time do I get?"
```
