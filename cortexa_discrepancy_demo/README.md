# Cortexa Chunk Intelligence Demo

This Streamlit demo tests whether retrieved chunks are sufficient to surface:

1. Gaps / inconsistencies / discrepancies
2. Novel insights

The app follows a RAG-style flow:

1. User uploads one or more documents.
2. Documents are parsed, chunked, and indexed.
3. User asks a query.
4. The app retrieves the top-k chunks.
5. The same retrieved chunks are sent to two reasoning modules in parallel-style flow:
   - Discrepancy detection
   - Novelty analysis
6. The UI shows two outputs in one window:
   - User prompt + nicely articulated discrepancy with evidence
   - User prompt + nicely articulated novel insight with evidence

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Quick UI test

```bash
export LLM_BACKEND=mock
streamlit run app.py
```

Windows PowerShell:

```powershell
$env:LLM_BACKEND="mock"
streamlit run app.py
```

## Local Qwen via Ollama

```bash
ollama pull qwen2.5:3b-instruct
export LLM_BACKEND=ollama
export OLLAMA_MODEL=qwen2.5:3b-instruct
streamlit run app.py
```

Windows PowerShell:

```powershell
$env:LLM_BACKEND="ollama"
$env:OLLAMA_MODEL="qwen2.5:3b-instruct"
streamlit run app.py
```

## Online deployment

For Streamlit Cloud, start with mock mode in Secrets:

```toml
LLM_BACKEND = "mock"
```

For real model output online, use API mode, for example OpenRouter:

```toml
LLM_BACKEND = "openrouter"
OPENROUTER_API_KEY = "your_key"
OPENROUTER_MODEL = "qwen/qwen-2.5-7b-instruct"
```

or Groq:

```toml
LLM_BACKEND = "groq"
GROQ_API_KEY = "your_key"
GROQ_MODEL = "llama-3.1-8b-instant"
```

## Testing chunk sufficiency

Use the sidebar to test different retrieval counts: 10, 20, 30, 40, 50, 60.

The goal is to determine whether top-10 chunks are enough or whether meaningful discrepancies and novel insights emerge only after retrieving a larger number of chunks.

## Suggested user queries

- Are there any inconsistencies or novel insights in revenue, EBITDA, PAT, or margin trends?
- Are there discrepancies or hidden insights in management guidance versus actual performance?
- Are there inconsistencies or novel insights around cash generation, debt, capex, or profitability?
- Are there any contradictions or under-discussed implications in the company’s risks and outlook?
