# Local Llama 3 RAG for VS Code

This starter project runs locally with:

- **LLM:** Meta Llama 3.2 3B through Ollama
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector database:** ChromaDB persistent local storage
- **Supported documents:** PDF, TXT, Markdown, DOCX
- **User interface:** Streamlit

## 1. Install prerequisites

Install:

1. Python 3.11
2. Visual Studio Code
3. VS Code Python extension
4. Ollama for Windows, macOS, or Linux

## 2. Download Llama

Open PowerShell or the VS Code terminal:

```powershell
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

Enter a test question. Type `/bye` to exit.

For a low-memory computer, change the project setting to `llama3.2:1b` and run:

```powershell
ollama pull llama3.2:1b
```

## 3. Open the project in VS Code

Extract this project, then use **File > Open Folder**.

Open the integrated terminal with **Terminal > New Terminal**.

## 4. Create a virtual environment

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, press `Ctrl+Shift+P`, select **Python: Select Interpreter**, and
choose the interpreter inside `.venv`.

## 5. Add documents

Copy PDF, TXT, MD, or DOCX files into:

```text
data/
```

Scanned PDFs containing only images need OCR before this starter can extract
their text.

## 6. Build the vector database

```powershell
python ingest.py
```

The first run downloads the embedding model. Chroma stores the vectors under
`chroma_db/`.

Run `python ingest.py` again whenever files change. The starter resets and
rebuilds the collection to avoid stale chunks.

## 7. Test in the terminal

```powershell
python rag.py
```

Ask a question and type `exit` when finished.

## 8. Start the web application

```powershell
streamlit run app.py
```

Open the local address printed in the terminal, normally:

```text
http://localhost:8501
```

## Project flow

```text
Documents
  -> extract text
  -> split into overlapping chunks
  -> create local embeddings
  -> store in ChromaDB
  -> embed user question
  -> retrieve nearest chunks
  -> send context + question to Llama through Ollama
  -> answer with source references
```

## Configuration

Edit `config.py`:

```python
OLLAMA_MODEL = "llama3.2:3b"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 4
```

## Common errors

### `ollama` is not recognized

Restart VS Code after installing Ollama. Confirm the Ollama application is
running.

### Could not contact Ollama

Start Ollama and verify:

```powershell
ollama list
ollama run llama3.2:3b
```

### Model not found

```powershell
ollama pull llama3.2:3b
```

### Chroma or dependency conflict

Use Python 3.11 in a fresh virtual environment, then reinstall:

```powershell
deactivate
Remove-Item -Recurse -Force .venv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Slow answers

Use the 1B model:

```powershell
ollama pull llama3.2:1b
```

Then change `OLLAMA_MODEL` in `config.py` to `llama3.2:1b`.
