# # OfflineAI - Intelligent Desktop Assistant



OfflineAI is a locally running AI assistant built using Python, Streamlit, Ollama and ChromaDB.



## Features



\- Local AI chat using Ollama.

\- RAG-based document indexing and semantic search.

\- PDF, DOCX, TXT, CSV and Excel document support.

\- CSV and Excel data analysis.

\- Read-only folder scanning.

\- AI task planning.

\- Professional report generation.



## Technology Stack



\- Python

\- Streamlit

\- Ollama

\- Llama 3.2 3B

\- Nomic Embed Text

\- ChromaDB

\- Pandas

\- Matplotlib



## Prerequisites



\- Windows 10 or later

\- Python

\- Git

\- Ollama



## Install Ollama Models



```bash

ollama pull llama3.2:3b

ollama pull nomic-embed-text

```



## Installation



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd OfflineAI

```



Create a virtual environment:



```bash

python -m venv .venv

.venv\\Scripts\\activate

```



Install dependencies:



```bash

python -m pip install -r requirements.txt

```



## Run OfflineAI



```bash

python -m streamlit run app.py

```



Open http://localhost:8501 in your browser.



## Privacy



AI inference and embeddings are processed through the local Ollama service. Local documents, databases and reports are excluded from Git tracking.



## Project Status



Working prototype. Features and compatibility are still being tested.



## License



To be decided.


