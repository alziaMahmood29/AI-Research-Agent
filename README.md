# AI Research Agent

An autonomous AI-powered research assistant built using **LangGraph, Ollama, and DuckDuckGo**.

The agent automatically plans research, searches the web, analyzes information, generates cited reports, and allows human feedback before finalizing the results.

## Features

- **Research Planning:** Generates relevant search queries using an LLM.
- **Web Search:** Retrieves information using DuckDuckGo.
- **Webpage Extraction:** Extracts webpage content using Trafilatura.
- **AI Analysis:** Analyzes collected research sources using Ollama.
- **Human-in-the-Loop:** Allows users to approve or edit research plans and revise reports.
- **Source Citations:** Generates numbered references in research reports.
- **Short-Term Memory:** Uses LangGraph MemorySaver.
- **Long-Term Memory:** Stores previous research summaries in JSON.
- **Report Generation:** Saves research reports in Markdown format.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangGraph | Agent workflow orchestration |
| Ollama | Local LLM |
| Llama 3.2 | Language model |
| DuckDuckGo | Web search |
| Trafilatura | Webpage content extraction |

## Project Structure

```text
AI-Research-Agent/
├── reports/
├── research_agent.py
├── requirements.txt
├── memory.json
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Research-Agent.git
cd AI-Research-Agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download Ollama from https://ollama.com/

Pull the model:

```bash
ollama pull llama3.2:3b
```

### 6. Run the application

```bash
python research_agent.py
```

## Workflow

1. Enter a research topic.
2. AI generates research queries.
3. Review and approve the research plan.
4. Agent searches the web.
5. AI analyzes collected sources.
6. Review or request report revisions.
7. Save the final Markdown report.

## Future Improvements

- Source credibility scoring.
- Claim-level fact verification.
- Parallel web searching.
- Persistent SQLite memory.
- Advanced research planning.
- Improved citation validation.

## Note

This project uses a locally hosted Ollama model and does not require a paid LLM API key. Web search requires an internet connection.

Research citations should be independently verified before relying on generated reports.