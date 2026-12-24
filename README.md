# Multimodal AI Doubt Assistant

A multimodal LangGraph assistant with local Ollama routing, vision inspection, file Q&A, and an interactive Streamlit interface. Designed for local experimentation with text, image, and document queries through a single workflow graph.

> **Demo / Data Notice:** This repository uses synthetic/demo inputs and local environment configuration only. No real user data or credentials are included.

## Tech Stack
- **Orchestration:** LangGraph
- **LLM / Vision Runtime:** Local Ollama
- **UI:** Streamlit
- **Language:** Python

## Project Structure
```text
multimodal-ai-doubt-assistant/
├── .env.example
├── .gitignore
├── agent_graph.py
├── app.py
└── requirements.txt
```

## Quick Start
```bash
git clone https://github.com/dwivediishan457/multimodal-ai-doubt-assistant.git
cd multimodal-ai-doubt-assistant
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Status
Local portfolio prototype intended to run on a developer workstation with Ollama.
