# ♟️ Chess AI Chatbot

Un chatbot d'échecs interactif développé avec **Streamlit**, **LangGraph**, **Ollama** et **MCP**. Il permet de discuter avec une IA et de jouer contre **Stockfish** depuis une interface web.

## Fonctionnalités

- 💬 Chat avec un modèle local **Llama 3.2** via Ollama.
- ♟️ Échiquier mis à jour après chaque coup.
- 🧠 Agent LangGraph qui détermine si un outil MCP est nécessaire.
- 🔧 Calcul des coups de l'IA avec **Stockfish** via un serveur MCP.
- ✅ Validation des coups au format UCI (`e2e4`, `g1f3`), y compris dans une phrase comme « Je joue e2e4 ».
- ⏳ Indicateur de chargement pendant le calcul de Stockfish.
- 🔄 Réinitialisation de la partie et conservation de la conversation pendant la session.

## Installation

**Prérequis :** Python, Ollama et un serveur MCP exposant l'outil `get_best_move`.

```bash
pip install -r requirements.txt
ollama pull llama3.2:latest
```

Démarrer **Ollama** et le **serveur MCP** à l'adresse `http://localhost:8000/mcp`, puis lancer l'application :

```bash
streamlit run chess_streamlit.py
```

## Utilisation

Saisir un coup au format **UCI**, par exemple `e2e4` ou `Je joue e2e4`. L'agent met à jour la position, interroge Stockfish pour répondre avec les Noirs, puis explique son coup.

Vous pouvez aussi poser des questions générales sur les échecs sans déclencher Stockfish.

## Technologies

**Python · Streamlit · LangGraph · LangChain · Ollama · MCP · Stockfish · python-chess**
