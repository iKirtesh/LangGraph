# 🦜🔗 LangGraph Stateful ReAct Agent

Welcome to this premium, production-grade **LangGraph Agent Template**! This project provides a robust foundation for building complex, stateful, multi-actor LLM applications with circular workflows, loops, tools, and conversation memory.

---

## 🏗️ Architecture

The agent is modeled as a cyclic state graph (`StateGraph`) that flows between natural language reasoning, structured tool invocation, and automatic state evaluation:

```mermaid
graph TD
  START[START] --> call_model[call_model Node\n- Runs LLM\n- Custom Mock Fallback]
  call_model --> should_continue{should_continue Edge\n- Check remaining steps\n- Check if tool called}
  should_continue -->|Has Tool Calls| execute_tools[execute_tools Node\n- Executes calculations\n- Queries knowledge database]
  should_continue -->|Done or Max Steps| END[END]
  execute_tools --> call_model
```

### Key Highlights
1. **Custom Agent State Schema**: Defines structured fields (`messages`, `steps_taken`, `runs_mocked`) tracking graph operations.
2. **Conversation Persistence**: Built-in `MemorySaver` checkpointer that persists states at every node, enabling seamless multi-turn conversation threads.
3. **Adaptive Execution (API Fallback)**:
   - **Real Mode**: Uses OpenAI `gpt-4o-mini` with bound tools when an API key is available.
   - **Mock Mode**: Deterministically simulates reasoning and tool executions if no API key is set, enabling a **zero-configuration** demonstration!

---

## 🛠️ Features

* **Advanced Tool Calling**: Automatically executes registered python functions with proper signature schemas:
  * `calculate_expression`: Safe math evaluator.
  * `search_agent_database`: Simple mock vector database to fetch factual details.
* **Rich Console Output**: Utilizes `rich` terminal panels to show live color-coded node transitions, input/outputs, and messages.
* **Auto-Visualization**: Automatically compiles and writes graph schemas to a markdown-compatible [graph.md](graph.md) file.
* **Astral UV Support**: Leveraging a lightning-fast Python package resolver and virtual environments.

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have `uv` installed. If not, install it using:
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Setup Environment Variables
Copy the template environment file:
```bash
cp .env.example .env
```
Open `.env` and add your `OPENAI_API_KEY` (and optionally `LANGCHAIN_API_KEY` for real-time trace logging via LangSmith).

*(Note: If you do not specify an API key, the agent gracefully boots into Mock Mode so you can still explore all transitions and memory systems immediately!)*

### 3. Run the Agent
Run the interactive console using `uv`:
```bash
uv run main.py
```

Inside the console, you can run prompts like:
* `solve 3 * (5 + 10)` (Math tool execution)
* `what is LangGraph?` (Knowledge DB tool query)
* `who made it?` (Tests persistent memory retention across turns)
* `graph` (Renders the current workflow graph in the terminal)

---

## 📂 Project Structure

```
.
├── .env.example         # Template for system credentials
├── .gitignore           # Standard git exclusions (.venv, .env, graph visualizations)
├── README.md            # Highly detailed documentation
├── pyproject.toml       # Declares metadata & python dependencies
├── graph.md             # Auto-generated Mermaid graph visualization
└── src/
    ├── __init__.py      # Package indicator
    ├── agent.py         # Main StateGraph node, edge, and tool logic
    └── main.py          # Rich interactive console launcher
```
