import os
from typing import TypedDict, Annotated, Sequence, Literal
from dotenv import load_dotenv

# Load env variables
load_dotenv()

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# 1. DEFINE CUSTOM STATE SCHEMA
# ==========================================
class AgentState(TypedDict):
    """
    Represents the internal state of our agent.
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    steps_taken: int
    runs_mocked: bool

# ==========================================
# 2. DEFINE SYSTEM TOOLS
# ==========================================
@tool
def calculate_expression(expression: str) -> str:
    """
    Safely calculates simple mathematical expressions containing numbers, +, -, *, /, and parentheses.
    Use this tool whenever the user asks for mathematical calculations or expression evaluation.
    """
    import re
    # Clean expression and restrict characters for safety
    clean = re.sub(r"[^0-9+\-*/().\s]", "", expression)
    try:
        # Safe eval using limited globals/locals
        result = eval(clean, {"__builtins__": None}, {})
        return f"Calculation Result: {expression} = {result}"
    except Exception as e:
        return f"Error evaluating expression '{expression}': {str(e)}"

@tool
def search_agent_database(query: str) -> str:
    """
    Queries a local vector DB or knowledge base for information about LangGraph, agents, or the system.
    Use this tool to find facts about LangGraph, its creators, or architectural definitions.
    """
    query_lower = query.lower()
    if "langgraph" in query_lower:
        return (
            "LangGraph is a library for building stateful, multi-actor applications with LLMs. "
            "It is built on top of LangChain and allows you to create agentic workflows with "
            "loops, custom states, and complex conditional transitions. Unlike LangChain's legacy agents, "
            "LangGraph gives you full control over the execution graph, state models, and tool calls."
        )
    elif "creator" in query_lower or "who made" in query_lower:
        return "LangGraph was developed by Harrison Chase and the team at LangChain Inc. in early 2024."
    elif "memory" in query_lower or "checkpoint" in query_lower:
        return (
            "LangGraph supports persistent agent memory using Checkpointers. The `MemorySaver` "
            "is an in-memory checkpointer that saves state at every node, enabling multi-turn conversation "
            "memory, time-travel debugging, and persistent sessions."
        )
    else:
        return f"Database query matching '{query}': Found 0 direct articles. Recommended action: Check spelling or ask about LangGraph features."

# List of tools available to our agent
TOOLS = [calculate_expression, search_agent_database]
TOOLS_MAP = {t.name: t for t in TOOLS}

# Check for Google API Key
API_KEY_PRESENT = bool(os.getenv("GOOGLE_API_KEY")) and os.getenv("GOOGLE_API_KEY") != "your_google_api_key_here"

if API_KEY_PRESENT:
    # Initialize ChatGoogleGenerativeAI (Gemini) and bind tools
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    model_with_tools = model.bind_tools(TOOLS)
else:
    model_with_tools = None

# ==========================================
# 3. DEFINE GRAPH NODES
# ==========================================
def call_model_node(state: AgentState) -> dict:
    """
    Node that queries the LLM or falls back to a deterministic Mock LLM if no API key is provided.
    """
    messages = state.get("messages", [])
    steps = state.get("steps_taken", 0) + 1
    
    # 1. API Key is present: use real LLM (Gemini)
    if API_KEY_PRESENT and model_with_tools is not None:
        response = model_with_tools.invoke(messages)
        return {
            "messages": [response],
            "steps_taken": steps,
            "runs_mocked": False
        }
    
    # 2. API Key is absent: execute high-quality Mock LLM simulation
    last_message = messages[-1]
    last_text = last_message.content.lower()
    
    # Check if we already got tool responses
    has_tool_response = any(isinstance(m, ToolMessage) for m in messages)
    
    if not has_tool_response:
        # Check if the user is asking about math
        if any(char in last_text for char in ["+", "-", "*", "/", "calculate", "solve", "math"]):
            # Generate a mock tool call for math
            expr = "".join(c for c in last_text if c.isdigit() or c in "+-*/(). ")
            expr = expr.strip() or "2 + 2"
            mock_ai_message = AIMessage(
                content="Let me calculate that mathematical expression for you.",
                tool_calls=[{
                    "name": "calculate_expression",
                    "args": {"expression": expr},
                    "id": "mock_call_1"
                }]
            )
        # Check if user is asking about LangGraph
        elif any(kw in last_text for kw in ["langgraph", "creator", "who made", "memory", "checkpointer"]):
            mock_ai_message = AIMessage(
                content="I'll search my local knowledge database to fetch accurate details.",
                tool_calls=[{
                    "name": "search_agent_database",
                    "args": {"query": last_text},
                    "id": "mock_call_2"
                }]
            )
        # Regular chat request
        else:
            mock_ai_message = AIMessage(
                content="Hello! I am a LangGraph Agent running in **Mock Mode** because no Google API key was found in `.env`. "
                        "Try asking me to calculate something (e.g., `solve 15 * 6 - 9`) or ask about LangGraph (e.g., `what is LangGraph?`) "
                        "to see me execute multi-node tool calling transitions!"
            )
    else:
        # We have a tool response, compile final summary
        tool_msg = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
        mock_ai_message = AIMessage(
            content=f"Based on my tools, here is the answer:\n\n👉 **{tool_msg.content}**\n\n*(Note: This is simulated in Mock Mode)*"
        )
        
    return {
        "messages": [mock_ai_message],
        "steps_taken": steps,
        "runs_mocked": True
    }

def execute_tools_node(state: AgentState) -> dict:
    """
    Node that parses the last AI message's tool calls and executes them.
    """
    messages = state.get("messages", [])
    last_message = messages[-1]
    
    tool_outputs = []
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]
            
            # Retrieve tool function
            tool_func = TOOLS_MAP.get(tool_name)
            if tool_func:
                try:
                    result = tool_func.invoke(tool_args)
                except Exception as e:
                    result = f"Error executing tool: {str(e)}"
            else:
                result = f"Tool '{tool_name}' not found."
                
            # Create tool message response
            tool_outputs.append(
                ToolMessage(
                    content=str(result),
                    name=tool_name,
                    tool_call_id=tool_id
                )
            )
            
    return {
        "messages": tool_outputs
    }

# ==========================================
# 4. DEFINE CONDITIONAL ROUTING EDGES
# ==========================================
def should_continue(state: AgentState) -> Literal["execute_tools", "__end__"]:
    """
    Determines if the graph should transition to the tool node or terminate.
    """
    messages = state.get("messages", [])
    last_message = messages[-1]
    
    # Safely avoid running more than 5 iterations (guard against infinite loops)
    if state.get("steps_taken", 0) >= 5:
        return END
        
    # If the last message has tool calls, we execute tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "execute_tools"
        
    # Otherwise, stop
    return END

# ==========================================
# 5. COMPILE THE STATE GRAPH
# ==========================================
workflow = StateGraph(AgentState)

# Add nodes to graph
workflow.add_node("call_model", call_model_node)
workflow.add_node("execute_tools", execute_tools_node)

# Set starting point
workflow.add_edge(START, "call_model")

# Add conditional routing
workflow.add_conditional_edges(
    "call_model",
    should_continue,
    {
        "execute_tools": "execute_tools",
        END: END
    }
)

# Add transition from tools back to model
workflow.add_edge("execute_tools", "call_model")

# Compile with persistent memory checkpointing
memory = MemorySaver()
compiled_graph = workflow.compile(checkpointer=memory)

# ==========================================
# 6. HELPER FOR VISUALIZING MERMAID DIAGRAM
# ==========================================
def get_graph_mermaid() -> str:
    """
    Generates a markdown-compatible Mermaid flowchart representation of the compiled graph.
    """
    try:
        return compiled_graph.get_graph().to_mermaid()
    except Exception:
        # Fallback manual representation
        return (
            "graph TD\n"
            "  __start__[START] --> call_model\n"
            "  call_model -->|should_continue| execute_tools\n"
            "  call_model -->|should_continue| __end__[END]\n"
            "  execute_tools --> call_model"
        )
