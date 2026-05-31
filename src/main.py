import sys
import os
import uuid
from dotenv import load_dotenv

# Ensure we can load env
load_dotenv()

# Add root folder to sys.path so we can import src.agent
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich.markdown import Markdown
from rich.live import Live

from src.agent import compiled_graph, get_graph_mermaid, API_KEY_PRESENT
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# Initialize Rich Console
console = Console()

def print_welcome_banner():
    """
    Displays a premium, visually stunning welcome banner.
    """
    banner = Text()
    banner.append("\n=== 🦜🔗 LANGGRAPH ACTIVE AGENT INTERACTIVE CONSOLE ===\n", style="bold cyan")
    banner.append("Built on top of LangChain StateGraph & Astral UV\n", style="italic dim white")
    
    console.print(Panel(banner, border_style="cyan", title="[bold white]LangGraph Agent[/bold white]", expand=False))
    
    # Print status info
    status_table = Table(show_header=False, box=None, padding=(0, 2))
    
    # API key status
    if API_KEY_PRESENT:
        status_table.add_row("[bold green]●[/bold green] OpenAI API Key", "[green]Loaded (Using real GPT-4o-mini)[/green]")
    else:
        status_table.add_row("[bold yellow]●[/bold yellow] OpenAI API Key", "[yellow]Not Found (Running in Mock Simulation Mode)[/yellow]")
        
    status_table.add_row("[bold cyan]●[/bold cyan] Checkpointer Memory", "[cyan]Active (MemorySaver Session Saver)[/cyan]")
    status_table.add_row("[bold magenta]●[/bold magenta] Graph Visualization", "[magenta]Enabled (Exported to graph.md)[/magenta]")
    
    console.print(Panel(status_table, title="System Configuration", border_style="dim white", expand=False))

def export_graph_visualization():
    """
    Generates and saves the Mermaid graph visualization.
    """
    mermaid_str = get_graph_mermaid()
    md_content = f"""# Compiled LangGraph Workflow

Below is the Mermaid flowchart representing the architecture of the compiled agent:

```mermaid
{mermaid_str}
```

## How to Visualize
1. View this file directly in any markdown previewer supporting Mermaid.
2. Copy and paste the code above into [Mermaid Live Editor](https://mermaid.live).
"""
    try:
        # Write to graph.md in the root directory
        filepath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "graph.md")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md_content)
        console.print(f"[bold green]✔[/bold green] Exported graph structure to [cyan]graph.md[/cyan]\n")
    except Exception as e:
        console.print(f"[bold red]✘[/bold red] Failed to export graph: {str(e)}\n")

def run_agent_loop():
    """
    Starts the interactive chat loop with checkpointing.
    """
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    
    console.print(f"[bold cyan]ℹ[/bold cyan] Started chat session. Thread ID: [bold magenta]{thread_id}[/bold magenta]")
    console.print("[dim white]Type 'exit', 'quit', or 'q' to end the session. Type 'graph' to show the Mermaid representation.[/dim white]\n")
    
    while True:
        try:
            user_input = console.input("[bold green]User [/bold green]❯ ")
            if not user_input.strip():
                continue
                
            clean_input = user_input.strip().lower()
            if clean_input in ["exit", "quit", "q"]:
                console.print("\n[bold cyan]Goodbye![/bold cyan]")
                break
                
            if clean_input == "graph":
                console.print("\n[bold magenta]Mermaid Graph Structure:[/bold magenta]")
                console.print(Markdown(f"```mermaid\n{get_graph_mermaid()}\n```"))
                console.print()
                continue
                
            # Input message
            input_state = {
                "messages": [HumanMessage(content=user_input)],
                "steps_taken": 0,
                "runs_mocked": not API_KEY_PRESENT
            }
            
            console.print(Panel(f"Running LangGraph execution workflow...", border_style="dim white", expand=False))
            
            # Stream events through the compiled graph
            # The checkpointer handles saving the state across multiple turns
            for event in compiled_graph.stream(input_state, config, stream_mode="updates"):
                for node_name, node_update in event.items():
                    console.print(f"[bold cyan]▶ Node Completed:[/bold cyan] [bold yellow]{node_name}[/bold yellow]")
                    
                    # Print node changes
                    if "messages" in node_update:
                        for msg in node_update["messages"]:
                            if isinstance(msg, AIMessage):
                                # Check if it is a tool calling message
                                if hasattr(msg, "tool_calls") and msg.tool_calls:
                                    for tc in msg.tool_calls:
                                        console.print(f"   [dim yellow]↪ Request Tool:[/dim yellow] [bold green]{tc['name']}[/bold green] with args {tc['args']}")
                                if msg.content:
                                    # Output markdown friendly representation
                                    console.print(Panel(
                                        Markdown(msg.content),
                                        title=f"[bold blue]Agent ({node_name})[/bold blue]",
                                        border_style="blue",
                                        expand=False
                                    ))
                            elif isinstance(msg, ToolMessage):
                                console.print(Panel(
                                    f"[bold cyan]Tool Response ({msg.name}):[/bold cyan]\n{msg.content}",
                                    border_style="magenta",
                                    expand=False
                                ))
                                
            console.print("[dim green]─── Node Execution Completed ───[/dim green]\n")
            
        except KeyboardInterrupt:
            console.print("\n\n[bold yellow]Session interrupted. Goodbye![/bold yellow]")
            break
        except Exception as e:
            console.print(f"\n[bold red]An error occurred in LangGraph stream execution:[/bold red] {str(e)}")
            console.print("[dim white]Please verify your dependencies and environment variables.[/dim white]\n")

def main():
    print_welcome_banner()
    export_graph_visualization()
    run_agent_loop()

if __name__ == "__main__":
    main()
