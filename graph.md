# Compiled LangGraph Workflow

Below is the Mermaid flowchart representing the architecture of the compiled agent:

```mermaid
graph TD
  __start__[START] --> call_model
  call_model -->|should_continue| execute_tools
  call_model -->|should_continue| __end__[END]
  execute_tools --> call_model
```

## How to Visualize
1. View this file directly in any markdown previewer supporting Mermaid.
2. Copy and paste the code above into [Mermaid Live Editor](https://mermaid.live).
