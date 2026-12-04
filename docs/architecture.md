# Credit Risk Assessment Assistant Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Chatbot]
    UI --> A[LangGraph Agent State]
    A --> L[LLM Node: Ollama]
    L -->|conditional tool calls| T[LangGraph Tool Node]
    T --> ML[ML Classification Tool]
    T --> RAG[ChromaDB Policy Search]
    T --> G[Neo4j Graph Query]
    ML --> T
    RAG --> T
    G --> T
    T -->|structured ToolMessage| L
    L -->|final grounded answer| UI
```

The graph stores messages, tool results, execution logs, and an iteration
counter. Each tool round increments the counter; after five rounds the agent
forces a final response and reports anything unresolved.

The three tools also work independently:

- `src.predict.predict_credit_risk` loads the saved classifier.
- `rag.retriever.policies_search` searches the persisted ChromaDB collection.
- `src.graph_tool.query_graph` queries Neo4j loan-product relationships.
