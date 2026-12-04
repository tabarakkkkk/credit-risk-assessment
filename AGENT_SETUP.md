# LangGraph Agent setup (apply on `langgraph-agent`)

## 1. Branch
The uploaded repository is already checked out on `langgraph-agent`. This branch points
to the same commit as `main` and includes the current ML + Neo4j implementation.
Do not switch to `Phase_2`: that branch contains the RAG implementation but predates
the current Neo4j work. This bundle ports the RAG files from `origin/Phase_2` while
keeping the current `main` code.

## 2. Copy
Copy the folders/files in this bundle into the repository root, preserving paths.
It adds `rag/`, `policies/`, `src/agent_state.py`, `src/agent_tools.py`, and `src/agent.py`.

## 3. Install dependencies
From the repository root, with the project virtual environment activated:

    python -m pip install -r requirements-agent.txt

Also make sure the existing `requirements.txt` dependencies are installed.

## 4. Configure keys
Copy `.env.agent.example` values into the repository's `.env` file.
Install Ollama (https://ollama.com), start it, then run `ollama pull llama3.2:1b`
once (or another tool-calling-capable model, e.g. `qwen2.5:7b`). No API key
or internet is needed at runtime for the LLM itself.
Set the Neo4j variables to the database used by the project.

## 5. Build ChromaDB
The RAG code stores its persistent collection in `rag/chroma_db/` and ingests the
Markdown policy files. Run:

    python -m rag.ingest

Then test retrieval:

    python -c "from rag.retriever import policies_search; print(policies_search('What documents are required for an education loan?'))"

## 6. Test the tool adapters (no live LLM required)

    python -m pytest tests/test_agent_tools.py -q

## 7. Test the live Agent
After the API key is configured:

    python -c "from src.agent import run_agent; print(run_agent('What documents are required for an education loan?'))"

A live LLM call is required for this test. Neo4j questions additionally require the
Neo4j service to be running and the graph to have been built.

## 8. Streamlit integration
The current `app/main.py` does not yet have a Chatbot page. Add this import near the
other imports:

    from src.agent import run_agent

Then add the following at the bottom of `app/main.py`:

    st.divider()
    st.header("Credit Risk Assistant Chatbot")
    st.caption("Answers are grounded in the ML model, sample policy documents, and Neo4j graph when relevant.")

    if "agent_chat" not in st.session_state:
        st.session_state.agent_chat = []

    for message in st.session_state.agent_chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about credit risk, loan policies, or loan requirements...")
    if prompt:
        st.session_state.agent_chat.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking and selecting the relevant tools..."):
                response = run_agent(prompt)
            st.markdown(response["answer"])
            if response.get("logs"):
                with st.expander("Agent execution log"):
                    st.json(response["logs"])
            st.caption(f"Tool iterations: {response.get('iterations', 0)} / 5")
        st.session_state.agent_chat.append(
            {"role": "assistant", "content": response["answer"]}
        )

Run:

    streamlit run app/main.py

## 9. Git
After local tests pass:

    git status
    git add rag policies src/agent.py src/agent_state.py src/agent_tools.py tests/test_agent_tools.py requirements-agent.txt .env.agent.example AGENT_SETUP.md app/main.py
    git commit -m "Implement LangGraph agent with ML RAG and Neo4j tools"
    git push -u origin langgraph-agent

Do not commit `.env`, API keys, local virtual environments, or user databases.

## Notes
- The LLM dynamically chooses tools; it is not forced to call all three.
- The graph allows at most five tool-execution rounds. After five rounds, it generates
  a final response without another tool call.
- `iteration_count` counts tool rounds, not raw LLM invocations.
- The sample policy documents in this project are educational examples, not official
  bank lending rules.
- This implementation uses a fully local LLM served by Ollama through
  `langchain-ollama`; no API key or internet access is required for the LLM.
