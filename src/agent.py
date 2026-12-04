"""LangGraph agent that dynamically chooses ML, ChromaDB and Neo4j tools."""
import json
import os
import uuid
import ast
from typing import Any

import urllib.request

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent_state import AgentState
from src.agent_tools import AGENT_TOOLS

load_dotenv()

SYSTEM_PROMPT = """You are Credit Risk Assessment Assistant, an educational decision-support agent.
You have three tools:
1) credit_risk_prediction: estimates default risk from all required applicant features.
2) search_lending_policies: retrieves passages from the supplied lending-policy documents.
3) query_lending_graph: queries structured loan-product, eligibility, document and policy relationships.

Choose tools dynamically based on the user's request. Do not call every tool automatically.
For applicant risk estimates, use the ML tool only when the user provides all required model fields.
For policy text and guideline explanations, use the ChromaDB search tool.
Questions about previous defaults, repayment, DTI, interest rates, eligibility guidance, or policy
wording must use search_lending_policies. Do not use Neo4j for those policy questions.
For structured loan product requirements, including documents a lender may request and eligibility conditions,
product comparisons, and graph relationships, use Neo4j. For example, an education-loan question
asking what documents are required must call query_lending_graph with query_type='product_requirements'
and product='EDUCATION'; do not treat policy-document titles or retrieved source names as applicant
documents. Use the actual documents and conditions returned by the graph, and describe them as
hypothetical or lender-dependent requirements rather than upload instructions.
For combined questions, use the relevant combination of tools. If required applicant fields are missing,
ask the user for them instead of inventing values or making an ML prediction.
Treat retrieved policy documents as educational sample policies, not official bank rules.
Never invent prediction values, policy passages, graph facts, or sources. Do not claim that a policy
file or source title is an applicant requirement unless the tool result explicitly says so. Clearly
identify tool errors.
Never display tool-call JSON, query syntax, pseudo-code, or hypothetical example results to the user.
If a tool is needed, call the tool first. If the tool cannot be called or returns an error, explain the
actual error briefly instead of writing an example query or inventing results.
When application history is provided, answer history questions only from those saved records. Never
expose another user's data, and never invent a previous application.
The system does not approve or reject loans. Explain results as estimates, not lending decisions.
Answer in the user's language. Be concise but explain which evidence supports the answer.
"""

def _model():
    # Some Windows security tools set SSLKEYLOGFILE to a protected device
    # path. Clear it before importing the Ollama client, because the client
    # may be initialized during module import.
    os.environ.pop("SSLKEYLOGFILE", None)

    # Import lazily so the Streamlit app and the non-LLM tools can start even
    # when Ollama is not installed or is temporarily unavailable.
    from langchain_ollama import ChatOllama

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        urllib.request.urlopen(base_url, timeout=2)
    except Exception as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {base_url}. Make sure the Ollama "
            f"app/service is running, then try again. (Underlying error: {exc})"
        )
    configured_model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    if configured_model == "llama3.1":
        configured_model = "llama3.2:1b"
    return ChatOllama(
        model=configured_model,
        temperature=0,
        base_url=base_url,
    )

def _extract_text(content: Any) -> str:
    """Return just the human-readable text from an LLM message's content.

    OpenAI-style messages return `content` as a plain string. Gemini (and some
    other providers) return a list of content blocks instead, e.g.
    [{"type": "text", "text": "...", "extras": {"signature": "..."}}].
    Blindly doing str(content) on that list dumps internal fields (like the
    signature blob) straight into the answer, so we pull out only the text.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        if parts:
            return "\n".join(parts).strip()
    return str(content)


def _jsonable(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def _text_tool_calls(content: Any) -> list[dict]:
    """Recover tool calls printed as JSON by small local models."""
    text = _extract_text(content).strip()
    if not text or "function" not in text:
        return []
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    calls = []
    for item in parsed if isinstance(parsed, list) else []:
        fn = item.get("function", {}) if isinstance(item, dict) else {}
        name = fn.get("name")
        if name in {tool.name for tool in AGENT_TOOLS}:
            calls.append({
                "name": name,
                "args": fn.get("parameters", {}) or {},
                "id": f"text_call_{uuid.uuid4().hex[:12]}",
                "type": "tool_call",
            })
    return calls

def build_agent():
    llm = _model()
    llm_with_tools = llm.bind_tools(AGENT_TOOLS)
    tool_node = ToolNode(AGENT_TOOLS, handle_tool_errors=True)

    def agent_node(state: AgentState):
        messages = state["messages"]
        iteration = state.get("iteration_count", 0)

        # Once five tool rounds have executed, force a grounded final response.
        if iteration >= 5:
            response = llm.invoke([
                SystemMessage(content=SYSTEM_PROMPT + """
The maximum of five tool iterations has been reached. Do not call more tools.
Produce the best final answer using only the conversation and tool results already available.
State clearly what remains unresolved if required information could not be retrieved.
"""),
                *messages,
            ])
            return {"messages": [response], "final_answer": _extract_text(response.content)}

        response = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT), *messages])
        tool_calls = getattr(response, "tool_calls", []) or []
        if not tool_calls:
            printed_calls = _text_tool_calls(response.content)
            if printed_calls:
                response = AIMessage(content="", tool_calls=printed_calls)
                tool_calls = printed_calls
        new_logs = list(state.get("logs", []))
        if tool_calls:
            next_iteration = iteration + 1
            for call in tool_calls:
                new_logs.append({
                    "iteration": next_iteration,
                    "action": "tool_call",
                    "tool": call.get("name"),
                    "tool_input": call.get("args", {}),
                    "tool_output": None,
                    "tool_call_id": call.get("id"),
                })
            return {
                "messages": [response],
                "iteration_count": next_iteration,
                "logs": new_logs,
            }

        return {
            "messages": [response],
            "final_answer": _extract_text(response.content),
        }

    def tools_node(state: AgentState):
        # ToolNode executes all tool calls emitted by the LLM in this iteration.
        result = tool_node.invoke({"messages": state["messages"]})
        returned = result.get("messages", [])
        logs = list(state.get("logs", []))
        # Match by tool_call_id (not tool name) so two calls to the same tool
        # in one iteration each get their own output filled in correctly.
        by_call_id = {
            item.get("tool_call_id"): i
            for i, item in enumerate(logs)
            if item.get("tool_output") is None and item.get("tool_call_id") is not None
        }
        for tool_message in returned:
            if isinstance(tool_message, ToolMessage):
                matched = by_call_id.get(tool_message.tool_call_id)
                if matched is not None:
                    logs[matched] = {**logs[matched], "tool_output": tool_message.content}
        return {"messages": returned, "logs": logs}

    def route_after_agent(state: AgentState):
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    return graph.compile()

def run_agent(question: str, chat_history: list | None = None) -> dict:
    if not isinstance(question, str) or not question.strip():
        return {"status": "error", "answer": "Please enter a non-empty question.",
                "logs": [], "iterations": 0}
    try:
        graph = build_agent()
        messages = list(chat_history or [])
        messages.append(HumanMessage(content=question.strip()))
        result = graph.invoke({
            "messages": messages,
            "iteration_count": 0,
            "logs": [],
            "final_answer": "",
        })
        return {
            "status": "ok",
            "answer": result.get("final_answer") or _extract_text(result["messages"][-1].content),
            "logs": result.get("logs", []),
            "iterations": result.get("iteration_count", 0),
        }
    except Exception as exc:
        return {
            "status": "error",
            "answer": f"Agent error: {type(exc).__name__}: {exc}",
            "logs": [],
            "iterations": 0,
        }


def _cli():
    """Minimal command-line chat loop for manual testing without Streamlit."""
    print("Credit Risk Assistant (type 'exit' to quit)\n")
    history: list = []
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        response = run_agent(question, chat_history=history)
        print(f"\nAssistant: {response['answer']}")
        print(f"[iterations used: {response['iterations']}/5]")
        if response.get("logs"):
            print("[tool calls this turn]:")
            for entry in response["logs"]:
                print(f"  #{entry['iteration']} {entry['tool']} -> input={entry['tool_input']}")
                print(f"       output={entry.get('tool_output')}")
        print()
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=response["answer"]))


if __name__ == "__main__":
    _cli()
