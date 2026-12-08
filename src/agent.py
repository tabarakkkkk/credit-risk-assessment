"""LangGraph agent that dynamically chooses ML, ChromaDB and Neo4j tools."""
import json
import os
import uuid
import ast
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent_state import AgentState
from src.agent_tools import AGENT_TOOLS, TOOLS_BY_NAME
from src.query_understanding import understand_query

load_dotenv()

SYSTEM_PROMPT = """You are Credit Risk Assessment Assistant, an educational decision-support agent.
You have three tools:
1) credit_risk_prediction: estimates default risk from all required applicant features.
2) search_lending_policies: retrieves passages from the supplied lending-policy documents.
3) query_lending_graph: queries structured loan-product, eligibility, document and policy relationships.

Choose tools dynamically based on the user's request. Do not call every tool automatically.
For applicant risk estimates, use the ML tool only when the user provides all required model fields.
If the user asks generally what makes a loan risky, explain general risk factors from policy evidence; do not invent applicant values and do not call the ML tool.
For a specific risk prediction, if any required applicant field is missing, say that the specific answer cannot be determined and ask for the missing fields.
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
Answer naturally and directly. If information is unavailable, say that it is not stated in the available project data and explain what is missing. Never output JSON, function-call syntax, schema text, or code fences as the final answer.
"""

def _model():
    """Return the free local model used for open-ended wording.

    Tool routing is handled before this model is called whenever the intent is
    clear. Ollama keeps the remaining conversational path free and local.
    """
    os.environ.pop("SSLKEYLOGFILE", None)
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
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


def _safe_final_answer(answer: str, logs: list[dict]) -> str:
    """Prevent raw model tool-call payloads from appearing in the UI."""
    text = str(answer or "").strip()
    raw_markers = ("\"function\"", "\"parameters\"", "type\":\"function\"")
    if not any(marker in text for marker in raw_markers):
        return text
    successful = [entry for entry in logs if entry.get("tool_output")]
    if successful:
        latest = successful[-1]
        return (
            f"The available result was returned by {latest.get('tool', 'the selected tool')}.\n"
            f"{latest.get('tool_output')}"
        )
    return "That information is not stated in the available project data, and no supporting tool result was found."


def _text_tool_calls(content: Any) -> list[dict]:
    """Recover tool calls printed as JSON by small local models."""
    text = _extract_text(content).strip()
    if not text or "function" not in text:
        return []
    parsed = []
    # Some local models emit several JSON objects next to each other instead
    # of returning one valid JSON array. Decode every object that is present.
    decoder = json.JSONDecoder()
    cursor = 0
    while cursor < len(text):
        start = text.find("{", cursor)
        if start < 0:
            break
        try:
            item, end = decoder.raw_decode(text[start:])
            parsed.append(item)
            cursor = start + end
        except json.JSONDecodeError:
            cursor = start + 1
    if not parsed:
        try:
            value = ast.literal_eval(text)
            parsed = value if isinstance(value, list) else [value]
        except (ValueError, SyntaxError):
            return []
    calls = []
    for item in parsed:
        fn = item.get("function", {}) if isinstance(item, dict) else {}
        if isinstance(fn, str):
            name = fn
            parameters = item.get("parameters", item.get("arguments", {}))
        else:
            name = fn.get("name") if isinstance(fn, dict) else None
            parameters = fn.get("parameters", fn.get("arguments", {})) if isinstance(fn, dict) else {}
        if name in {tool.name for tool in AGENT_TOOLS}:
            calls.append({
                "name": name,
                "args": parameters or {},
                "id": f"text_call_{uuid.uuid4().hex[:12]}",
                "type": "tool_call",
            })
    return calls


def _repair_schema_arguments(tool_name: str, args: Any, messages: list) -> dict:
    """Repair a schema-as-arguments call occasionally emitted by tiny models."""
    if not isinstance(args, dict) or "properties" not in args:
        return args if isinstance(args, dict) else {}
    if tool_name != "query_lending_graph":
        return {}
    question = " ".join(
        str(getattr(message, "content", "")) for message in messages[-3:]
    ).upper()
    product = "EDUCATION" if "EDUCATION" in question or "STUDENT" in question else ""
    if "DOCUMENT" in question or "REQUIREMENT" in question or "ELIGIB" in question:
        return {
            "query_type": "product_requirements",
            "product": product,
            "query": question.lower(),
        }
    return {"query_type": "list_products"}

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
        # Some small local models return a nested OpenAI-style shape after
        # LangChain has already normalized it, for example:
        # args={"function": {"name": "...", "parameters": {...}}}.
        # ToolNode expects the actual parameter dictionary in `args`.
        normalized_tool_calls = []
        for call in tool_calls:
            args = call.get("args", {}) or {}
            tool_name = call.get("name")
            if isinstance(args, dict):
                nested = args.get("function")
                if isinstance(nested, dict):
                    tool_name = nested.get("name", tool_name)
                    args = nested.get("parameters", nested.get("arguments", {})) or {}
                elif isinstance(nested, str):
                    # Ollama may emit:
                    # {type: function, function: tool_name, parameters: {...}}
                    tool_name = nested
                    args = args.get("parameters", args.get("arguments", {})) or {}
            args = _repair_schema_arguments(tool_name, args, messages)
            normalized_tool_calls.append({**call, "name": tool_name, "args": args})
        if normalized_tool_calls:
            tool_calls = normalized_tool_calls
            response = AIMessage(content=response.content, tool_calls=tool_calls)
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
        # Do not spend a hosted-LLM round on a clear graph lookup. The
        # understanding layer has already identified the intent and product.
        understanding = understand_query(
            question,
            [str(getattr(item, "content", "")) for item in (chat_history or [])],
        )
        product = understanding.get("entities", {}).get("product")
        # Keep ordinary document questions on the LLM/tool path. The graph
        # shortcut is reserved for explicit graph/product-relationship asks;
        # this prevents a broad "education loan documents" question from
        # bypassing the ChromaDB policy tool.
        explicit_graph_request = any(word in question.lower() for word in (
            "neo4j", "graph", "relationship", "connected to", "compare products",
        ))
        if understanding.get("intent") == "graph_query" and product and explicit_graph_request:
            query_type = "product_policies" if any(
                word in question.lower() for word in ("policy", "policies", "govern")
            ) else "product_requirements"
            result = TOOLS_BY_NAME["query_lending_graph"].invoke({
                "query_type": query_type,
                "product": product,
                "query": question,
            })
            if result.get("status") == "ok":
                data = result.get("result", {})
                if query_type == "product_requirements":
                    answer = (
                        f"For the {data.get('product', product)}, documents that may be required include: "
                        f"{'; '.join(data.get('documents', []))}. "
                        f"Eligibility conditions include: {'; '.join(data.get('eligibility_conditions', []))}."
                    )
                else:
                    answer = f"The policies connected to the {data.get('product', product)} are: {', '.join(data.get('policies', []))}."
                return {
                    "status": "ok",
                    "answer": answer + " These are sample project requirements and may depend on the lender.",
                    "logs": [{"iteration": 1, "action": "tool_call", "tool": "query_lending_graph", "tool_input": {"query_type": query_type, "product": product}, "tool_output": result}],
                    "iterations": 1,
                }
        graph = build_agent()
        messages = list(chat_history or [])
        messages.append(HumanMessage(content=question.strip()))
        result = graph.invoke({
            "messages": messages,
            "iteration_count": 0,
            "logs": [],
            "final_answer": "",
        })
        answer = _safe_final_answer(
            result.get("final_answer") or _extract_text(result["messages"][-1].content),
            result.get("logs", []),
        )
        return {
            "status": "ok",
            "answer": answer,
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
