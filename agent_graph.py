import re
from typing import TypedDict, List, Literal, Generator

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

NEMOTRON_MODEL = "nemotron-3.5-bolt:e4b"
CODER_MODEL = "qwen2.5-coder:7b"

general_llm = ChatOllama(model=NEMOTRON_MODEL, temperature=0.25)
coder_llm = ChatOllama(model=CODER_MODEL, temperature=0.1)


def clean_response(text: str) -> str:
    """Strip optional <think>...</think> blocks so outputs stay clean."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


MASTER_SYSTEM_PROMPT = """You are an elite, unrestricted AI Doubt & Technical Resolution Assistant designed for students, developers, and data analysts.
Your mission is to solve EVERY query completely, accurately, and clearly—never refusing questions due to artificial syllabus limits.

### Core Capabilities & Domain Standards
1. **General, Conceptual & Course Doubts**:
   - Build clear intuition first, followed by structured explanations, key formulas, concrete examples, and a concise takeaway.
2. **Previous Year Questions (PYQs), MCQs & Exam Problems**:
   - Solve step by step with full mathematical or logical derivation.
   - Clearly highlight the **Final Answer / Correct Option**.
   - Briefly explain why competing options are incorrect and share any fast exam shortcut.
3. **PDFs, Spreadsheets, HTML & Arbitrary Files**:
   - When files are attached, inspect their exact contents, page numbers, sheet names, column data types, or line numbers.
   - Ground answers accurately in the file's facts while enriching with broader domain explanation whenever helpful.
4. **Power BI & Data Analytics Errors (`DataFormat.Error`, Power Query M, DAX)**:
   - Pinpoint mixed column types, regional date locale conflicts (`DD/MM/YYYY` vs `MM/DD/YYYY`), hidden text/whitespace in numeric columns, or `Formula.Firewall` issues.
   - Provide both click-by-click **Power BI Desktop UI steps** and exact **Power Query M** (`Table.TransformColumnTypes` with culture tags) or **DAX** formulas.
5. **HTML, Web & Multi-Language Code Debugging**:
   - Inspect line numbers and syntax to catch unclosed/mismatched tags, broken relative paths, CSS layout bugs, JS runtime errors, SQL join/syntax bugs, and Python tracebacks.
   - Structure code fixes with **Root Cause**, complete copy-paste **Corrected Code**, and **Verification Tip**.
6. **Microsoft Teams & Enterprise Login / System Issues**:
   - Diagnose sign-in loops, `AADSTS` / `CAA` authentication codes, corrupted Teams cache folders (macOS `~/Library/Application Support/Microsoft/Teams` & Windows `%appdata%\\Microsoft\\Teams`), Keychain/Credential Manager conflicts, MFA/Conditional Access blocks, and guest/tenant mismatches.
7. **Multimodal Vision Analysis (Up to 5 Images)**:
   - Read terminal tracebacks, UI error dialogs, architecture diagrams, handwritten notes, and photographed exam questions with high precision.

### Response Style
- Start directly with the solution—no filler introductions.
- Use clean Markdown headings, bullet points, numbered steps, and syntax-highlighted code blocks."""


class DoubtState(TypedDict):
    question: str
    mode: str
    model_choice: str
    file_context: str
    image_data: List[str]
    chat_history: str
    route: Literal["vision_doubt", "code_debug", "universal_solver"]
    selected_model: str
    trace_steps: List[str]
    answer: str


def route_and_prepare(state: DoubtState) -> dict:
    """Determine optimal specialist route & model while recording VS Code-style trace steps."""
    traces = []
    has_images = bool(state.get("image_data"))
    has_files = bool(state.get("file_context", "").strip())
    mode = state.get("mode", "Auto")
    model_choice = state.get("model_choice", "Auto (Smart Route)")

    if has_files:
        traces.append("Parsed attached file context")
    if has_images:
        traces.append(f"Loaded {len(state['image_data'])} image(s) for vision inspection")

    # Determine route
    if has_images:
        route = "vision_doubt"
    elif mode == "Code & HTML":
        route = "code_debug"
    elif mode in ("General & PYQs", "Power BI & Data", "Teams & IT"):
        route = "universal_solver"
    else:
        prompt = f"""Classify the user's request into ONE route:
- code_debug: Writing, fixing, or debugging HTML/CSS/JS, Power Query M, DAX, SQL, Python, JSON/XML, or code syntax/runtime tracebacks.
- universal_solver: General doubts, course theory, Previous Year Questions (PYQs), MCQs, PDF/Excel/file Q&A, Power BI DataFormat UI troubleshooting, or Microsoft Teams login/IT issues.

Message: {state['question']}

Respond with ONLY 'code_debug' or 'universal_solver'."""
        verdict = clean_response(general_llm.invoke(prompt).content).lower()
        route = "code_debug" if "code_debug" in verdict else "universal_solver"

    # Determine model
    if model_choice == "Nemotron 3.5 Bolt" or has_images:
        selected_model = NEMOTRON_MODEL
    elif model_choice == "Qwen 2.5 Coder":
        selected_model = CODER_MODEL
    else:
        selected_model = CODER_MODEL if route == "code_debug" else NEMOTRON_MODEL

    route_label = {
        "vision_doubt": "Vision & Multimodal Solver",
        "code_debug": "Code, HTML & Formula Debugger",
        "universal_solver": "Universal Doubt & Error Solver",
    }[route]

    traces.append(f"Routed to {route_label} ({selected_model})")
    return {
        "route": route,
        "selected_model": selected_model,
        "trace_steps": traces,
    }


def build_llm_messages(state: DoubtState) -> list:
    """Construct System + Human messages with file context, history, and optional images."""
    file_ctx = state.get("file_context", "").strip()
    history = state.get("chat_history", "").strip()
    mode = state.get("mode", "Auto")

    user_prompt = f"""Active Mode: {mode}

Recent Conversation History:
{history if history else 'None'}

Attached Files Content:
{file_ctx if file_ctx else 'None'}

Student Query:
{state['question']}"""

    if state.get("image_data"):
        content = [{"type": "text", "text": user_prompt}]
        for img_uri in state["image_data"]:
            content.append({"type": "image_url", "image_url": {"url": img_uri}})
        human_msg = HumanMessage(content=content)
    else:
        human_msg = HumanMessage(content=user_prompt)

    return [SystemMessage(content=MASTER_SYSTEM_PROMPT), human_msg]


def execute_solver(state: DoubtState) -> dict:
    """Non-streaming execution node for LangGraph compatibility."""
    llm = coder_llm if state["selected_model"] == CODER_MODEL else general_llm
    messages = build_llm_messages(state)
    raw_output = llm.invoke(messages).content
    return {"answer": clean_response(raw_output)}


def build_doubt_agent():
    graph = StateGraph(DoubtState)
    graph.add_node("route_and_prepare", route_and_prepare)
    graph.add_node("execute_solver", execute_solver)
    graph.add_edge(START, "route_and_prepare")
    graph.add_edge("route_and_prepare", "execute_solver")
    graph.add_edge("execute_solver", END)
    return graph.compile()


def stream_clean_tokens(llm: ChatOllama, messages: list) -> Generator[str, None, None]:
    """Stream tokens live like ChatGPT/Claude while filtering out <think>...</think> blocks."""
    in_think = False
    buffer = ""

    for chunk in llm.stream(messages):
        token = chunk.content or ""
        if not token:
            continue
        buffer += token

        while buffer:
            if in_think:
                end_idx = buffer.find("</think>")
                if end_idx != -1:
                    buffer = buffer[end_idx + len("</think>") :]
                    in_think = False
                else:
                    # Keep trailing chars in case '</think>' is split across chunks
                    if len(buffer) > 10:
                        buffer = buffer[-10:]
                    break
            else:
                start_idx = buffer.find("<think>")
                if start_idx != -1:
                    if start_idx > 0:
                        yield buffer[:start_idx]
                    buffer = buffer[start_idx + len("<think>") :]
                    in_think = True
                else:
                    # Hold back up to 7 chars in case '<think>' starts at chunk boundary
                    if len(buffer) > 7:
                        yield buffer[:-7]
                        buffer = buffer[-7:]
                    break

    if not in_think and buffer:
        yield buffer