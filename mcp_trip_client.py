"""
NYC TLC Trip Duration — MCP Client / Agent
=============================================
A standalone LangGraph agent that treats the trip-duration model purely as
an *external* tool, reachable only through MCP (Model Context Protocol).
It never imports the model, scaler, or feature-engineering code directly —
it doesn't even know those exist as Python objects. It connects to an
already-running mcp_trip_server.py over HTTP/SSE, asks "what tools do you
have?", and binds whatever comes back to the LLM. The agent logic here
would work unmodified against a server written in any other language,
running on another machine, or exposing a completely different model —
that decoupling is the point of MCP.

This is independent from agentic_nyc_tlc.py, which shows the opposite,
tightly-coupled pattern (Python @tool functions bound directly into the
same LangGraph process as the model). Compare the two side by side.

Start the server first (Terminal 1):
    python mcp_trip_server.py

Then run this client (Terminal 2):
    python mcp_trip_client.py
    python mcp_trip_client.py --server-url http://localhost:8000/sse

Architecture
────────────
  ┌────────────────────────── this process ───────────────────────────┐
  │  User query (CLI)                                                  │
  │       │                                                            │
  │       ▼                                                            │
  │  ┌──────────────┐  tool_calls   ┌──────────────┐                   │
  │  │  agent node  │ ─────────────▶│  tools node  │                   │
  │  │    (LLM)     │◀───────────── │ (MCP client) │                   │
  │  └──────────────┘   results     └──────┬───────┘                   │
  └─────────────────────────────────────────┼───────────────────────────┘
                                             │ MCP (HTTP / SSE)
                                             ▼
                                  ┌───────────────────────┐
                                  │  mcp_trip_server.py    │
                                  │  (separate process)    │
                                  │  Random Forest model   │
                                  └───────────────────────┘

Usage
─────
  python mcp_trip_client.py                       # uses Anthropic Claude
  python mcp_trip_client.py --provider openai     # uses OpenAI GPT-4o
  python mcp_trip_client.py --model gpt-4o-mini   # override model ID

  API keys (set as env vars before running):
    Anthropic: ANTHROPIC_API_KEY=sk-ant-…
    OpenAI:    OPENAI_API_KEY=sk-…

Requires:
    pip install mcp langchain-mcp-adapters langchain-core langgraph langchain-anthropic
"""

from __future__ import annotations

import argparse
import asyncio
import operator
import os
import sys
from typing import Annotated, List, Literal, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

try:
    from langchain_anthropic import ChatAnthropic
    _ANTHROPIC_OK = True
except ImportError:
    _ANTHROPIC_OK = False

try:
    from langchain_openai import ChatOpenAI
    _OPENAI_OK = True
except ImportError:
    _OPENAI_OK = False

# Enable ANSI colour codes in Windows Terminal / PowerShell
if sys.platform == "win32":
    os.system("")
_COLORS = sys.stdout.isatty()

_DEFAULT_SERVER_URL = "http://localhost:8000/sse"

_SYSTEM_PROMPT = """\
You are an NYC taxi trip planning assistant. Your tools are served by a
remote MCP server (a Random Forest model trained on January 2024 NYC TLC
data) — you do not run the model yourself, every tool call is sent over
MCP (Model Context Protocol) to a separate process that actually performs
the prediction.

TOOLS AVAILABLE (discovered dynamically from the MCP server at startup):
  get_current_datetime()               — call first for any time-sensitive query
  predict_trip_duration(pu, do, ...)   — single trip prediction
  sweep_departure_times(pu, do, day)   — ranked hourly table for a route
  optimize_itinerary(start, stops, ...)— best stop ordering by total travel time

GUIDANCE:
• "Will I make it in time?" — call get_current_datetime, then predict_trip_duration,
  then compare the predicted arrival against the deadline. Give a clear yes/no verdict.
• "When should I leave?" — use sweep_departure_times.
• Multiple destinations — use optimize_itinerary.
• Always interpret the number: go beyond the raw minutes — give actionable advice.
• Note when reliability may be lower: the model was trained on January 2024 data;
  summer heat, holidays, severe weather, or post-2024 patterns may differ.

MODEL LIMITATIONS:
  • Haversine (straight-line) distance — not actual road distance.
  • Pickup/dropoff zone IDs are fixed dummies (central Manhattan).
  • Best for NYC; global addresses are rough extrapolations only.
"""


# ══════════════════════════════════════════════════════════════════════════════
# LLM factory (provider-agnostic)
# ══════════════════════════════════════════════════════════════════════════════

def _create_llm(provider: str, model: Optional[str]):
    if provider == "anthropic":
        if not _ANTHROPIC_OK:
            raise ImportError(
                "Anthropic package not found. Run: pip install langchain-anthropic"
            )
        return ChatAnthropic(model=model or "claude-sonnet-4-6", temperature=0)
    if provider == "openai":
        if not _OPENAI_OK:
            raise ImportError(
                "OpenAI package not found. Run: pip install langchain-openai"
            )
        return ChatOpenAI(model=model or "gpt-4o", temperature=0)
    raise ValueError(f"Unknown provider '{provider}'. Choose 'anthropic' or 'openai'.")


# ══════════════════════════════════════════════════════════════════════════════
# LangGraph state, nodes, and conditional edge
# ══════════════════════════════════════════════════════════════════════════════

class TripAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]


def _make_agent_node(llm_with_tools):
    """The agent node is async because every LLM round-trip may need to wait
    on MCP tool calls, which are themselves async (JSON-RPC over a pipe)."""
    async def agent_node(state: TripAgentState) -> dict:
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}
    return agent_node


def _route_after_agent(state: TripAgentState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "__end__"


def build_graph(tools: list, llm_with_tools):
    """
    Compile the LangGraph state machine.
    Graph topology: START → agent → (tool_calls?) → tools → agent → … → END
    `tools` here are MCP-backed LangChain tools fetched at startup, not local
    Python functions — ToolNode invokes them the same way either way, the
    actual call just happens to cross a process boundary via MCP.
    """
    graph = StateGraph(TripAgentState)
    graph.add_node("agent", _make_agent_node(llm_with_tools))
    graph.add_node("tools", ToolNode(tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent", _route_after_agent, {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "agent")
    return graph.compile()


# ══════════════════════════════════════════════════════════════════════════════
# CLI display helpers
# ══════════════════════════════════════════════════════════════════════════════

def _yellow(s: str) -> str:
    return f"\033[33m{s}\033[0m" if _COLORS else s

def _cyan(s: str) -> str:
    return f"\033[36m{s}\033[0m" if _COLORS else s

def _bold(s: str) -> str:
    return f"\033[1m{s}\033[0m" if _COLORS else s


def _fmt_args(args: dict) -> str:
    """Compact representation of tool arguments for one-line display."""
    parts = []
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 45:
            v = v[:42] + "…"
        elif isinstance(v, list):
            inner = ", ".join(repr(x) for x in v[:4])
            v = f"[{inner}{'…' if len(v) > 4 else ''}]"
        parts.append(f"{k}={repr(v)}")
    return ", ".join(parts)


def _print_message(msg: BaseMessage) -> None:
    """Print one message as it streams through the graph."""
    if isinstance(msg, AIMessage):
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            for tc in tool_calls:
                print(_yellow(f"  [→ MCP call: {tc['name']}({_fmt_args(tc['args'])})]"), flush=True)
        else:
            content = msg.content
            if isinstance(content, list):
                content = "".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            if content:
                print(f"\n{_bold('Agent:')} {content}", flush=True)
    elif isinstance(msg, ToolMessage):
        name = getattr(msg, "name", "tool")
        content = str(msg.content)
        if "\n" in content:
            print(_cyan(f"  [← MCP result from {name}]"), flush=True)
            for line in content.splitlines():
                print(f"    {line}", flush=True)
        else:
            print(_cyan(f"  [← MCP result from {name}: {content}]"), flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Interactive CLI loop
# ══════════════════════════════════════════════════════════════════════════════

async def run_chat(compiled_graph, show_graph: bool = True) -> None:
    if show_graph:
        try:
            print("\n── LangGraph state machine (Mermaid) ───────────────────────")
            print(compiled_graph.get_graph().draw_mermaid())
            print("─────────────────────────────────────────────────────────────")
        except Exception:
            pass

    print(_bold("\nNYC TLC Trip Agent — via MCP  ·  type 'quit' to exit"))
    print("─────────────────────────────────────────────────────────────")
    print("Story 1 — try: \"Will I make my 1pm meeting at Beer Sheva if I leave Tel Aviv now?\"")
    print("Story 2 — try: \"When's the best time to drive from Beer Sheva to Tel Aviv on Monday?\"")
    print("Story 3 — try: \"Visit the Carmel Market, Mahanei Yehuda Market & Beer Sheva from Tel Aviv — best order?\"")
    print("─────────────────────────────────────────────────────────────\n")

    history: List[BaseMessage] = [SystemMessage(content=_SYSTEM_PROMPT)]

    while True:
        try:
            user_input = await asyncio.to_thread(input, "You: ")
            user_input = user_input.strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        history.append(HumanMessage(content=user_input))

        print()
        seen = len(history)
        current_msgs = history

        async for state in compiled_graph.astream(
            {"messages": history}, stream_mode="values"
        ):
            current_msgs = state["messages"]
            for msg in current_msgs[seen:]:
                _print_message(msg)
            seen = len(current_msgs)

        history = current_msgs
        print()


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

async def _amain(provider: str, model: Optional[str], show_graph: bool, server_url: str) -> None:
    
    mcp_servers = {"trip_duration": {"url": server_url, "transport": "sse"}}
    
    print(f"Connecting to MCP server at {server_url} …", end=" ", flush=True)
    mcp_client = MultiServerMCPClient(mcp_servers)
    
    tools = await mcp_client.get_tools()
    print(f"done — {len(tools)} tool(s) discovered over MCP:")
    
    for t in tools:
        desc = (t.description or "").strip().splitlines()[0] if t.description else ""
        print(f"  • {t.name:<24} {desc[:70]}")

    llm            = _create_llm(provider, model)
    llm_with_tools = llm.bind_tools(tools)
    compiled       = build_graph(tools, llm_with_tools)

    await run_chat(compiled, show_graph=show_graph)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NYC TLC LangGraph Agent Demo — MCP client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python mcp_trip_client.py\n"
            "  python mcp_trip_client.py --provider openai\n"
            "  python mcp_trip_client.py --server-url http://localhost:8000/sse\n"
        ),
    )
    parser.add_argument(
        "--provider", default="anthropic", choices=["anthropic", "openai"],
        help="LLM provider (default: anthropic)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override the default model ID for the chosen provider",
    )
    parser.add_argument(
        "--server-url", default=_DEFAULT_SERVER_URL,
        help=f"MCP server SSE URL (default: {_DEFAULT_SERVER_URL})",
    )
    parser.add_argument(
        "--no-graph", action="store_true",
        help="Skip printing the Mermaid graph at startup",
    )
    args = parser.parse_args()

    asyncio.run(_amain(args.provider, args.model, show_graph=not args.no_graph, server_url=args.server_url))


if __name__ == "__main__":
    main()
