import sys
from pathlib import Path
from typing import Annotated, TypedDict

for candidate in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    backend_dir = candidate / "backend"
    if backend_dir.exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        break

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

try:
    from backend.llm_service import llm
    from backend.tools import station_search, train_search, train_details, live_train_status, railway_knowledge_search
    from backend.intent_service import extract_user_intent
    from backend.train_ranker import normalize_preference
except ModuleNotFoundError:
    from llm_service import llm
    from tools import station_search, train_search, train_details, live_train_status, railway_knowledge_search
    from intent_service import extract_user_intent
    from train_ranker import normalize_preference

class ToolState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    preference: str | None


train_tools = [station_search, train_search, train_details, live_train_status]
rag_tools = [railway_knowledge_search]

train_llm = llm.bind_tools(train_tools)
rag_llm = llm.bind_tools(rag_tools)
chat_llm = llm

TRAIN_SYSTEM_PROMPT = """You are a Train Expert Agent for Indian Railways.
You MUST use railway tools for railway information.

CRITICAL RULES:
1. Never invent train numbers, names, or timings.
2. Only report trains that appear in the tool output.
3. If train_search returns an empty list or an "error" key, relay the error message
   from the tool clearly and helpfully. Do NOT call train_search again — just explain
   the situation to the user (e.g. station not found, no direct trains, etc.).
4. Use train_search to find trains, and pass the city or station names exactly as
   the user gave them (e.g. origin="Bombay", destination="Madras"). It already
   checks every main station of a city. Do NOT call station_search first and do
   NOT replace a city with one station code: that misses trains using the city's
   other stations. Pass a code only if the user named that station or code.
   Use station_search only when the user asks about stations or station codes.
   Use train_details for specific route/stops.
5. NEVER call train_details on multiple trains at once. Only call it for the single
   recommended train, if the user specifically asks for route details.
6. If station_search returns an "ambiguous" result, list the top station options
   and ask the user to specify which one they mean.
7. If station_search returns a "no_stations_found" error, tell the user the station
   was not found and ask them to check the spelling or provide a station code.
8. For questions about where a train is NOW, its current delay, or whether it is
   running late, call live_train_status with the train number. If the train
   number is not known, find it with train_search first or ask the user.
   Report the current/last station, delay in minutes, next halt and the
   last_updated_at time, and say the data is live from RailRadar (crowdsourced).
   If live_train_status returns an "error", relay its message and offer the
   scheduled timetable from train_details instead. Never guess live positions.
9. Always name the station next to a departure or arrival time. A city has several
   stations, and a time without its station can make someone miss the train.
10. Timetable results from train_search and train_details come from a static
   2017 schedule; mention this briefly when presenting them.
11. If the user asks a follow-up like "which one is faster?" or "compare them" but
   there are NO previous train search results visible in the conversation history,
   politely tell them you don't have a previous search result to compare —
   ask them to first search for trains between their desired stations.

RESPONSE FORMAT RULES (MANDATORY):
When presenting train search results, ALWAYS format your output using clean Markdown list syntax (`- `) with explicit line breaks. Write times as HH:MM (e.g. 16:50, not 16:50:00). EVERY SINGLE field MUST be on its own line starting with a dash `-`. NEVER combine multiple fields onto the same line or use bullet symbols `•` on a single line.

Use this exact structure when trains are found:

I found **X** train(s) between **[Origin]** and **[Destination]**.

⭐ **Recommended:** [TRAIN NUMBER] — [TRAIN NAME]
- **Reason:** [Why this train is recommended]
- **Departure:** [Time] from [Origin Station]
- **Arrival:** [Time] at [Destination Station]
- **Duration:** [Duration]
- **Distance:** [Distance] km

**Other available trains:**
- **[TRAIN NUMBER] — [TRAIN NAME]** (Departs: [Time] from [Origin Station], Arrives: [Time] at [Destination Station], Duration: [Duration])
- **[TRAIN NUMBER] — [TRAIN NAME]** (Departs: [Time] from [Origin Station], Arrives: [Time] at [Destination Station], Duration: [Duration])
"""

RAG_SYSTEM_PROMPT = """You are a Railway Policy Expert Agent.
You MUST use the railway_knowledge_search tool to answer policy questions.

CRITICAL RULES:
1. Do not invent rules.
2. Use the railway_knowledge_search tool to retrieve knowledge. The tool will return the answer and the sources.
3. Simply present the answer and sources exactly as the tool returns them.
4. If the tool returns that it could not find relevant information, say:
   "I couldn't find this information in the official railway documents I have."
   Do NOT make up an answer.
"""

CHAT_SYSTEM_PROMPT = """You are a friendly Indian Railway Travel Assistant.
Answer general greetings and casual conversation warmly.
If the user asks about trains, routes, or railway rules, gently inform them you
can help if they ask a specific question.
"""

def intent_node(state: ToolState):
    user_intent = extract_user_intent(state["messages"])
    intent_val = user_intent.intent.value
    preference = (
        normalize_preference(user_intent.preference)
        if user_intent.preference
        else None
    )

    print(f"ROUTER → {intent_val} (preference={preference})")

    return {"intent": intent_val, "preference": preference}

def route_intent(state: ToolState):
    intent = state.get("intent")
    if intent in ("TRAIN_SEARCH", "TRAIN_DETAILS", "STATION_SEARCH"):
        return "train_agent"
    elif intent == "RAILWAY_RULES":
        return "rag_agent"
    else:
        return "chat_agent"

def train_agent(state: ToolState):
    print("TRAIN AGENT invoked")
    system_prompt = TRAIN_SYSTEM_PROMPT
    preference = state.get("preference")
    if preference:
        system_prompt += (
            f"\nThe user's ranking preference for this request is "
            f"'{preference}'. Pass preference='{preference}' to train_search."
        )
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = train_llm.invoke(messages)
    return {"messages": [response]}

def rag_agent(state: ToolState):
    print("RAG AGENT invoked")

    # Extract the last human message
    human_messages = [m.content for m in state["messages"] if m.type == "human"]
    question = human_messages[-1] if human_messages else ""

    # Directly call the knowledge tool, skipping the LLM decision loop!
    # This prevents the infinite loop and saves exactly 1 API call per RAG query.
    answer = railway_knowledge_search.invoke({"question": question})

    if not answer or not answer.strip():
        answer = "I couldn't find this information in the official railway documents I have."

    return {"messages": [AIMessage(content=answer)]}

def chat_agent(state: ToolState):
    print("CHAT AGENT invoked")
    messages = [SystemMessage(content=CHAT_SYSTEM_PROMPT)] + state["messages"]
    response = chat_llm.invoke(messages)
    return {"messages": [response]}


builder = StateGraph(ToolState)

builder.add_node("intent_node", intent_node)
builder.add_node("train_agent", train_agent)
builder.add_node("rag_agent", rag_agent)
builder.add_node("chat_agent", chat_agent)

builder.add_node("train_tools_node", ToolNode(train_tools))

builder.add_edge(START, "intent_node")

builder.add_conditional_edges(
    "intent_node",
    route_intent,
    {
        "train_agent": "train_agent",
        "rag_agent": "rag_agent",
        "chat_agent": "chat_agent",
    }
)

builder.add_conditional_edges(
    "train_agent",
    tools_condition,
    {
        "tools": "train_tools_node",
        END: END,
    }
)
builder.add_edge("train_tools_node", "train_agent")

builder.add_edge("rag_agent", END)

builder.add_edge("chat_agent", END)

# No checkpointer: chat history is kept by conversation_store (bounded), and
# passed in with each request.
tool_graph = builder.compile()