"""Streamlit chess chatbot backed by Ollama, LangGraph, and an MCP Stockfish server.

Run: streamlit run chess_chat_app.py
Requirements: streamlit python-chess langchain-ollama langchain-mcp-adapters langgraph
Start your MCP server at http://localhost:8000/mcp first.
"""
import asyncio
import re
import uuid

import chess
import chess.svg
import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition
from typing_extensions import NotRequired

st.set_page_config(page_title="Chess MCP Chat", page_icon="♟️", layout="wide")
st.title("♟️ Chess chatbot")
st.caption("Play White using UCI moves (e2e4, g1f3, e7e8q), or ask chess questions.")

MCP_URL = "http://localhost:8000/mcp"
MODEL = "llama3.2:latest"

class ChessState(MessagesState):
    chess_fen: NotRequired[str]
    chess_fen_updated: NotRequired[str]
    chess_active: NotRequired[bool]
    move: NotRequired[str]
    tool_needed: NotRequired[bool]
    invalid_move: NotRequired[str]
    human_move: NotRequired[str]

if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = InMemorySaver()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_fen" not in st.session_state:
    st.session_state.current_fen = chess.STARTING_FEN
if "last_move" not in st.session_state:
    st.session_state.last_move = None

async def run_agent(user_text: str):
    """Build the graph in the current event loop and run one chat turn."""
    client = MultiServerMCPClient({
        "chess_server": {"transport": "http", "url": MCP_URL}
    })
    tools = await client.get_tools()
    tool_map = {tool.name: tool for tool in tools}
    if "get_best_move" not in tool_map:
        raise RuntimeError("MCP server does not expose 'get_best_move'.")

    llm = ChatOllama(model=MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    async def assess_tool_necessity(state: ChessState):
        last_message = state["messages"][-1] if state["messages"] else None
        if isinstance(last_message, HumanMessage):
            print("\n🔍 Assessing tool necessity for the last user message...")
            content = last_message.content.lower()
            prompt = f"""
 You are a chess assistant that determines if a chess tool is needed to respond to the user's message or if you can answer directly.
 You will ALWAYS say "true" if the user mentions a chess move in uci format (e.g., e2e4, g1f3).
 The user message is: {content}
 User message: {content}
 Your will answer by saying "true" if a tool is needed, or "false" if not."""
            tool_needed_response = await llm.ainvoke([SystemMessage(content=prompt)])
            if "true" in tool_needed_response.content.lower():
                print("Tool is needed for this message.")
                return {"tool_needed": True}
            else:
                print("Tool is NOT needed for this message.")
                return {"tool_needed": False}
        return {"tool_needed": False}

    async def agent(state: ChessState):
        fen = state.get("chess_fen", "start")
        tool_needed = state.get("tool_needed", False)
        user_text = next(
            (msg.content.strip() for msg in reversed(state["messages"])
             if isinstance(msg, HumanMessage)), ""
        )
        board = chess.Board() if fen == "start" else chess.Board(fen)

        # Extract a UCI move even from natural language such as "I will play e2e4".
        matches = re.findall(r"(?<![a-z0-9])[a-h][1-8][a-h][1-8][qrbn]?(?![a-z0-9])",
                             user_text.lower())
        if tool_needed:
            if len(matches) != 1:
                return {"messages": [AIMessage(content="Please specify one move in UCI format, for example e2e4.")],
                        "chess_fen": fen}
            user_move = matches[0]
            try:
                if board.turn != chess.WHITE:
                    raise ValueError("It is not White's turn.")
                board.push_uci(user_move)
                fen = board.fen()
                print("♟️ HUMAN MOVE:", user_move)
                print("✅ UPDATED FEN:", fen)
            except ValueError as exc:
                return {"messages": [AIMessage(content=f"Invalid chess move: {user_move}. {exc}")],
                        "chess_fen": fen}

        system_prompt = f"""
 You are a helpful AI assistant that can play chess. You have access to Stockfish and can use it to calculate the best chess move when needed. You are playing black against a human player. The human will provide their moves in UCI format (e.g., e2e4, g1f3).
 Only if the user has made a move, you will respond with your move in UCI format when it's your turn.


 Current chess position: {fen}


 RULES:
 - Answer general questions normally.
 - Only play chess moves when the user has made a move.
 - Never invent chess positions.
 - If playing chess, use get_best_move to calculate your move.
 - Always provide clear responses.
 """

        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        if tool_needed:
            print("\n🔧 Tools enabled")
            response = await llm_with_tools.ainvoke(messages)
        else:
            print("\n💬 Tools disabled")
            response = await llm.ainvoke(messages)
        if response.tool_calls:
            for call in response.tool_calls:
                print(f"\n🔧 LLM REQUESTED TOOL: {call['name']}")
                print(f"📥 Arguments: {call['args']}")
        else:
            print("\n💬 LLM responded without using tools")
        return {"messages": [response], "chess_fen": fen, "human_move": user_move if tool_needed else None}

    async def execute_tools(state: ChessState):
        print("\n🔧 Executing MCP tools...")
        fen = state.get("chess_fen", "start")

        for call in state["messages"][-1].tool_calls:
            name = call["name"]
            args = call["args"].copy()
            if name == "get_best_move":
                args["fen"] = fen

            # Streamlit-only addition: show spinner during Stockfish execution.
            if name == "get_best_move":
                with st.spinner("♟️ Calling Stockfish..."):
                    result = await tool_map[name].ainvoke(args)
            else:
                result = await tool_map[name].ainvoke(args)

            if name == "get_best_move":
                if isinstance(result, list):
                    move = result[0]["text"].strip()
                else:
                    move = str(result).strip()

                board = chess.Board() if fen == "start" else chess.Board(fen)
                try:
                    board.push_uci(move)
                    fen = board.fen()
                    print("♟️ MOVE PLAYED:", move)
                    print("✅ UPDATED FEN:", fen)
                except ValueError:
                    print("❌ Invalid move returned:", move)

                return {
                    "chess_fen_updated": fen,
                    "chess_active": fen != "start",
                    "move": move
                }
        return {}

    async def explain_move(state: ChessState):
        print("\n📝 Explaining the last chess move...")
        prompt = f"""
                You are an expert chess player explaining your moves in a live game.
                        You are playing black.
                        Your opponent just played the move {state.get("human_move", "")}.
                        Then, you played the move {state.get("move", "")}.
                        Explain your move in a few sentences.

                """
        with st.spinner("📝 Explaining the last chess move..."):
            response = await llm.ainvoke([SystemMessage(content=prompt)])
        return {"messages": [response], "chess_fen": state.get("chess_fen_updated")}

    graph_builder = StateGraph(ChessState)
    graph_builder.add_node("assess_tool_necessity", assess_tool_necessity)
    graph_builder.add_node("agent", agent)
    graph_builder.add_node("tools", execute_tools)
    graph_builder.add_node("explain", explain_move)
    graph_builder.add_edge(START, "assess_tool_necessity")
    graph_builder.add_edge("assess_tool_necessity", "agent")
    graph_builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph_builder.add_edge("tools", "explain")
    graph_builder.add_edge("explain", END)
    graph = graph_builder.compile(checkpointer=st.session_state.checkpointer)
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=user_text)],
         "chess_fen": st.session_state.current_fen},
        config={"configurable": {"thread_id": st.session_state.thread_id},
                "recursion_limit": 20},
    )

with st.sidebar:
    st.subheader("Game controls")
    if st.button("New game", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.checkpointer = InMemorySaver()
        st.session_state.chat_history = []
        st.session_state.current_fen = chess.STARTING_FEN
        st.session_state.last_move = None
        st.rerun()
    st.markdown("**MCP endpoint**")
    st.code(MCP_URL)
    st.markdown("**Ollama model**")
    st.code(MODEL)
    st.caption("Start the MCP server and Ollama before chatting.")

board_col, chat_col = st.columns([1, 1.6], gap="large")
with board_col:
    st.subheader("Live board")
    board = chess.Board(st.session_state.current_fen)
    svg = chess.svg.board(board=board, size=350, orientation=chess.WHITE,
                          lastmove=st.session_state.last_move)
    components.html(f"<div style='display:flex;justify-content:center'>{svg}</div>",
                    height=365)
    st.caption(f"Turn: {'White (you)' if board.turn == chess.WHITE else 'Black (Stockfish)'}")
    st.code(st.session_state.current_fen, language=None)
    if board.is_game_over():
        st.success(f"Game over: {board.result()}")

with chat_col:
    st.subheader("Chat")

    chat_container = st.container(height=450)

    # Chat input outside the container
    user_text = st.chat_input(
        "Enter a UCI move (e2e4) or ask a question",
        key="chess_chat_input"
    )

    # Everything displayed inside the scrollable container
    with chat_container:

        # Display previous messages
        for role, content in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(content)

        # Process new message
        if user_text:
            st.session_state.chat_history.append(
                ("user", user_text)
            )

            with st.chat_message("user"):
                st.markdown(user_text)

            with st.chat_message("AI"):
                try:
                    result = asyncio.run(run_agent(user_text))

                    answer = str(result["messages"][-1].content)

                    st.markdown(answer)

                    st.session_state.chat_history.append(
                        ("AI", answer)
                    )

                    # Update chessboard
                    new_fen = result.get(
                        "chess_fen",
                        st.session_state.current_fen
                    )

                    if new_fen != st.session_state.current_fen:
                        st.session_state.current_fen = new_fen

                        move_uci = result.get("move", "")

                        try:
                            st.session_state.last_move = chess.Move.from_uci(
                                move_uci
                            )
                        except ValueError:
                            st.session_state.last_move = None

                    st.rerun()

                except Exception as exc:
                    st.error(f"Could not process message: {exc}")