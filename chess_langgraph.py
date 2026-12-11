import asyncio
import json
from pyexpat.errors import messages
import chess

from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import tools_condition

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)


# --------------------------------
# 1. DEFINE STATE
# --------------------------------

class ChessState(MessagesState):
    chess_fen: str
    chess_fen_updated: str
    chess_active: bool
    move: str = None
    tool_needed: bool = False
    human_move: str = None


# --------------------------------
# 2. CONNECT TO MCP SERVER
# --------------------------------

async def main():

    client = MultiServerMCPClient(
        {
            "chess_server": {
                "transport": "http",
                "url": "http://localhost:8000/mcp"
            }
        }
    )

    tools = await client.get_tools()

    tool_map = {tool.name: tool for tool in tools}

    print("Available tools:", list(tool_map))

    # --------------------------------
    # 3. INITIALIZE LLM
    # --------------------------------

    llm = ChatOllama(
        model="llama3.2:latest",
        temperature=0
    )

    llm_with_tools = llm.bind_tools(tools)

    # --------------------------------
    # 4. AGENT NODE
    # --------------------------------

    async def assess_tool_necessity(state: ChessState):
        # Determine if a tool is needed based on the last user message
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
            tool_needed_response = await llm.ainvoke(
                [SystemMessage(content=prompt)]
            )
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

        # Get the latest human message
        user_move = next(
            (msg.content.strip() for msg in reversed(state["messages"])
            if isinstance(msg, HumanMessage)),
            ""
        )

        # Update chess position if the user entered a UCI move
        board = chess.Board() if fen == "start" else chess.Board(fen)

        if len(user_move) in (4, 5):
            try:
                board.push_uci(user_move)
                fen = board.fen()

                print("♟️ HUMAN MOVE:", user_move)
                print("✅ UPDATED FEN:", fen)

            except ValueError:
                print("❌ Invalid chess move:", user_move)

        system_prompt = f"""
        You are a helpful AI assistant that can play chess. You have access to Stockfish and can use it to calculate the best chess move when needed. You are playing black against a human player. The human will provide their moves in UCI format (e.g., e2e4, g1f3). 
        If the user has made a move, you will respond with your move in UCI format when it's your turn.


        Current chess position: {fen}

        RULES:
        - Answer general questions normally.
        - Only play chess moves when the user has made a move.
        - Never invent chess positions.
        - If playing chess, use get_best_move to calculate your move.
        - Always provide clear responses.
        """

        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"]
        ]

        # Choose whether tools are available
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

        return {
            "messages": [response],
            "chess_fen": fen,
            "human_move": user_move
        }

        # async def update_fen(state: ChessState):
        #     # Update the chess FEN after a move has been made by human
        #     print("\n♟️ Updating chess FEN after human move...")
        #     prompt = f"""
        #     You are a chess assistant that updates the chess FEN after a human move.
        #     Current chess position: {state.get("chess_fen", "start")}. The user will provide a move in UCI format. Your task is to validate the move and return the updated FEN.
            
        #     Your answer should be a single string containing the updated FEN.
        #     """
        #     updated_fen_response = await llm.ainvoke(
        #         [SystemMessage(content=prompt)] + state["messages"]
        #     )
        #     return {
        #         "chess_fen_updated": updated_fen_response.content.strip(),
        #     }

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
            response = await llm.ainvoke(
                [SystemMessage(content=prompt)])
        return {"messages": [response], "chess_fen": state.get("chess_fen_updated")}
    # --------------------------------
    # 5. MCP TOOL NODE
    # --------------------------------

    async def execute_tools(state: ChessState):

        print("\n🔧 Executing MCP tools...")
        fen = state.get("chess_fen", "start")


        for call in state["messages"][-1].tool_calls:

            name = call["name"]
            args = call["args"].copy()

            if name == "get_best_move":
                args["fen"] = fen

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
    # --------------------------------
    # 6. BUILD LANGGRAPH
    # --------------------------------

    workflow = StateGraph(ChessState)
    workflow.add_node("assess_tool_necessity", assess_tool_necessity)
    workflow.add_node("agent", agent)
    workflow.add_node("tools", execute_tools)
    workflow.add_node("explain", explain_move)

    workflow.add_edge(START, "assess_tool_necessity")
    workflow.add_edge("assess_tool_necessity", "agent")

    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END
        }
    )

    workflow.add_edge("tools", "explain")
    workflow.add_edge("explain", END)

    # --------------------------------
    # 7. MEMORY
    # --------------------------------

    memory = InMemorySaver()

    graph = workflow.compile(
        checkpointer=memory
    )

    config = {
        "configurable": {
            "thread_id": "chess_game_1"
        },
        "recursion_limit": 20
    }

    # --------------------------------
    # 8. CHAT LOOP
    # --------------------------------

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["quit", "exit"]:
            break

        if user_input.lower() == "/new":
            config["configurable"]["thread_id"] = (
                f"conv_{id(object())}"
            )
            print("New conversation started.")
            continue

        result = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        print("\nAI:", result["messages"][-1].content)

        print("\nCURRENT CHESS STATE:")
        print("FEN:", result.get("chess_fen_updated", "start"))
        print("Active:", result.get("chess_active", False))



if __name__ == "__main__":
    asyncio.run(main())