import wikipedia
from ddgs import DDGS
from mcp.server.fastmcp import FastMCP
import chess    
from pathlib import Path

mcp = FastMCP()

# @mcp.tool()
# def play_chess(fen: str = "start", move: str = "") -> str:
#     """
#     Play chess against a human or another AI.

#     Use this tool to:
#     - Start a new chess game
#     - View the current board
#     - Get all legal moves
#     - Make a chess move
#     - Check for checkmate, stalemate, or game over

#     IMPORTANT:
#     - The AI chooses which move to play.
#     - Moves must use UCI notation (e.g. e2e4, g1f3).
#     - Pass the returned FEN into the next tool call.
#     - Use fen="start" to start a new game.
#     - Leave move empty to inspect the board.
#     """

#     try:
#         board = (
#             chess.Board()
#             if fen == "start"
#             else chess.Board(fen)
#         )

#         if move:
#             chess_move = chess.Move.from_uci(move)

#             if chess_move not in board.legal_moves:
#                 return json.dumps({
#                     "error": f"Illegal move: {move}",
#                     "legal_moves": [
#                         m.uci() for m in board.legal_moves
#                     ],
#                     "fen": board.fen()
#                 })

#             board.push(chess_move)

#         result = {
#             "board": str(board),
#             "fen": board.fen(),
#             "turn": "white" if board.turn else "black",
#             "legal_moves": [
#                 m.uci() for m in board.legal_moves
#             ],
#             "is_check": board.is_check(),
#             "is_checkmate": board.is_checkmate(),
#             "is_stalemate": board.is_stalemate(),
#             "game_over": board.is_game_over(),
#             "result": (
#                 board.result()
#                 if board.is_game_over()
#                 else "*"
#             )
#         }

#         return json.dumps(result)

#     except Exception as e:
#         return json.dumps({"error": str(e)})

STOCKFISH_PATH = (
    Path(__file__).resolve().parent
    / "engine"
    / "stockfish-windows-x86-64-universal.exe"
)
import chess.engine

@mcp.tool()
def get_best_move(fen: str) -> str:
    """
    Find the best chess move using Stockfish.
    Only use this tool when the agent needs to make a chess move.

    Args:
        fen: Current chess position in FEN notation.

    Returns:
        Best move in UCI notation, such as e2e4.
    """

    board = chess.Board() if fen == "start" else chess.Board(fen)

    if board.is_game_over():
        return "Game over"

    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH)) as engine:
        result = engine.play(
            board,
            chess.engine.Limit(time=0.5)
        )

    return result.move.uci()
if __name__ == "__main__":
    mcp.run(transport="streamable-http")
    # test stockfish
    