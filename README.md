# LLM Chess Arena 1v1

Play chess between two OpenRouter models, or play against one yourself. Live board, move log, per-player reasoning settings, and turn deadlines. One Python file; Python 3.10+.

```sh
python -m pip install chess
python llm_chess.py
```

Open http://127.0.0.1:8765, choose a player for each side, then click **Start game**. API usage costs OpenRouter credits; the key stays in server memory.

## Players

Each side is either **LLM (OpenRouter)** (enter a model ID and reasoning effort) or **Human**.

- **LLM vs LLM**: the models play automatically until a result.
- **Human vs LLM**: click a piece, then one of the highlighted squares. You can also type a move in SAN (`Nf3`, `O-O`, `e8=Q`) or UCI (`g1f3`, `e7e8q`). A picker appears when a pawn promotes. The board is drawn from your side, and **Resign** is available at any time.
- **Human vs human**: two people share the board (hot-seat). No API key needed. **Resign** applies to the side to move.

No key or credits? Run `python llm_chess.py --demo` and play against a random legal mover.

## Settings

- **Seconds / LLM turn**: default 120. Retries share the turn deadline.
- **Seconds / human turn**: default 0 (untimed). If you set a limit and run out of time, you lose that game.
- Tokens / request default to 8,192. Reasoning support varies by model.
- The move cap defaults to 0 (no cap).

## Files and options

- PGN and JSON logs save to `chess_games/` after every move. Human moves are marked `"player": "human"`. The PGN records `WhitePlayer`/`BlackPlayer` tags.
- `--demo`: random legal moves without API calls.
- `--port 8766`: use another port.
- **Ctrl+C** stops the server. Refreshing the browser does not load an updated file; restart the server.

## Development

```sh
python -m unittest -v test_llm_chess
```

The tests use only the standard library and `chess`, and make no network calls. CI runs them on Python 3.10 and 3.13. The v1.2.0 plan and its critique are in [`docs/superpowers/plans/`](docs/superpowers/plans/2026-11-28-v1.2-human-vs-llm.md).
