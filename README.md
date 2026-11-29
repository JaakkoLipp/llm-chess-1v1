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

### Takebacks and draw offers

- **Take back** (under the board) undoes your last move. If the LLM has already replied, its reply is undone too. If the LLM is still thinking, its request is cancelled and any late reply is thrown away. OpenRouter may still bill a request that was already sent. In hot-seat games, Take back undoes the last move. To play without takebacks, untick **Allow takebacks**.
- **Draw offers** work as in over-the-board chess: tick **Offer a draw with my move**, then move. The LLM answers on its next turn by accepting or by playing on.
- An LLM playing a human may also offer a draw. An **Accept draw** / **Decline** banner appears; making a move also declines.
- Offers are marked `(=)` in the move log.
- LLM-vs-LLM games never include draw offers: those prompts are unchanged from v1.2.

No key or credits? Run `python llm_chess.py --demo` and play against a random legal mover.

## Settings

- **Seconds / LLM turn**: default 120. Retries share the turn deadline.
- **Seconds / human turn**: default 0 (untimed). If you set a limit and run out of time, you lose that game.
- Tokens / request default to 8,192. Reasoning support varies by model.
- The move cap defaults to 0 (no cap).

## Files and options

- PGN and JSON logs save to `chess_games/` after every move. Human moves are marked `"player": "human"`, and draw offers `"offer_draw": true`. Taken-back moves are kept in the JSON under `takebacks`. The PGN records `WhitePlayer`/`BlackPlayer` tags and a `Takebacks` count.
- `--demo`: random legal moves without API calls.
- `--port 8766`: use another port.
- **Ctrl+C** stops the server. Refreshing the browser does not load an updated file; restart the server.

## Development

```sh
python -m unittest -v test_llm_chess
```

The tests use only the standard library and `chess`, and make no network calls. CI runs them on Python 3.10 and 3.13. Version plans and their critiques are in [`docs/superpowers/plans/`](docs/superpowers/plans/).
