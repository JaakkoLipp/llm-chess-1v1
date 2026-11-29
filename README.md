# LLM Chess Arena 1v1

Play chess between two OpenRouter models, or play against one yourself. The app shows a live board, player cards with clocks and live cost, the move list, and a log of every LLM request. It is one Python file and needs Python 3.10+.

```sh
python -m pip install chess
python llm_chess.py
```

Open http://127.0.0.1:8765, pick a quick setup (**Play White vs LLM**, **Play Black vs LLM**, **LLM vs LLM** or **Two players**) or choose each side yourself, then click **Start game**. API usage costs OpenRouter credits; the key stays in server memory.

## Players

Each side is **LLM** (an OpenRouter model ID and a reasoning effort) or **Human**. **Swap sides** exchanges them.

- **LLM vs LLM**: the models play automatically until there is a result.
- **Human vs LLM**: click a piece, then one of the highlighted squares. You can also type a move in SAN (`Nf3`, `O-O`, `e8=Q`) or UCI (`g1f3`, `e7e8q`). A picker appears when a pawn promotes. The board is drawn from your side, and **Resign** is available at any time.
- **Human vs human**: two people share the board (hot-seat). No API key is needed. **Resign** applies to the side to move.

After a game, **Rematch** replays the same setup, **Rematch, swap colours** switches sides, and **New setup** reopens the form with the last game's settings.

No key or credits? Run `python llm_chess.py --demo` and play against a random legal mover.

### Takebacks and draw offers

- **Take back** (under the board) undoes your last move. If the LLM has already replied, its reply is undone too.
  - If the LLM is still thinking, its request is cancelled and any late reply is thrown away. OpenRouter may still bill a request that was already sent.
  - In hot-seat games, Take back undoes the last move.
  - To play without takebacks, untick **Allow takebacks** under **Advanced settings**.
- **Draw offers** work as in over-the-board chess: tick **Offer a draw with my move**, then move. The LLM answers on its next turn, either by accepting or by playing on.
- **When an LLM offers you a draw**, an **Accept draw** / **Decline** banner appears. Making a move also declines.
- **In the move list**, offers are marked `(=)`.
- **LLM-vs-LLM games** never include draw offers.

## Library, leaderboard and resuming

- **Library** (tab next to **Game** and **New game**) lists saved games, newest first. Click one to replay it on the board:
  - **⏮ ◀ ▶ ⏭**, the ← → Home End keys, or a click on any move.
  - A live game keeps running while you replay; **Back to live game** returns to it.
- **Leaderboard** ranks every player in your saved non-demo games:
  - **Elo** starts at 1500 with K = 32, so treat a handful of games as a hint, not a verdict.
  - Wins, draws and losses.
  - **Invalid**: the share of a model's answers that were not a legal move.
  - Average credits per game and seconds per move.
  - The same model at a different reasoning effort is listed separately, e.g. `model (high)`.
  - All humans count as one player, `Human`. Hot-seat games are not rated.
- **Resume game** continues a stopped or interrupted game, for example after topping up credits (402) or fixing a key (401). It is offered on the result banner and in replay. The saved moves are replayed and checked before play continues in the same files.
- **Take back after checkmate or stalemate**: in a game with a human, **Take back** stays available when the board ends the game and reopens it. A resignation or an agreed draw is final.

## Models and costs

- **Model IDs autocomplete** from OpenRouter's public model list. The line under each field shows price per million tokens, context size, and whether the model supports reasoning. The reasoning-effort menu offers only the levels that model supports.
- **A mistyped model ID is caught before the game starts**, with suggestions such as `anthropic/claude-sonnet-4.6`. Suffixes such as `:nitro` and `:free` are accepted. If you know an ID is right but it is not listed yet, choose **Start anyway**. If the model list cannot be loaded, nothing is blocked.
- **Each LLM's player card shows tokens and cost (OpenRouter credits) as the game goes.** Failed attempts are included, because they are billed too. The JSON log stores per-side totals under `usage_totals`.
- **OpenRouter errors are explained:**
  - A bad key (401), missing credits (402), a blocked request (403) or an unknown model (404) ends the game with a clear message.
  - Rate limits and provider outages (408/429/502/503) are retried within the turn deadline. Retries wait the time OpenRouter asks for (`Retry-After`).

## Settings

Under **Advanced settings**:

- **Seconds per LLM turn**: default 120. Retries share one deadline.
- **Seconds per human turn**: default 0 (untimed). If you set a limit and run out of time, you lose that game.
- **Tokens per request**: default 8,192. Reasoning usually counts against this budget. If it runs out, the request log says how many tokens went to reasoning.
- **Prompt style**:
  - **Rich** (the default in the app) adds a board diagram, the game so far in numbered PGN, and the last move.
  - **Classic** is the exact prompt from v1.0–v1.3, for comparing against older games.
  - The API default stays `classic`, and every log records which style was used.
- **Start position (FEN)**: start from any legal position. The PGN gets `SetUp`/`FEN` headers, and move numbers continue from that position.
- **Move cap**: default 0 (no cap).

## Files and options

- **Logs**: PGN and JSON files are saved to `chess_games/` after every move.
  - In the JSON: human moves are marked `"player": "human"` and draw offers `"offer_draw": true`. Taken-back moves are kept under `takebacks`. The request log has each attempt's usage and `kind` (ok, invalid, api, timeout, discarded). `end_kind` records how the game ended.
  - In the PGN: `WhitePlayer`/`BlackPlayer` tags and a `Takebacks` count.
- **Theme**: the app follows your system's light or dark setting.
- **Command-line options**:
  - `--demo`: random legal moves without API calls.
  - `--port 8766`: use another port.
- **Stopping and updating**: **Ctrl+C** stops the server. Refreshing the browser does not load an updated file; restart the server.

## Development

```sh
python -m unittest -v test_llm_chess
```

The tests use only the standard library and `chess`, and make no network calls. CI runs them on Python 3.10 and 3.13. Version plans and their critiques are in [`docs/superpowers/plans/`](docs/superpowers/plans/).
