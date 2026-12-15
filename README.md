# LLM Chess Arena 1v1

Play chess between two LLMs (OpenRouter, or your Claude / ChatGPT subscription through the Claude Code and Codex CLIs), play against one yourself, or run a knockout tournament. The app shows a live board, player cards with clocks and live cost, the move list, and a log of every LLM request. It is one Python file and needs Python 3.10+.

```sh
python -m pip install chess
python llm_chess.py
```

Open http://127.0.0.1:8765, pick a quick setup (**Play White vs LLM**, **Play Black vs LLM**, **LLM vs LLM** or **Two players**) or choose each side yourself, then click **Start game**. API usage costs OpenRouter credits; the key stays in server memory.

Prefer a native Linux window? [`native/`](native/README.md) has a desktop port built with GPUI that shares this app's saved games.

## Players

Each side is **LLM** (an OpenRouter model ID and a reasoning effort) or **Human**. **Swap sides** exchanges them.

- **LLM vs LLM**: the models play automatically until there is a result.
- **Human vs LLM**: drag a piece, or click it and then a highlighted square. Dots mark quiet moves, rings mark captures, and **Esc** cancels. You can also type a move in SAN (`Nf3`, `O-O`, `e8=Q`) or UCI (`g1f3`, `e7e8q`). When a pawn promotes, a picker opens over the board. The board is drawn from your side, and **Resign** is available at any time.
- **Human vs human**: two people share the board (hot-seat). No API key is needed. **Resign** applies to the side to move.

After a game, **Rematch** replays the same setup, **Rematch, swap colours** switches sides, and **New setup** reopens the form with the last game's settings.

No key or credits? Run `python llm_chess.py --demo` and play against a random legal mover.

### Takebacks and draw offers

- **Take back** (under the board) undoes your last move. If the LLM has already replied, its reply is undone too.
  - If the LLM is still thinking, its request is cancelled and any late reply is thrown away. OpenRouter may still bill a request that was already sent.
  - In hot-seat games, Take back undoes the last move.
  - To play without takebacks, untick **Allow takebacks** under **Advanced settings**.
- **Draw offers** work as in over-the-board chess: tick **Offer draw** next to the move box, then move. The LLM answers on its next turn, either by accepting or by playing on.
- **When an LLM offers you a draw**, an **Accept draw** / **Decline** banner appears. Making a move also declines.
- **In the move list**, offers are marked `(=)`.
- **LLM-vs-LLM games** never include draw offers.

## Watching them think: reasoning and the evaluation bar

- **Reasoning panel** (beside the board, above the moves; under the board on phones):
  - **Live:** shows what the model to move is thinking, as it thinks.
  - **After a move:** click any move in the list to read the reasoning behind it.
  - **On/off:** turn the panel on or off with the **Reasoning** toggle above the board.
  - **Streaming:** live streaming is on by default for OpenRouter models (**Advanced settings → Stream reasoning live**). With it off, the reasoning still appears once the move arrives.
  - **Saving costs:** when streaming, Stop and Take back close the connection, which stops billing on providers that support it.
  - **Not every model shares its reasoning:** many keep it hidden, and the panel says so. Reasoning models and a set reasoning effort give the best results.
- **Evaluation bar** (beside the board, like chess.com):
  - **What it shows:** Stockfish's view of who is winning, with the score at the winning end (`+1.2`, `M3`).
  - **Requires Stockfish:** install it (`brew install stockfish`, `sudo apt install stockfish`, or a download from stockfishchess.org). The app finds it on `PATH`, in `/usr/games`, `/opt/homebrew/bin` and `/usr/local/bin`. Otherwise pass `--stockfish PATH`, or `--no-engine` to turn it off.
  - **When it is visible:** shown by default for LLM-vs-LLM games and replays. Hidden by default when you are playing, because it would be engine help; the **Eval bar** toggle turns it on.
  - **Saved with the game:** each position's evaluation is stored on its move in the JSON log.

## Subscriptions instead of API keys: Claude Code and Codex

You can use your Claude or ChatGPT subscription instead of OpenRouter credits:

| Model ID | Runs through | Example |
|---|---|---|
| `claude-cli/<model>` | `claude -p` (Claude Code, logged in with your Claude subscription) | `claude-cli/sonnet`, `claude-cli/opus`, `claude-cli/default` |
| `codex-cli/<model>` | `codex exec` (Codex CLI, logged in with your ChatGPT subscription) | `codex-cli/gpt-5-codex`, `codex-cli/default` |

- **Where they work:** these IDs work anywhere a model ID does, including games, tournaments, the leaderboard and reasoning.
- **No API key or credits:** sides that use them need no OpenRouter key and no credits.
- **Reasoning effort:** it is passed through (`--effort` for Claude, `model_reasoning_effort` for Codex).
- **Setup:** install and log in to the CLIs first (`claude`, then `/login`; `codex login`). When they are on `PATH` (or set with `--claude-cli PATH` / `--codex-cli PATH`), their models appear in autocomplete.
- **How they run:** each request runs in an empty temporary folder, with your OpenRouter key removed from the environment.
  - `claude -p` runs with all tools disabled.
  - `codex exec` runs in its read-only sandbox with approvals off, and is told not to run commands. Codex has no switch to turn tools off.
- **Limits:** subscription usage limits apply. If a limit stops a game, it is interrupted with the CLI's message, and you can resume it later.

## Local models (Ollama, LM Studio, llama.cpp)

- **Model IDs**: `local/<model>` runs on an OpenAI-compatible server on your computer. The default is Ollama at `http://localhost:11434/v1`.
- **Other servers**: change the address with `--local-url` or `$LOCAL_LLM_URL`, e.g. `--local-url http://localhost:1234/v1` for LM Studio. If your server needs a key, set `$LOCAL_LLM_API_KEY`.
- **Autocomplete**: when the server is running, its models appear there.
- **Cost**: local models need no OpenRouter key and no credits.
- **Reasoning**: thinking models that wrap their reasoning in `<think>…</think>` have it shown in the reasoning panel, live while streaming.

## Knockout tournaments

The **Tournament** tab runs a single-elimination bracket of 2–16 LLMs until one champion is left.

- **Seeding:** seeds follow the list order (**Shuffle seeds** randomizes them). When the number of entrants isn't a power of two, the top seeds get byes.
- **Match format:** each match is **1 game**, or **2 games with colours swapped**. A tied match is decided by one **Armageddon** game, where a draw counts as a win for Black and the lower seed plays Black. A game that reaches the move cap (default 150) counts as a draw.
- **Where it plays:** games run one at a time on the main board, with reasoning and the eval bar. Click a game in the bracket to replay it.
- **Pausing and continuing:**
  - **Pause after this game** stops after the current game.
  - If a game is interrupted (credits, key, network), the tournament pauses with the reason, and **Continue** resumes that same game.
  - Tournaments are saved under `chess_games/tournaments/` and come back paused after a restart.
- **Leaderboard:** tournament games count towards it like any other game.

## Game review

- **Running a review**: **Review with Stockfish**, under the move list or in a replay, reviews the game quickly. Each move gets a mark: `?!` inaccuracy, `?` mistake or `??` blunder. Each side gets an accuracy percentage and an average centipawn loss.
- **How marks are decided**: by how much the mover's chance of winning dropped, using lichess's method. A drop of 10 points is an inaccuracy, 20 a mistake and 30 a blunder.
- **Speed**: live games already store an evaluation for each position, so their review is instant. Older games are evaluated on demand.
- **Requirement**: Stockfish must be installed.

## Library, leaderboard and resuming

- **Replay step by step**: the button under the move list opens the current or just-finished game at its first position. **Library** lists all saved games, newest first; click one to replay it on the board:
  - **⏮ ◀ ▶ ⏭**, the ← → Home End keys, or a click on any move.
  - **Autoplay** (0.5–2 s per move; Space plays and pauses).
  - Each step shows that move's reasoning and evaluation. While a replay is open it takes the place of the library lists. Its back button says where it returns (game, bracket or library), and **Close replay** does the same.
  - A live game keeps running while you replay; **Back to live game** returns to it.
- **Leaderboard** ranks every player in your saved non-demo games:
  - **Elo** starts at 1500 with K = 32, so treat a handful of games as a hint, not a verdict.
  - Wins, draws and losses.
  - **Invalid**: the share of a model's answers that were not a legal move.
  - Average credits per game and seconds per move.
  - **Accuracy** and **?? per game** come from the stored Stockfish evaluations.
  - **Filters** narrow the table by prompt style, backend (OpenRouter, Claude CLI, Codex CLI, local) or tournament.
  - Games played with *Legal moves only* are rated as a separate player (`model · legal-only`), because their invalid-reply rate means something different.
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

- **Time control**: *Limit per move* (the default) or a *Game clock with increment*, e.g. 5 minutes + 3 seconds per side.
  - **With a game clock**: each side's remaining time is its deadline, for LLMs and humans alike, and the increment is added after every move. Both clocks show on the player cards, and running out loses. Takebacks do not refund time.
- **Seconds per LLM turn**: default 120. Retries share one deadline.
- **Seconds per human turn**: default 0 (untimed). If you set a limit and run out of time, you lose that game.
- **Tokens per request**: default 8,192. Reasoning usually counts against this budget. If it runs out, the request log says how many tokens went to reasoning.
- **Prompt style**:
  - **Rich** (the default in the app) adds a board diagram, the game so far in numbered PGN, and the last move.
  - **Classic** is the exact prompt from v1.0–v1.3, for comparing against older games.
  - The API default stays `classic`, and every log records which style was used.
- **Legal moves only**: for OpenRouter models that support structured outputs, the reply is limited to a legal move. The model hint says which models support it, and other models are unaffected.
- **Start position (FEN)**: start from any legal position. The PGN gets `SetUp`/`FEN` headers, and move numbers continue from that position.
- **Move cap**: default 0 (no cap).

## Files and options

- **Logs**: PGN and JSON files are saved to `chess_games/` after every move.
  - In the JSON: human moves are marked `"player": "human"` and draw offers `"offer_draw": true`. Taken-back moves are kept under `takebacks`. The request log has each attempt's usage and `kind` (ok, invalid, api, timeout, discarded). `end_kind` records how the game ended.
  - In the PGN: `WhitePlayer`/`BlackPlayer` tags and a `Takebacks` count.
- **Theme**: the button at the top right switches between System, Light and Dark. The choice is remembered in this browser.
- **Phones**: the tabs move to a bar at the bottom of the screen, and the board fills the width.
- **Command-line options**:
  - `--demo`: random legal moves without API calls.
  - `--port 8766`: use another port.
- **Stopping and updating**: **Ctrl+C** stops the server. Refreshing the browser does not load an updated file; restart the server.

## Development

```sh
python -m unittest -v test_llm_chess
```

The tests use only the standard library and `chess`, and make no network calls. CI runs them on Python 3.10 and 3.13. Version plans and their critiques are in [`docs/superpowers/plans/`](docs/superpowers/plans/).
