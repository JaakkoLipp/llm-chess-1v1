# LLM Chess for Linux

A native desktop port of `llm_chess.py`, built with [GPUI](https://gpui.rs). LLM vs LLM, human vs LLM or two players on one board, with each LLM's reasoning shown live. Games are saved to `chess_games/` in the current folder, in the same format as the Python app, so both share one library and leaderboard.

```sh
cd native
cargo run --release              # add `-- --demo` to play random legal moves without API calls
```

Building needs the latest stable Rust (`rustup update stable`), a C compiler, CMake and the font and X11 libraries. Running needs a Vulkan driver. On Debian and Ubuntu:

```sh
sudo apt install cmake libfontconfig-dev libfreetype-dev libxcb1-dev libxkbcommon-dev libxkbcommon-x11-dev mesa-vulkan-drivers
```

## Players

Each side is **Human** or **LLM**. An LLM's model ID picks its backend:

| Model ID | Runs through |
|---|---|
| `provider/model`, such as `openai/gpt-5` | OpenRouter (key in the app, or `$OPENROUTER_API_KEY`) |
| `claude-cli/<model>`, `claude-cli/default` | `claude -p`, logged in with a Claude subscription |
| `codex-cli/<model>`, `codex-cli/default` | `codex exec`, logged in with a ChatGPT subscription |
| `local/<model>` | An OpenAI-compatible server at `$LOCAL_LLM_URL` (default: Ollama at `http://localhost:11434/v1`; key in `$LOCAL_LLM_API_KEY`) |

**Reasoning effort** cycles through the levels when clicked. An LLM gets three attempts and 120 seconds per move; three invalid replies or running out of time loses. Human moves are untimed.

## Playing

- **Moving**: click a piece, then a highlighted square. Promotions open a picker.
- **During a game**: **Offer a draw with my move**, **Accept** or **Decline** an LLM's offer, **Take back**, **Resign** and **Stop**. After checkmate or stalemate, **Take back** reopens the game.
- **Moves and reasoning**: click a move, or use « ‹ › », to see that position and the reasoning behind it.
- **Evaluation bar**: shown when Stockfish is on `PATH`, in `/usr/games` or at `$STOCKFISH_PATH`. It starts hidden in games with a human, because it would be engine help.
- **Games**: saved games, newest first. Click one to replay it. Stopped or interrupted games can be resumed, for example after adding OpenRouter credits.
- **Leaderboard**: Elo (start 1500, K = 32), results, invalid-reply rate and cost per game, from non-demo games.

Not ported: tournaments, Stockfish game review, game clocks, legal-moves-only replies, custom start positions, model ID autocomplete and the classic prompt style.

## Development

```sh
cargo test
```
