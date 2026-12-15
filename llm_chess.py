#!/usr/bin/env python3
"""One-file local chess arena: LLM vs LLM, human vs LLM, or human vs human. Python 3.10+.

Install:  python -m pip install chess
Run:      python llm_chess.py
Demo:     python llm_chess.py --demo

For LLM players enter an OpenRouter key in the local UI, or set OPENROUTER_API_KEY.
Open http://127.0.0.1:8765. Players and model IDs are chosen in the browser.
Human players move by clicking the board or typing SAN/UCI (Nf3, e7e8q); human
turns are untimed unless "Seconds / human turn" is set. A human may resign,
take back moves (unless disabled), and offer a draw with a move. An LLM facing a
human may offer or accept draws; LLM-vs-LLM prompts never mention draw offers.
Model IDs are checked against OpenRouter's public model list before a game, each
LLM's tokens and cost (credits) are shown live, and the "rich" prompt style adds a
board diagram and numbered PGN ("classic" keeps the v1.0-v1.3 prompt). Games can
start from any legal FEN position. The Library tab replays saved games and ranks
players (Elo, invalid-reply rate, cost); stopped or interrupted games can be
resumed, and a takeback can undo a checkmate or stalemate in games with a human.
v1.6: each LLM's reasoning is shown (live with streaming) and saved per move; a
Stockfish evaluation bar appears when Stockfish is installed (--stockfish PATH);
knockout tournaments crown a champion; model IDs claude-cli/<model> and
codex-cli/<model> run through your logged-in `claude -p` / `codex exec`
subscriptions instead of OpenRouter.
v1.7: Stockfish game review (?!/?/?? marks and accuracy), legal-move-only
answers via OpenRouter structured outputs, local/<model> IDs for Ollama or any
OpenAI-compatible server (--local-url), whole-game clocks with increment, and
leaderboard filters with accuracy columns.
v1.8: redesigned UI in the same chess-green colours: drag-and-drop moves, coordinates
inside the board, reasoning beside the board, a System/Light/Dark theme switch, and
a bottom tab bar on phones.
PGN and JSON records are saved after every move in ./chess_games (configurable).
Keys entered in the UI are kept in server memory only, never in game files.
The app binds only to the local machine.

Rules for LLM turns: three attempts per turn, all sharing one monotonic deadline. Illegal
moves forfeit after three attempts; API failures interrupt the match. A deadline
expiry forfeits, except when the opponent has insufficient mating material.
Claimable draws are accepted automatically. The default move cap is 0 (unlimited).
Reaching an optional configured move cap
interrupts the game (it does not manufacture a draw). Stopped/unfinished games
have PGN result '*'. Stop/deadline cancels locally and ignores late responses;
the remote provider may still finish/bill an already submitted request.
"""

import argparse
from collections import OrderedDict
import copy
from datetime import datetime, timezone
import difflib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser

try:
    import chess
    import chess.engine
    import chess.pgn
    import chess.svg
except ImportError:
    raise SystemExit('Missing dependency. Run: python -m pip install chess')


class ApiError(Exception):
    def __init__(self, message, retryable=False, retry_after=None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after  # seconds the provider asked us to wait, if any


class UnknownModel(ValueError):
    """A model ID that the OpenRouter catalog does not list."""


class GameNotFound(ValueError):
    """No saved game has this ID."""


class Cancelled(Exception):
    pass


class TurnAbandoned(Exception):
    """The position changed (takeback) while an LLM request was in flight."""


APP_VERSION = '1.8.0'
REASONING_EFFORTS = ('default', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
PROMPT_STYLES = ('classic', 'rich')
REASONING_LIMIT = 20_000  # characters of reasoning kept per reply
THINKING_TAIL = 12_000    # characters of live reasoning sent with each poll
ENGINE_CANDIDATES = ('/usr/games/stockfish', '/opt/homebrew/bin/stockfish', '/usr/local/bin/stockfish')
# Model IDs with these prefixes run through the user's logged-in CLI (their subscription), not OpenRouter.
CLI_PREFIXES = {'claude-cli/': 'claude', 'codex-cli/': 'codex'}
LOCAL_PREFIX = 'local/'  # OpenAI-compatible local server (Ollama, LM Studio, llama.cpp)
DEFAULT_LOCAL_URL = 'http://localhost:11434/v1'
CLI_NAMES = {'claude': 'Claude Code CLI (claude -p)', 'codex': 'Codex CLI (codex exec)'}
CLI_MODELS = {'claude': ('default', 'sonnet', 'opus', 'haiku'), 'codex': ('default', 'gpt-5-codex', 'gpt-5')}
CLI_SYSTEM_PROMPT = ('You are playing a game of chess through a program. Answer exactly as the user message asks: '
                     'a single JSON object, with no tools and no other text.')
GAME_ID_RE = re.compile(r'\d{8}T\d{6}Z-[0-9a-f]{6}')
ATTEMPT_KINDS = ('ok', 'invalid', 'api', 'timeout', 'discarded')
WHITE_SCORE = {'1-0': 1.0, '0-1': 0.0, '1/2-1/2': 0.5}
BOARD_COLORS = {'square light': '#e9e5d9', 'square dark': '#769085',
                'square light lastmove': '#d9cf7f', 'square dark lastmove': '#b7b463'}
# Final (non-retryable) OpenRouter statuses and what the user should do about them.
OPENROUTER_FINAL = {
    401: 'OpenRouter rejected the API key (401). Enter a valid key.',
    402: 'Not enough OpenRouter credits (402). Add credits, then start a new game.',
    403: 'OpenRouter blocked the request (403: moderation, guardrail or permissions).',
    404: 'Model not found on OpenRouter (404). Check the model ID.',
}
PLAYER_TYPES = ('llm', 'human')
HUMAN_LABEL = 'Human'
SIDES = ('white', 'black')


def provider_error_detail(raw):
    """Return a bounded, redacted provider message, never a raw response dump."""
    try:
        return redact_detail(json.loads(raw).get('error', {}))
    except (ValueError, AttributeError, TypeError):
        return ''


def redact_detail(error):
    """Bounded, redacted text of an OpenRouter {"message": ...} error object."""
    detail = error.get('message', '') if isinstance(error, dict) else ''
    if not isinstance(detail, str):
        return ''
    key = os.environ.get('OPENROUTER_API_KEY', '')
    if key:
        detail = detail.replace(key, '[REDACTED]')
    detail = re.sub(r'sk-[A-Za-z0-9_-]+', '[REDACTED]', detail)
    return ' '.join(detail.split())[:600]


class RequestControl:
    """Best-effort transport cancellation; the game deadline is independent."""
    def __init__(self):
        self.event = threading.Event()
        self.connection = None
        self.lock = threading.Lock()
        self.on_progress = None  # callable(reasoning_so_far, content_so_far) for live display

    def progress(self, reasoning, content):
        if self.on_progress is not None and not self.event.is_set():
            self.on_progress(reasoning, content)

    def attach(self, connection):
        with self.lock:
            if self.event.is_set():
                raise Cancelled()
            self.connection = connection

    def cancel(self):
        self.event.set()
        with self.lock:
            connection = self.connection
        if connection is not None:
            # Closing a socket cannot cancel provider-side computation.
            connection.close()


def board_diagram(board):
    """Plain-text board, White at the bottom; uppercase = White."""
    rows = []
    for rank in range(7, -1, -1):
        cells = [board.piece_at(chess.square(file, rank)) for file in range(8)]
        rows.append(f'{rank + 1} | ' + ' '.join(piece.symbol() if piece else '.' for piece in cells))
    return '\n'.join(rows + ['    ' + '-' * 15, '    a b c d e f g h'])


def draw_lines(situation):
    lines = []
    if situation.get('opponent_human'):
        lines.append('Your opponent is a human. You may offer a draw by adding "offer_draw": true, '
                     'for example {"move":"e2e4","offer_draw":true}.')
    if situation.get('draw_offered'):
        lines.append('Your opponent has offered a draw. To accept, reply only {"draw":"accept"}. '
                     'To decline, reply with your move as usual.')
    return lines


def build_rich_prompt(board, situation):
    color = 'White' if board.turn else 'Black'
    opponent = 'a human player' if situation.get('opponent_human') else 'another AI model'
    lines = [f'You are playing chess as {color} against {opponent}. It is your move.',
             '', 'Board (uppercase = White, lowercase = Black):', board_diagram(board), '',
             f'FEN: {board.fen()}',
             'Game so far (PGN): ' + (board.root().variation_san(board.move_stack) if board.move_stack else 'none yet')]
    if board.move_stack:
        before = board.copy()
        last = before.pop()
        lines.append(f"Last move: {'Black' if board.turn else 'White'} played {before.san(last)}.")
    if board.is_check():
        lines.append('You are in check.')
    lines += [f'Legal moves (UCI): {", ".join(m.uci() for m in board.legal_moves)}', '',
              'Choose the strongest legal move. Reply only with a JSON object such as {"move":"e2e4"}, '
              'using a UCI move from the list (with a promotion letter such as e7e8q when promoting).']
    return '\n'.join(lines)


def build_prompt(board, history, feedback, situation, style='classic'):
    """The move request sent to an LLM.

    situation: {'opponent_human': bool, 'draw_offered': bool}. The 'classic' style
    with both False is exactly the v1.2 prompt, so LLM-vs-LLM games stay comparable.
    'rich' adds a board diagram, numbered PGN history and the last move.
    """
    if style == 'rich':
        prompt = '\n'.join([build_rich_prompt(board, situation)] + draw_lines(situation))
        return prompt + ('\nPrevious attempt failed: ' + feedback if feedback else '')
    color = 'White' if board.turn else 'Black'
    prompt = (
        f'You are playing {color}. Choose the strongest legal chess move.\n'
        f'FEN: {board.fen()}\n'
        f'Moves played (SAN): {" ".join(history) or "None"}\n'
        f'Legal moves (UCI): {", ".join(m.uci() for m in board.legal_moves)}\n'
        'Reply only with a JSON object such as {"move":"e2e4"}. '
        'Use a legal UCI move, including a promotion suffix when required.'
    )
    if situation.get('opponent_human'):
        prompt += ('\nYour opponent is a human. You may offer a draw by adding "offer_draw": true, '
                   'for example {"move":"e2e4","offer_draw":true}.')
    if situation.get('draw_offered'):
        prompt += ('\nYour opponent has offered a draw. To accept, reply only {"draw":"accept"}. '
                   'To decline, reply with your move as usual.')
    if feedback:
        prompt += '\nPrevious attempt failed: ' + feedback
    return prompt


def parse_retry_after(value):
    """Seconds from a Retry-After header (numeric form only), capped at 60."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return min(60.0, seconds) if math.isfinite(seconds) and seconds >= 0 else None


def reasoning_text(holder, joiner):
    """Readable reasoning from a message or delta: the `reasoning` string, else readable
    `reasoning_details` items (text/summary; encrypted items are skipped)."""
    if not isinstance(holder, dict):
        return ''
    if isinstance(holder.get('reasoning'), str) and holder['reasoning']:
        return holder['reasoning']
    parts = []
    for item in holder.get('reasoning_details') or []:
        if isinstance(item, dict):
            text = item.get('text') if item.get('type') == 'reasoning.text' else (
                item.get('summary') if item.get('type') == 'reasoning.summary' else None)
            if isinstance(text, str) and text:
                parts.append(text)
    return joiner.join(parts)


def clip_reasoning(text):
    """Keep the end of very long reasoning: that is where the model decides."""
    return text if len(text) <= REASONING_LIMIT else '… ' + text[-REASONING_LIMIT:]


def openrouter_result(status, raw, retry_after, model, label='OpenRouter'):
    """Map an OpenRouter (or OpenAI-compatible) HTTP response to a provider result, or raise ApiError."""
    if status != 200:
        detail = provider_error_detail(raw)
        retryable = status in (408, 429) or status >= 500
        final = OPENROUTER_FINAL if label == 'OpenRouter' else {}
        message = final.get(status, f'{label} HTTP {status}')
        joiner = ' Details: ' if message.endswith('.') else ': '
        raise ApiError(message + (joiner + detail if detail else ''), retryable,
                       retry_after if retryable else None)
    data = json.loads(raw)
    if data.get('error'):
        detail = redact_detail(data['error'])
        raise ApiError('OpenRouter returned an error' + (': ' + detail if detail else '.'), True)
    try:
        choice = data['choices'][0]
        if choice.get('error'):
            # Documented: a provider can fail mid-generation and still answer HTTP 200.
            detail = redact_detail(choice['error'])
            raise ApiError('The model failed mid-generation' + (': ' + detail if detail else '.'), True)
        content = choice['message']['content']
        reasoning = reasoning_text(choice['message'], '\n\n')
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ApiError('OpenRouter returned no completion.', True)
    return {'content': content or '', 'reasoning': clip_reasoning(reasoning), 'usage': data.get('usage') or {},
            'finish_reason': choice.get('finish_reason'),
            'model': data.get('model', model), 'id': data.get('id')}


def openrouter_connection(timeout):
    return http.client.HTTPSConnection('openrouter.ai', timeout=timeout)


def read_stream(response, control, model):
    """Collect an OpenRouter SSE stream (stream: true) into a provider result.

    Ignores `:` keep-alive comments, stops at `data: [DONE]`, raises a retryable ApiError
    for a mid-stream error, and reports live reasoning through control.progress().
    """
    content, reasoning = [], []
    usage, finish, gen_id, served = {}, None, None, model
    received, last_report = 0, 0.0
    while True:
        line = response.readline(1_000_001)
        if not line:
            break
        received += len(line)
        if received > 4_000_000:
            raise ApiError('Provider stream exceeded 4 MB.')
        line = line.strip()
        if not line.startswith(b'data:'):
            continue  # blank separators and ": OPENROUTER PROCESSING" comments
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        chunk = json.loads(data)
        if chunk.get('error'):
            detail = redact_detail(chunk['error'])
            raise ApiError('The model failed mid-generation' + (': ' + detail if detail else '.'), True)
        usage = chunk.get('usage') or usage
        gen_id, served = chunk.get('id') or gen_id, chunk.get('model') or served
        for choice in chunk.get('choices') or []:
            if not isinstance(choice, dict):
                continue
            if choice.get('error'):
                detail = redact_detail(choice['error'])
                raise ApiError('The model failed mid-generation' + (': ' + detail if detail else '.'), True)
            delta = choice.get('delta') or {}
            if isinstance(delta.get('content'), str):
                content.append(delta['content'])
            piece = reasoning_text(delta, '')
            if piece:
                reasoning.append(piece)
            finish = choice.get('finish_reason') or finish
        live = ''.join(reasoning) or think_text(''.join(content))[0]
        if live and time.monotonic() - last_report >= .2:
            last_report = time.monotonic()
            control.progress(live, ''.join(content))
    live = ''.join(reasoning) or think_text(''.join(content))[0]
    if live:
        control.progress(live, ''.join(content))
    return {'content': ''.join(content), 'reasoning': clip_reasoning(''.join(reasoning)), 'usage': usage,
            'finish_reason': finish, 'model': served, 'id': gen_id}


def think_text(content):
    """(reasoning, answer) split of content that starts with a <think>…</think> block (local models)."""
    stripped = content.lstrip()
    if not stripped.startswith('<think>'):
        return '', content
    inner, closed, rest = stripped[len('<think>'):].partition('</think>')
    return inner.strip(), rest.strip() if closed else ''


def move_schema(board, situation):
    """Strict JSON schema whose `move` can only be a legal UCI move (OpenRouter structured outputs)."""
    properties = {'move': {'type': 'string', 'enum': sorted(m.uci() for m in board.legal_moves)}}
    if situation.get('opponent_human'):
        properties['offer_draw'] = {'type': 'boolean'}
    if situation.get('draw_offered'):
        properties['draw'] = {'type': 'string', 'enum': ['accept', 'decline']}
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def chat_completion(config, board, history, feedback, remaining, control, situation,
                    connect, path, headers, model, label, extra=None):
    """One move over an OpenAI-style /chat/completions endpoint (OpenRouter or a local server)."""
    prompt = build_prompt(board, history, feedback, situation, config.get('prompt_style', 'classic'))
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
               'max_tokens': config['max_tokens'], 'stream': bool(config.get('stream_reasoning'))}
    payload.update(extra or {})
    connection = connect(max(.05, remaining))
    control.attach(connection)
    try:
        connection.request('POST', path, json.dumps(payload), dict(headers, **{'Content-Type': 'application/json'}))
        response = connection.getresponse()
        if payload['stream'] and response.status == 200:
            result = read_stream(response, control, model)
        else:
            raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ApiError('Provider response exceeded 2 MB.')
            result = openrouter_result(response.status, raw, parse_retry_after(response.getheader('Retry-After')),
                                       model, label)
    except ConnectionRefusedError as exc:
        raise ApiError(f'{label}: nothing is listening at that address. Is the server running?', True) from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ApiError(f'{label}: transport/response error ({type(exc).__name__})', True) from exc
    finally:
        connection.close()
    thought, answer = think_text(result['content'])
    if thought and not result.get('reasoning'):
        result['content'], result['reasoning'] = answer, clip_reasoning(thought)
    return result


def openrouter(config, board, history, feedback, remaining, control, situation):
    side = 'white' if board.turn else 'black'
    extra = {}
    effort = config.get(side + '_reasoning', 'default')
    if effort != 'default':
        extra['reasoning'] = {'effort': effort}
    if config.get(side + '_structured'):
        extra['response_format'] = {'type': 'json_schema', 'json_schema': {
            'name': 'chess_move', 'strict': True, 'schema': move_schema(board, situation)}}
        extra['provider'] = {'require_parameters': True}  # only route to endpoints that honour the schema
    return chat_completion(config, board, history, feedback, remaining, control, situation,
                           openrouter_connection, '/api/v1/chat/completions',
                           {'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY'], 'X-Title': 'Local LLM Chess'},
                           config[side], 'OpenRouter', extra)


def local_endpoint(url):
    """(connect, chat path, models path) for an OpenAI-compatible base URL such as http://localhost:11434/v1."""
    parsed = urlparse(url or '')
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('The local model URL must look like http://localhost:11434/v1.')
    kind = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection
    base = parsed.path.rstrip('/')
    return (lambda timeout: kind(parsed.hostname, parsed.port, timeout=timeout)), base + '/chat/completions', base + '/models'


def local_model(url, api_key, config, board, history, feedback, remaining, control, situation):
    side = 'white' if board.turn else 'black'
    connect, chat_path, _ = local_endpoint(url)
    effort = config.get(side + '_reasoning', 'default')
    extra = {'reasoning_effort': effort} if effort not in ('default', 'none') else {}
    headers = {'Authorization': 'Bearer ' + api_key} if api_key else {}
    return chat_completion(config, board, history, feedback, remaining, control, situation, connect, chat_path,
                           headers, config[side][len(LOCAL_PREFIX):], 'Local model server', extra)


def backend_of(model):
    """'claude-cli' / 'codex-cli' / 'local' / 'openrouter' for an LLM model ID."""
    kind = cli_kind(model)
    if kind:
        return kind + '-cli'
    return 'local' if isinstance(model, str) and model.startswith(LOCAL_PREFIX) else 'openrouter'


def cli_kind(model):
    """'claude' / 'codex' for CLI-routed model IDs, else None (OpenRouter)."""
    for prefix, kind in CLI_PREFIXES.items():
        if isinstance(model, str) and model.startswith(prefix):
            return kind
    return None


def find_cli(name, explicit=None):
    """A CLI on PATH (or an explicit path), also checking common user install folders."""
    home = Path.home()
    options = (explicit,) if explicit else (shutil.which(name), str(home / '.local' / 'bin' / name),
                                            str(home / '.claude' / 'local' / name), f'/opt/homebrew/bin/{name}',
                                            f'/usr/local/bin/{name}')
    for path in options:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


class ProcessCloser:
    """Lets RequestControl.cancel() kill a CLI subprocess like it closes an HTTP connection."""
    def __init__(self, process):
        self.process = process

    def close(self):
        if self.process.poll() is None:
            self.process.kill()


def run_cli(args, prompt, control, on_event):
    """Run a CLI with the prompt on stdin in an empty temp folder; feed each JSON stdout line to on_event.

    Returns (exit code, stderr tail). Cancellation (deadline, stop, takeback) kills the process.
    """
    env = {key: value for key, value in os.environ.items() if key != 'OPENROUTER_API_KEY'}
    workdir = tempfile.mkdtemp(prefix='llm-chess-')
    if os.name == 'nt' and args[0].lower().endswith(('.cmd', '.bat')):
        args = ['cmd', '/c'] + args
    try:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   cwd=workdir, env=env)
    except OSError as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        raise ApiError(f'Could not start {Path(args[0]).name}: {type(exc).__name__}.') from exc
    stderr = []
    reader = threading.Thread(target=lambda: stderr.append(process.stderr.read(200_000)), daemon=True)
    reader.start()
    try:
        control.attach(ProcessCloser(process))
        try:
            process.stdin.write(prompt.encode('utf-8'))
            process.stdin.close()
        except OSError:
            pass
        received = 0
        for raw in process.stdout:
            received += len(raw)
            if received > 8_000_000:
                raise ApiError('CLI output exceeded 8 MB.')
            try:
                event = json.loads(raw)
            except ValueError:
                continue  # banners or log lines
            if isinstance(event, dict):
                on_event(event)
        code = process.wait(timeout=10)
        reader.join(2)
        if control.event.is_set():
            raise Cancelled()
        tail = (stderr[0] if stderr else b'').decode('utf-8', 'replace').strip()[-400:]
        return code, redact_detail({'message': tail})
    finally:
        if process.poll() is None:
            process.kill()
        shutil.rmtree(workdir, ignore_errors=True)


def cli_failure(name, code, stderr, detail=''):
    text = detail or stderr or 'no error text'
    return ApiError(f'{CLI_NAMES[name]} failed (exit code {code}): {text}', False)


def claude_cli(path, config, board, history, feedback, remaining, control, situation):
    """One move through `claude -p` (Claude subscription login), streaming its thinking live."""
    side = 'white' if board.turn else 'black'
    model = config[side][len('claude-cli/'):]
    effort = config.get(side + '_reasoning', 'default')
    args = [path, '-p', '--output-format', 'stream-json', '--verbose', '--include-partial-messages',
            '--tools', '', '--strict-mcp-config', '--no-session-persistence', '--system-prompt', CLI_SYSTEM_PROMPT]
    if model and model != 'default':
        args += ['--model', model]
    if effort != 'default':
        args += ['--effort', {'none': 'low', 'minimal': 'low'}.get(effort, effort)]
    live, thinking, texts, result = [], [], [], {}

    def on_event(event):
        kind = event.get('type')
        if kind == 'stream_event':
            delta = (event.get('event') or {}).get('delta') or {}
            if delta.get('type') == 'thinking_delta' and isinstance(delta.get('thinking'), str):
                live.append(delta['thinking'])
                control.progress(''.join(live), '')
        elif kind == 'assistant':
            for block in (event.get('message') or {}).get('content') or []:
                if isinstance(block, dict) and block.get('type') == 'thinking' and isinstance(block.get('thinking'), str):
                    thinking.append(block['thinking'])
                elif isinstance(block, dict) and block.get('type') == 'text' and isinstance(block.get('text'), str):
                    texts.append(block['text'])
        elif kind == 'result':
            result.update(event)

    prompt = build_prompt(board, history, feedback, situation, config.get('prompt_style', 'classic'))
    code, stderr = run_cli(args, prompt, control, on_event)
    if result.get('is_error') or (code and not result):
        detail = str(result.get('result') or '')[:400]
        if any(word in detail.lower() for word in ('overloaded', 'timeout', '529', '500')):
            raise ApiError(f'{CLI_NAMES["claude"]}: {detail}', True)
        raise cli_failure('claude', code, stderr, detail)
    usage = result.get('usage') or {}
    tokens_in = sum(number(usage.get(k)) for k in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
    content = result.get('result') if isinstance(result.get('result'), str) else ''.join(texts)
    return {'content': content or '', 'reasoning': clip_reasoning('\n\n'.join(thinking) or ''.join(live)),
            'usage': {'prompt_tokens': int(tokens_in), 'completion_tokens': int(number(usage.get('output_tokens')))},
            'finish_reason': 'stop', 'model': config[side], 'id': result.get('session_id')}


def codex_cli(path, config, board, history, feedback, remaining, control, situation):
    """One move through `codex exec` (ChatGPT subscription login), streaming reasoning items live."""
    side = 'white' if board.turn else 'black'
    model = config[side][len('codex-cli/'):]
    effort = config.get(side + '_reasoning', 'default')
    args = [path, 'exec', '--json', '--ephemeral', '--skip-git-repo-check', '-s', 'read-only',
            '-c', 'approval_policy="never"', '--color', 'never']
    if model and model != 'default':
        args += ['-m', model]
    if effort != 'default':
        args += ['-c', f'model_reasoning_effort="{"minimal" if effort == "none" else effort}"']
    args.append('-')
    reasoning, messages, usage, failure = {}, [], {}, []

    def on_event(event):
        kind = event.get('type', '')
        item = event.get('item') if isinstance(event.get('item'), dict) else {}
        if kind.startswith('item.') and item.get('type') == 'reasoning':
            text = item.get('text') or item.get('summary')
            if isinstance(text, str):
                reasoning[item.get('id') or len(reasoning)] = text
                control.progress('\n\n'.join(reasoning.values()), '')
        elif kind == 'item.completed' and item.get('type') == 'agent_message' and isinstance(item.get('text'), str):
            messages.append(item['text'])
        elif kind == 'turn.completed' and isinstance(event.get('usage'), dict):
            usage.update(event['usage'])
        elif kind in ('turn.failed', 'error'):
            error = event.get('error') if isinstance(event.get('error'), dict) else {}
            failure.append(str(error.get('message') or event.get('message') or 'unknown error')[:400])

    prompt = (build_prompt(board, history, feedback, situation, config.get('prompt_style', 'classic'))
              + '\nDo not run any commands or use tools; answer from the position above.')
    code, stderr = run_cli(args, prompt, control, on_event)
    if failure or (code and not messages):
        detail = failure[-1] if failure else ''
        if any(word in detail.lower() for word in ('disconnected', 'timeout', 'overloaded')):
            raise ApiError(f'{CLI_NAMES["codex"]}: {detail}', True)
        raise cli_failure('codex', code, stderr, detail)
    reasoning_tokens = number(usage.get('reasoning_output_tokens'))
    tokens = {'prompt_tokens': int(number(usage.get('input_tokens'))),
              'completion_tokens': int(number(usage.get('output_tokens')))}
    if reasoning_tokens:
        tokens['completion_tokens_details'] = {'reasoning_tokens': int(reasoning_tokens)}
    return {'content': messages[-1] if messages else '', 'reasoning': clip_reasoning('\n\n'.join(reasoning.values())),
            'usage': tokens, 'finish_reason': 'stop', 'model': config[side], 'id': None}


class CliRouter:
    """The real provider: claude-cli/* and codex-cli/* go to local CLIs, everything else to OpenRouter."""

    def __init__(self, paths, local_url=None, local_key=None):
        self.paths = dict(paths)
        self.local_url, self.local_key = local_url, local_key
        self.local_cache = None  # (monotonic stamp, models); None until the first fetch

    def available(self, kind):
        return bool(self.paths.get(kind))

    def local_models(self):
        """local/<id> entries from the local server's /models (cached 60 s; empty when unreachable)."""
        if not self.local_url:
            return []
        if self.local_cache and time.monotonic() - self.local_cache[0] < 60:
            return self.local_cache[1]
        listed = []
        try:
            connect, _, models_path = local_endpoint(self.local_url)
            connection = connect(2)
            try:
                connection.request('GET', models_path, headers={'Authorization': 'Bearer ' + self.local_key}
                                   if self.local_key else {})
                response = connection.getresponse()
                data = json.loads(response.read(2_000_000)) if response.status == 200 else {}
            finally:
                connection.close()
            for item in data.get('data') or []:
                if isinstance(item, dict) and isinstance(item.get('id'), str) and item['id']:
                    listed.append({'id': LOCAL_PREFIX + item['id'], 'name': 'Local model · ' + item['id'],
                                   'prompt_per_m': None, 'completion_per_m': None, 'context': None,
                                   'reasoning': True, 'efforts': None, 'local': True})
        except (OSError, ValueError, http.client.HTTPException):
            listed = []
        self.local_cache = (time.monotonic(), listed)
        return listed

    def models(self):
        listed = self.local_models()
        for kind, names in CLI_MODELS.items():
            if self.available(kind):
                for name in names:
                    listed.append({'id': f'{kind}-cli/{name}', 'name': f'{CLI_NAMES[kind]} · {name}',
                                   'prompt_per_m': None, 'completion_per_m': None, 'context': None,
                                   'reasoning': True, 'efforts': ['low', 'medium', 'high', 'xhigh', 'max']
                                   if kind == 'claude' else ['minimal', 'low', 'medium', 'high', 'xhigh'],
                                   'subscription': True})
        return listed

    def __call__(self, config, board, history, feedback, remaining, control, situation):
        kind = cli_kind(config['white'] if board.turn else config['black'])
        if kind == 'claude':
            return claude_cli(self.paths['claude'], config, board, history, feedback, remaining, control, situation)
        if kind == 'codex':
            return codex_cli(self.paths['codex'], config, board, history, feedback, remaining, control, situation)
        if backend_of(config['white'] if board.turn else config['black']) == 'local':
            return local_model(self.local_url, self.local_key, config, board, history, feedback, remaining, control,
                               situation)
        return openrouter(config, board, history, feedback, remaining, control, situation)


def demo_provider(config, board, history, feedback, remaining, control, situation):
    """Random legal mover that 'thinks out loud', so the reasoning view can be tried without a key."""
    moves = list(board.legal_moves)
    candidates = random.sample(moves, min(3, len(moves)))
    lines = [f'{"White" if board.turn else "Black"} to move; {len(moves)} legal moves.',
             'Candidates: ' + ', '.join(board.san(m) for m in candidates) + '.',
             'I am a demo mover, so I will simply pick one at random.']
    thought = ''
    for line in lines:
        if control.event.wait(.4):
            raise Cancelled()
        thought += line + '\n'
        control.progress(thought, '')
    if situation.get('draw_offered') and random.random() < .5:
        reply = {'draw': 'accept'}
    else:
        reply = {'move': random.choice(candidates).uci()}
    return {'content': json.dumps(reply), 'reasoning': thought.strip(), 'usage': {}, 'model': 'demo/random-legal'}


def parse_move(content, board):
    if not isinstance(content, str):
        raise ValueError('Expected a text response containing a move.')
    text = content.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.IGNORECASE).strip()
    try:
        value = json.loads(text)
        candidate = value.get('move') if isinstance(value, dict) else value
    except json.JSONDecodeError:
        # Accept an explicit JSON move surrounded by explanation or code fences.
        # Never guess a move from prose or pick among competing JSON moves.
        candidates = []
        decoder = json.JSONDecoder()
        for match in re.finditer(r'\{', text):
            try:
                value, _ = decoder.raw_decode(text, match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and 'move' in value:
                candidates.append(value['move'])
        if candidates:
            if not all(isinstance(item, str) for item in candidates) or len(set(candidates)) != 1:
                raise ValueError('Response contains conflicting moves. Return exactly one JSON move.')
            candidate = candidates[0]
        else:
            candidate = text
    if isinstance(candidate, str):
        candidate = candidate.strip()
    if not isinstance(candidate, str) or not re.fullmatch(r'[a-h][1-8][a-h][1-8][qrbn]?', candidate):
        raise ValueError('Return only {"move":"e2e4"} with a legal UCI move.')
    move = chess.Move.from_uci(candidate)
    if move not in board.legal_moves:
        raise ValueError(f'{candidate} is illegal in this position; choose from the supplied legal moves.')
    return move


def parse_human_move(text, board):
    """Parse a person's move in SAN (Nf3, e8=Q, O-O) or UCI (g1f3, e7e8q)."""
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 16:
        raise ValueError('Enter a move such as e4, Nf3 or e7e8q.')
    text = text.strip()
    if re.fullmatch(r'[a-h][1-8][a-h][1-8][qrbn]?', text.lower()):
        text = text.lower()
        move = chess.Move.from_uci(text)
        if move in board.legal_moves:
            return move
        if not move.promotion and chess.Move(move.from_square, move.to_square, chess.QUEEN) in board.legal_moves:
            raise ValueError(f'Choose a promotion piece, for example {text}q (q, r, b or n).')
        raise ValueError(f'{text} is illegal in this position.')
    if re.fullmatch(r'0-0(-0)?[+#]?', text):
        text = text.replace('0', 'O')
    try:
        return board.parse_san(text)
    except ValueError:
        bare = text.rstrip('+#')
        if any(m.promotion and board.san(m).split('=')[0] == bare for m in board.legal_moves):
            raise ValueError(f'Choose a promotion piece, for example {bare}=Q.') from None
        raise ValueError(f'{text} is not a legal move in this position. '
                         'Use SAN (Nf3) or UCI (g1f3).') from None


def response_move(response, board):
    content = response.get('content')
    truncated = response.get('finish_reason') in ('length', 'max_tokens')
    try:
        if not isinstance(content, str) or not content.strip():
            raise ValueError('No move text was returned.')
        return parse_move(content, board)
    except ValueError:
        if truncated:
            usage = response.get('usage') or {}
            details = usage.get('completion_tokens_details') or {}
            spent = ''
            if isinstance(usage.get('completion_tokens'), int):
                reasoning = details.get('reasoning_tokens') if isinstance(details, dict) else None
                spent = (f' ({reasoning} of {usage["completion_tokens"]} completion tokens went to reasoning)'
                         if isinstance(reasoning, int) else f' ({usage["completion_tokens"]} completion tokens)')
            raise ApiError('Token limit reached before a complete move was returned' + spent + '. '
                           'Increase Tokens / request or lower reasoning effort.')
        if not isinstance(content, str) or not content.strip():
            raise ApiError('Model returned no move text. Try a larger token budget or lower '
                           'reasoning effort; see finish_reason and usage in request details.')
        raise


def fetch_openrouter_models():
    """GET the public OpenRouter model list (no API key needed)."""
    connection = http.client.HTTPSConnection('openrouter.ai', timeout=10)
    try:
        connection.request('GET', '/api/v1/models', headers={'X-Title': 'Local LLM Chess'})
        response = connection.getresponse()
        raw = response.read(40_000_001)
        if response.status != 200 or len(raw) > 40_000_000:
            raise OSError(f'HTTP {response.status}')
        return json.loads(raw)
    finally:
        connection.close()


def per_million(value):
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return round(price * 1_000_000, 4) if math.isfinite(price) and price >= 0 else None


def parse_catalog(data):
    """{id: info} from the /models payload; tolerant of missing or odd fields."""
    models = {}
    for item in (data.get('data') if isinstance(data, dict) else None) or []:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not item['id'].strip():
            continue
        pricing = item.get('pricing') if isinstance(item.get('pricing'), dict) else {}
        reasoning = item.get('reasoning') if isinstance(item.get('reasoning'), dict) else {}
        params = item.get('supported_parameters') if isinstance(item.get('supported_parameters'), list) else []
        efforts = reasoning.get('supported_efforts')
        efforts = [e for e in efforts if e in REASONING_EFFORTS] if isinstance(efforts, list) else None
        context = item.get('context_length')
        models[item['id']] = {
            'id': item['id'], 'name': str(item.get('name') or item['id'])[:120],
            'prompt_per_m': per_million(pricing.get('prompt')),
            'completion_per_m': per_million(pricing.get('completion')),
            'context': context if isinstance(context, int) else None,
            'reasoning': bool(efforts) or 'reasoning' in params, 'efforts': efforts or None,
            'structured': 'structured_outputs' in params}
    return models


class ModelCatalog:
    """Cached OpenRouter model list: validation, autocomplete and capability hints."""
    TTL, RETRY_AFTER_FAILURE = 3600, 60

    def __init__(self, fetch=fetch_openrouter_models):
        self.fetch = fetch
        self.lock = threading.Lock()
        self.models = None
        self.loaded_at = self.failed_at = None
        self.error = None

    def get(self):
        """(sorted model list or None, error text or None). Never raises."""
        now = time.monotonic()
        with self.lock:
            fresh = self.models is not None and now - self.loaded_at < self.TTL
            failed_recently = self.failed_at is not None and now - self.failed_at < self.RETRY_AFTER_FAILURE
            if fresh or failed_recently:
                return self._listing(), self.error
        try:
            models = parse_catalog(self.fetch())
            if not models:
                raise ValueError('empty model list')
        except Exception as exc:  # network, HTTP, JSON: the catalog is optional
            with self.lock:
                self.failed_at, self.error = time.monotonic(), f'Model list unavailable ({type(exc).__name__}).'
                return self._listing(), self.error
        with self.lock:
            self.models, self.loaded_at, self.failed_at, self.error = models, time.monotonic(), None, None
            return self._listing(), None

    def _listing(self):
        return [self.models[key] for key in sorted(self.models)] if self.models else None

    def supports_structured(self, model_id):
        with self.lock:
            models = self.models or {}
        entry = models.get(model_id) or models.get(model_id.split(':')[0])
        return bool(entry and entry.get('structured'))

    def check(self, model_id, side):
        """Raise UnknownModel if a loaded catalog lacks this ID (or its base before ':')."""
        with self.lock:
            models = self.models
        if not models or model_id in models or model_id.split(':')[0] in models:
            return
        close = difflib.get_close_matches(model_id, list(models), n=3, cutoff=.6)
        raise UnknownModel(f'Unknown {side} model "{model_id}".' + (f' Did you mean: {", ".join(close)}?' if close else '')
                           + ' If the ID is right, choose Start anyway.')


def set_pgn_comment(node, text):
    """python-chess 2 keeps a list of comments per node; 1.x keeps one string."""
    if text and hasattr(node, 'comments'):
        node.comments = [text]
    elif text:
        node.comment = text


def render_board(board, lastmove=None, orientation='white'):
    # No margin: the page draws the coordinates inside the edge squares.
    return chess.svg.board(board, lastmove=lastmove, size=560, colors=BOARD_COLORS, coordinates=False,
                           orientation=chess.BLACK if orientation == 'black' else chess.WHITE,
                           check=board.king(board.turn) if board.is_check() else None)


def read_record(path):
    """A saved game record, structurally validated; GameNotFound or ValueError otherwise."""
    try:
        if path.stat().st_size > 5_000_000:
            raise ValueError('Saved game is too large.')
        record = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise GameNotFound('Game not found.') from None
    except (OSError, ValueError, UnicodeDecodeError):
        raise ValueError('Saved game is unreadable.') from None
    if (not isinstance(record, dict) or record.get('id') != path.stem or not isinstance(record.get('config'), dict)
            or not isinstance(record.get('moves'), list) or not all(isinstance(m, dict) for m in record['moves'])):
        raise ValueError('Saved game is not a valid record.')
    if not isinstance(record.get('attempts'), list):
        record['attempts'] = []
    return record


def attempt_kind(attempt):
    """ok / invalid / api / timeout / discarded, inferring older (pre-1.5) entries from their error text."""
    if attempt.get('kind') in ATTEMPT_KINDS:
        return attempt['kind']
    error = attempt.get('error')
    if not error:
        return 'ok'
    text = str(error)
    if text.startswith(('Discarded', 'Cancelled')):
        return 'discarded'
    if 'deadline' in text:
        return 'timeout'
    if any(word in text for word in ('OpenRouter', 'Transport', 'Token limit', 'no move text',
                                     'mid-generation', 'Provider response')):
        return 'api'
    return 'invalid'


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else 0


def summarize(record):
    """Compact per-game, per-side facts used by the library list and the leaderboard."""
    config, game_id = record['config'], record['id']
    sides = {}
    for side in ('White', 'Black'):
        key = side.lower()
        player = 'human' if config.get(key + '_player') == 'human' else 'llm'
        name = str(config.get(key) or side)[:200]
        effort = config.get(key + '_reasoning', 'default')
        stats = {'player': player, 'name': name, 'moves': 0, 'move_seconds': 0.0, 'cost': 0.0, 'tokens': 0,
                 'key': HUMAN_LABEL if player == 'human' else name + (f' ({effort})' if effort not in (None, 'default') else '')
                 + (' · legal-only' if config.get(key + '_structured') else '')}
        stats.update(dict.fromkeys(ATTEMPT_KINDS, 0))
        for attempt in record['attempts']:
            if isinstance(attempt, dict) and attempt.get('side') == side:
                stats[attempt_kind(attempt)] += 1
                usage = (attempt.get('response') or {}).get('usage') if isinstance(attempt.get('response'), dict) else None
                if isinstance(usage, dict):
                    stats['cost'] += number(usage.get('cost'))
                    stats['tokens'] += number(usage.get('prompt_tokens')) + number(usage.get('completion_tokens'))
        for move in record['moves']:
            if move.get('side') == side:
                stats['moves'] += 1
                stats['move_seconds'] += number(move.get('seconds'))
        stats['cost'] = round(stats['cost'], 8)
        stats['backend'] = 'human' if player == 'human' else backend_of(name)
        sides[side] = stats
    review = review_game(record, lambda fen: None)  # stored evaluations only; no engine while listing
    for side, summary in review['sides'].items():
        sides[side].update({'accuracy': summary['accuracy'], 'blunders': summary['blunders'],
                            'reviewed': summary['moves']})
    return {'id': game_id, 'date': f'{game_id[0:4]}-{game_id[4:6]}-{game_id[6:8]} {game_id[9:11]}:{game_id[11:13]}',
            'demo': bool(record.get('demo')), 'status': str(record.get('status', '')), 'result': str(record.get('result', '*')),
            'reason': str(record.get('reason', ''))[:300], 'end_kind': record.get('end_kind'),
            'moves': len(record['moves']), 'start_fen': config.get('start_fen'), 'sides': sides,
            'prompt_style': config.get('prompt_style') or 'classic', 'event': config.get('event'),
            'constrained': bool(config.get('constrain_moves'))}


class GameLibrary:
    """Saved games in the data directory, with summaries cached by file mtime and size."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.lock = threading.Lock()
        self.cache = {}

    def path_for(self, game_id):
        if not isinstance(game_id, str) or not GAME_ID_RE.fullmatch(game_id):
            raise ValueError('Invalid game ID.')
        return self.directory / f'{game_id}.json'

    def load(self, game_id):
        return read_record(self.path_for(game_id))

    def summaries(self, limit=None):
        try:
            paths = sorted((p for p in self.directory.glob('*.json') if GAME_ID_RE.fullmatch(p.stem)), reverse=True)
        except OSError:
            return []
        found = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                continue
            stamp = (stat.st_mtime_ns, stat.st_size)
            with self.lock:
                cached = self.cache.get(path)
            if cached and cached[0] == stamp:
                summary = cached[1]
            else:
                try:
                    summary = summarize(read_record(path))
                except (ValueError, KeyError, TypeError, AttributeError):
                    summary = None
                with self.lock:
                    self.cache[path] = (stamp, summary)
            if summary:
                found.append(summary)
                if limit and len(found) >= limit:
                    break
        return found


def event_name(game):
    """Tournament name from a game's event label ('Cup · Final · Game 1' -> 'Cup')."""
    return (game.get('event') or '').split(' · ')[0] or None


def leaderboard_options(summaries):
    """Filter values present in the non-demo library."""
    games = [g for g in summaries if not g['demo']]
    return {'styles': sorted({g.get('prompt_style') or 'classic' for g in games}),
            'backends': sorted({s.get('backend') for g in games for s in g['sides'].values()} - {'human', None}),
            'events': sorted({event_name(g) for g in games} - {None})}


def leaderboard(summaries, style=None, backend=None, event=None):
    """Chronological Elo (start 1500, K=32) plus reliability and accuracy metrics, from non-demo games.

    Optional filters keep only games with that prompt style, a side on that backend, or that tournament.
    """
    players = {}
    for game in sorted(summaries, key=lambda g: g['id']):
        white, black = game['sides']['White'], game['sides']['Black']
        if game['demo'] or (white['player'] == 'human' and black['player'] == 'human'):
            continue
        if (style and game.get('prompt_style') != style or event and event_name(game) != event
                or backend and backend not in (white.get('backend'), black.get('backend'))):
            continue
        for side in (white, black):
            entry = players.setdefault(side['key'], {'key': side['key'], 'type': side['player'], 'games': 0, 'rated': 0,
                                                     'wins': 0, 'draws': 0, 'losses': 0, 'elo': 1500.0, 'ok': 0,
                                                     'invalid': 0, 'moves': 0, 'move_seconds': 0.0, 'cost': 0.0,
                                                     'accuracy_sum': 0.0, 'reviewed_games': 0, 'blunders': 0})
            entry['games'] += 1
            for field in ('ok', 'invalid', 'moves', 'move_seconds', 'cost'):
                entry[field] += side[field]
            if side.get('accuracy') is not None:
                entry['accuracy_sum'] += side['accuracy']
                entry['reviewed_games'] += 1
                entry['blunders'] += side.get('blunders', 0)
        score = WHITE_SCORE.get(game['result'])
        if game['status'] != 'finished' or score is None or white['key'] == black['key']:
            continue
        w, b = players[white['key']], players[black['key']]
        delta = 32 * (score - 1 / (1 + 10 ** ((b['elo'] - w['elo']) / 400)))
        w['elo'] += delta
        b['elo'] -= delta
        for entry, points in ((w, score), (b, 1 - score)):
            entry['rated'] += 1
            entry['wins' if points == 1 else 'losses' if points == 0 else 'draws'] += 1
    table = []
    for e in players.values():
        replies = e['ok'] + e['invalid']
        table.append({'key': e['key'], 'type': e['type'], 'games': e['games'], 'rated': e['rated'],
                      'wins': e['wins'], 'draws': e['draws'], 'losses': e['losses'],
                      'score': round(100 * (e['wins'] + e['draws'] / 2) / e['rated'], 1) if e['rated'] else None,
                      'elo': round(e['elo']) if e['rated'] else None,
                      'invalid_rate': round(100 * e['invalid'] / replies, 1) if replies else None,
                      'avg_cost': round(e['cost'] / e['games'], 4) if e['type'] == 'llm' and e['games'] else None,
                      'avg_move_seconds': round(e['move_seconds'] / e['moves'], 1) if e['moves'] else None,
                      'accuracy': round(e['accuracy_sum'] / e['reviewed_games'], 1) if e['reviewed_games'] else None,
                      'blunders_per_game': round(e['blunders'] / e['reviewed_games'], 2) if e['reviewed_games'] else None})
    return sorted(table, key=lambda p: (p['elo'] is None, -(p['elo'] or 0), -p['rated'], p['key']))


def find_stockfish(explicit=None, candidates=ENGINE_CANDIDATES):
    """First executable Stockfish: --stockfish, $STOCKFISH_PATH, PATH, then common install folders."""
    if explicit:
        candidates = ()
        options = (explicit,)
    else:
        options = (os.environ.get('STOCKFISH_PATH'), shutil.which('stockfish'), *candidates)
    for path in options:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def eval_from_score(score):
    """{cp, mate, white_win, label} from a White-POV chess.engine score (lichess win-chance curve)."""
    mate = score.mate()
    if mate is not None:
        winning = mate > 0 or (mate == 0 and score > chess.engine.Cp(0))
        return {'cp': None, 'mate': mate, 'white_win': 100.0 if winning else 0.0,
                'label': ('M' if winning else '-M') + str(abs(mate))}
    cp = score.score()
    white_win = 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)
    pawns = round(cp / 100, 1)
    return {'cp': cp, 'mate': None, 'white_win': round(white_win, 1),
            'label': '0.0' if pawns == 0 else f'{pawns:+.1f}'}


def finished_eval(board):
    """Evaluation of a finished position without asking the engine."""
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None
    if outcome.winner is None:
        return {'cp': 0, 'mate': None, 'white_win': 50.0, 'label': '½-½'}
    return {'cp': None, 'mate': 0, 'white_win': 100.0 if outcome.winner else 0.0, 'label': outcome.result()}


def win_chance(evaluation):
    """White's win chance (0-100) from an evaluation dict with white_win, or cp/mate."""
    if not isinstance(evaluation, dict):
        return None
    if isinstance(evaluation.get('white_win'), (int, float)):
        return float(evaluation['white_win'])
    mate, cp = evaluation.get('mate'), evaluation.get('cp')
    if isinstance(mate, int) and mate != 0:
        return 100.0 if mate > 0 else 0.0
    if isinstance(cp, (int, float)):
        return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)
    return None


def review_game(record, evaluate):
    """Stockfish quick review: per-move marks (?!, ?, ??) and per-side accuracy.

    Uses evaluations stored on the record; evaluate(fen) fills gaps (it may return None).
    Marks follow the mover's win-chance drop: >=10 inaccuracy, >=20 mistake, >=30 blunder.
    """
    config, moves = record.get('config') or {}, record.get('moves') or []
    fens = [config.get('start_fen') or chess.STARTING_FEN] + [m.get('fen') for m in moves]
    stored = [record.get('start_eval')] + [m.get('eval') for m in moves]
    chances, centipawns = [], []
    for fen, known in zip(fens, stored):
        try:
            finished = finished_eval(chess.Board(fen))
        except (TypeError, ValueError):
            finished = None
        evaluation = finished or (known if win_chance(known) is not None else None) or (evaluate(fen) if fen else None)
        chances.append(win_chance(evaluation))
        centipawns.append(evaluation.get('cp') if isinstance(evaluation, dict) else None)
    sides = {side: {'accuracy': None, 'acpl': None, 'inaccuracies': 0, 'mistakes': 0, 'blunders': 0, 'moves': 0}
             for side in ('White', 'Black')}
    accuracies, losses, marked = {'White': [], 'Black': []}, {'White': [], 'Black': []}, []
    for index, move in enumerate(moves):
        side, before, after = move.get('side'), chances[index], chances[index + 1]
        if side not in sides or before is None or after is None:
            marked.append({'ply': index + 1, 'side': side, 'mark': None, 'drop': None})
            continue
        sign = 1 if side == 'White' else -1
        drop = max(0.0, sign * (before - after))
        mark = '??' if drop >= 30 else '?' if drop >= 20 else '?!' if drop >= 10 else ''
        summary = sides[side]
        summary['moves'] += 1
        if mark:
            summary[{'??': 'blunders', '?': 'mistakes', '?!': 'inaccuracies'}[mark]] += 1
        accuracies[side].append(max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * drop) - 3.1669)))
        if centipawns[index] is not None and centipawns[index + 1] is not None:
            losses[side].append(min(1000, max(0, sign * (centipawns[index] - centipawns[index + 1]))))
        marked.append({'ply': index + 1, 'side': side, 'mark': mark, 'drop': round(drop, 1)})
    for side, summary in sides.items():
        if accuracies[side]:
            summary['accuracy'] = round(sum(accuracies[side]) / len(accuracies[side]), 1)
        if losses[side]:
            summary['acpl'] = round(sum(losses[side]) / len(losses[side]))
    return {'moves': marked, 'sides': sides, 'complete': all(c is not None for c in chances),
            'white_win': [None if c is None else round(c, 1) for c in chances]}


class EvalService:
    """One Stockfish process: background evaluation of the latest position plus on-demand lookups."""
    THINK_SECONDS, CACHE_SIZE = .3, 5000

    def __init__(self, path=None, factory=None, think=THINK_SECONDS):
        self.factory = factory or (lambda: chess.engine.SimpleEngine.popen_uci(path))
        self.think = think
        self.engine = self.name = self.error = None
        self.engine_lock = threading.Lock()
        self.cache, self.cache_lock = OrderedDict(), threading.Lock()
        self.wake = threading.Condition()
        self.wanted = self.thread = None
        self.listener = None  # callable(fen, result) after a background evaluation

    def info(self):
        return {'available': self.error is None, 'name': self.name, 'error': self.error}

    def cached(self, fen):
        with self.cache_lock:
            return self.cache.get(fen)

    def request(self, fen):
        """Evaluate fen in the background (latest request wins); never blocks on the engine."""
        if self.error or self.cached(fen):
            return
        with self.wake:
            self.wanted = fen
            if self.thread is None:
                self.thread = threading.Thread(target=self._loop, daemon=True)
                self.thread.start()
            self.wake.notify()

    def _loop(self):
        while True:
            with self.wake:
                while self.wanted is None:
                    self.wake.wait()
                fen, self.wanted = self.wanted, None
            result = self.evaluate(fen)
            listener = self.listener
            if result and listener:
                listener(fen, result)

    def evaluate(self, fen, think=None):
        """Cached or fresh evaluation; None if the position or the engine is unusable."""
        hit = self.cached(fen)
        if hit:
            return hit
        try:
            board = chess.Board(fen)
        except ValueError:
            return None
        result = finished_eval(board)
        if result is None:
            if self.error:
                return None
            with self.engine_lock:
                result = self._analyse(board, think)
            if result is None:
                return None
        with self.cache_lock:
            self.cache[fen] = result
            while len(self.cache) > self.CACHE_SIZE:
                self.cache.popitem(last=False)
        return result

    def _analyse(self, board, think=None):
        for attempt in (1, 2):  # one restart after a crash, then give up
            try:
                if self.engine is None:
                    self.engine = self.factory()
                    configure = getattr(self.engine, 'configure', None)
                    if configure:
                        try:
                            configure({'Threads': 1, 'Hash': 64})
                        except (chess.engine.EngineError, AttributeError, TypeError):
                            pass
                    self.name = (getattr(self.engine, 'id', None) or {}).get('name') or 'UCI engine'
                info = self.engine.analyse(board, chess.engine.Limit(time=think or self.think))
                return eval_from_score(info['score'].white())
            except KeyError:
                return None
            except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError, ValueError) as exc:
                self._close_engine()
                if attempt == 2 or isinstance(exc, (FileNotFoundError, PermissionError)):
                    self.error = f'Stockfish unavailable ({type(exc).__name__}).'
                    return None
        return None

    def _close_engine(self):
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                engine.quit()
            except Exception:  # already dead
                pass

    def close(self):
        with self.engine_lock:
            self._close_engine()


def json_objects(content):
    """JSON objects in a reply: the whole text, or objects embedded in prose/fences."""
    if not isinstance(content, str):
        return []
    text = content.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.IGNORECASE).strip()
    try:
        value = json.loads(text)
        return [value] if isinstance(value, dict) else []
    except json.JSONDecodeError:
        pass
    found, decoder = [], json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


def reply_accepts_draw(content):
    return any(isinstance(obj.get('draw'), str) and obj['draw'].strip().lower() == 'accept'
               for obj in json_objects(content))


def reply_offers_draw(content):
    return any(obj.get('offer_draw') is True or str(obj.get('offer_draw')).lower() == 'true'
               for obj in json_objects(content))


def response_reply(response, board, situation):
    """Interpret an LLM reply as (move, accepts_draw, offers_draw); ValueError if invalid.

    Accepting needs a pending offer; offering is only honoured against a human.
    """
    content = response.get('content')
    if situation.get('draw_offered') and reply_accepts_draw(content):
        return None, True, False
    try:
        move = response_move(response, board)
    except ValueError:
        if reply_accepts_draw(content):
            raise ValueError('There is no draw offer to accept. Reply with your move.') from None
        raise
    return move, False, bool(situation.get('opponent_human')) and reply_offers_draw(content)


class Arena:
    def __init__(self, directory, provider=openrouter, demo=False, catalog=None, evaluator=None):
        self.directory = Path(directory)
        self.provider = provider
        self.demo = demo
        self.catalog = catalog or ModelCatalog()
        self.library = GameLibrary(self.directory)
        self.evaluator = evaluator
        if evaluator is not None:
            evaluator.listener = self._on_eval
        self.thinking = None  # live reasoning of the LLM to move: {side, model, ply, text}
        self.start_eval = None  # evaluation of the start position, for game review
        self.clocks = None  # game-clock mode: seconds left per side
        self.tournament = TournamentManager(self)
        self.lock = threading.RLock()
        # Wakes the worker while it waits for a human move, resignation or stop.
        self.turn_changed = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self.worker = None
        self.board = chess.Board()
        self.game_id = None
        self.config = {}
        self.moves = []
        self.attempts = []
        self.status = 'idle'
        self.reason = 'Fresh board. Choose a model or Human for each side to begin.'
        self.result = '*'
        self.end_kind = None  # board / resign / agreement / time / invalid / cap / error / stopped
        self.deadline = None
        self.turn_limit = None
        self.turn_started = None
        self.storage_error = None
        # Bumped on every move and takeback; work started on an older value is stale.
        self.position_serial = 0
        self.turn_cancel = threading.Event()
        self.draw_offer = None  # {'by': 'White'|'Black', 'serial': position_serial after the offer}
        self.takebacks = []

    def set_key(self, value):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError('Stop the match before changing the API key.')
            if not isinstance(value, str):
                raise ValueError('Enter an OpenRouter API key.')
            value = value.strip()
            if not 10 <= len(value) <= 1024 or any(ord(c) < 33 or ord(c) > 126 for c in value):
                raise ValueError('Enter a valid OpenRouter API key.')
            # Process environment only: not persisted, logged, or returned to the client.
            os.environ['OPENROUTER_API_KEY'] = value

    def start(self, values):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError('Wait for the current game to stop before starting another.')
            config, board = self._parse_config(values)
            game_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3)
            self._begin(config, board, game_id)

    def resume(self, game_id=None):
        """Continue a stopped or interrupted game (the current one, or a saved one by ID)."""
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError('Stop the current game before resuming another.')
            if game_id in (None, '') or game_id == self.game_id:
                if not self.game_id:
                    raise ValueError('There is no game to resume.')
                record = copy.deepcopy(self.record())
            else:
                record = self.library.load(game_id)
            if record.get('status') not in ('interrupted', 'stopped'):
                raise ValueError('Only stopped or interrupted games can be resumed.')
            if bool(record.get('demo')) != self.demo:
                raise ValueError('This game was played in ' + ('demo mode' if record.get('demo') else 'OpenRouter mode')
                                 + '. Restart the app in that mode to resume it.')
            config, board = self._parse_config(dict(record['config'], skip_model_check=True))
            try:
                for entry in record['moves']:
                    move = chess.Move.from_uci(entry['uci'])
                    if move not in board.legal_moves:
                        raise ValueError(move)
                    board.push(move)
            except (KeyError, TypeError, ValueError):
                raise ValueError('Saved game is corrupt: its moves do not replay legally.') from None
            takebacks = record.get('takebacks') if isinstance(record.get('takebacks'), list) else []
            self._begin(config, board, record['id'], record['moves'], record['attempts'], takebacks, 'Resumed',
                        record.get('start_eval') if isinstance(record.get('start_eval'), dict) else None,
                        self._saved_clocks(record.get('clocks')))

    @staticmethod
    def _saved_clocks(value):
        if isinstance(value, dict) and all(isinstance(value.get(side), (int, float)) and value[side] >= 0
                                           for side in ('White', 'Black')):
            return {side: float(value[side]) for side in ('White', 'Black')}
        return None

    def _parse_config(self, values):
        """Validated (config, start board) from start-game values; raises ValueError."""
        config = {}
        for side in SIDES:
            player = values.get(side + '_player', 'llm')
            if player not in PLAYER_TYPES:
                raise ValueError(f'Invalid {side} player type.')
            config[side + '_player'] = player
            if player == 'human':
                config[side] = HUMAN_LABEL
                continue
            model = str(values.get(side, '')).strip()
            if not model or len(model) > 200 or any(ord(c) < 32 for c in model):
                raise ValueError(f'Enter a valid {side} model ID.')
            config[side] = model
            effort = values.get(side + '_reasoning', 'default')
            if effort not in REASONING_EFFORTS:
                raise ValueError(f'Invalid reasoning effort for {side}.')
            config[side + '_reasoning'] = effort
        for key, default, low, high in [('turn_seconds', 120, 1, 600),
                                      ('human_seconds', 0, 0, 3600),
                                      ('clock_seconds', 300, 1, 10800),
                                      ('clock_increment', 0, 0, 60),
                                      ('max_moves', 0, 0, 1000),
                                      ('max_tokens', 8192, 64, 32768)]:
            try:
                value = float(values.get(key, default))
            except (ValueError, TypeError):
                raise ValueError(f'Invalid {key}.')
            if not math.isfinite(value) or not low <= value <= high or not value.is_integer():
                raise ValueError(f'{key} must be an integer from {low} to {high}.')
            config[key] = int(value)
        time_control = values.get('time_control', 'move')
        if time_control not in ('move', 'clock'):
            raise ValueError('Invalid time control; use move or clock.')
        config['time_control'] = time_control
        constrain = values.get('constrain_moves', False)
        if not isinstance(constrain, bool):
            raise ValueError('Invalid constrain_moves setting; use true or false.')
        config['constrain_moves'] = constrain
        stream = values.get('stream_reasoning', False)
        if not isinstance(stream, bool):
            raise ValueError('Invalid stream_reasoning setting; use true or false.')
        config['stream_reasoning'] = stream
        event = values.get('event')
        if event is not None:
            if not isinstance(event, str) or len(event) > 120 or any(ord(c) < 32 for c in event):
                raise ValueError('Invalid event name.')
            config['event'] = event
        takebacks = values.get('takebacks', True)
        if not isinstance(takebacks, bool):
            raise ValueError('Invalid takebacks setting; use true or false.')
        config['takebacks'] = takebacks
        style = values.get('prompt_style', 'classic')
        if style not in PROMPT_STYLES:
            raise ValueError('Invalid prompt style; use classic or rich.')
        config['prompt_style'] = style
        board, config['start_fen'] = self._start_board(values.get('start_fen'))
        llm_models = [config[side] for side in SIDES if config[side + '_player'] == 'llm']
        for side in SIDES:  # legal-only replies only where OpenRouter says the model supports them
            config[side + '_structured'] = bool(constrain and config[side + '_player'] == 'llm'
                                                and backend_of(config[side]) == 'openrouter'
                                                and self.catalog.supports_structured(config[side]))
        if isinstance(self.provider, CliRouter) and not self.demo:
            for model in llm_models:
                if backend_of(model) == 'local' and not self.provider.local_url:
                    raise ValueError(f'{model} needs a local model server; start the app with --local-url.')
        if isinstance(self.provider, CliRouter) and not self.demo:
            for model in llm_models:
                kind = cli_kind(model)
                if kind and not self.provider.available(kind):
                    raise ValueError(f'{model} needs the {CLI_NAMES[kind]} installed and logged in on this computer.')
        if not self.demo and values.get('skip_model_check') is not True:
            for side in SIDES:
                if config[side + '_player'] == 'llm' and backend_of(config[side]) == 'openrouter':
                    self.catalog.check(config[side], side)
        needs_key = any(backend_of(model) == 'openrouter' for model in llm_models)
        if (needs_key and not self.demo and (self.provider is openrouter or isinstance(self.provider, CliRouter))
                and not os.environ.get('OPENROUTER_API_KEY', '').strip()):
            raise ValueError('LLM players need an OpenRouter API key. Add it in the New game tab.')
        return config, board

    def _begin(self, config, board, game_id, moves=(), attempts=(), takebacks=(), reason='Game started', start_eval=None,
               clocks=None):
        """Install a validated game and start its worker (caller holds the lock)."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.board = board
        self.config = config
        self.game_id = game_id
        self.moves, self.attempts, self.takebacks = list(moves), list(attempts), list(takebacks)
        self.start_eval = start_eval
        if config.get('time_control') == 'clock':
            self.clocks = clocks or {side: float(config['clock_seconds']) for side in ('White', 'Black')}
        else:
            self.clocks = None
        self.status, self.reason, self.result, self.end_kind = 'running', reason, '*', None
        self.deadline, self.turn_limit, self.storage_error = None, None, None
        self.turn_started = time.monotonic()
        self.position_serial += 1
        self.turn_cancel = threading.Event()
        self.draw_offer = None
        self.thinking = None
        self.stop_event = threading.Event()
        self._evaluate_position()
        self._save()
        if self.storage_error:
            self.status, self.reason = 'interrupted', 'Cannot save game files.'
            raise ValueError(self.reason + ' Check the data directory permissions.')
        self._spawn_worker()

    def _spawn_worker(self):
        self.worker = threading.Thread(target=self._run_guarded, daemon=True)
        self.worker.start()

    @staticmethod
    def _start_board(fen):
        """(board, normalized FEN or None) for an optional custom start position."""
        if fen in (None, ''):
            return chess.Board(), None
        if not isinstance(fen, str) or len(fen) > 100:
            raise ValueError('Start position is not a valid FEN.')
        try:
            board = chess.Board(' '.join(fen.split()))
        except ValueError:
            raise ValueError('Start position is not a valid FEN.') from None
        if not board.is_valid():
            raise ValueError('Start position is not a legal chess position (check kings, pawns and castling rights).')
        if board.is_game_over():
            raise ValueError('Start position is already over (checkmate, stalemate or insufficient material).')
        return board, board.fen()

    def usage_totals(self):
        """Tokens and cost per side over every billed attempt, including invalid replies."""
        totals = {side: {'requests': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
                         'reasoning_tokens': 0, 'cost': 0.0} for side in ('White', 'Black')}
        for attempt in self.attempts:
            usage = (attempt.get('response') or {}).get('usage')
            if attempt.get('side') not in totals or not isinstance(usage, dict) or not usage:
                continue
            total = totals[attempt['side']]
            total['requests'] += 1
            details = usage.get('completion_tokens_details')
            values = {'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'),
                      'reasoning_tokens': details.get('reasoning_tokens') if isinstance(details, dict) else None}
            for key, value in values.items():
                if isinstance(value, int) and value >= 0:
                    total[key] += value
            cost = usage.get('cost')
            if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0:
                total['cost'] = round(total['cost'] + cost, 8)
        return totals

    def stop(self):
        with self.lock:
            self.stop_event.set()
            if self.status == 'running':
                self._finish('stopped', '*', 'Stopped by user', 'stopped')
            self.turn_changed.notify_all()

    def _player(self, side):
        """'llm' or 'human' for 'White'/'Black'/'white'/'black'."""
        return self.config.get(side.lower() + '_player', 'llm')

    def _human_to_move(self):
        return self.status == 'running' and self._player('White' if self.board.turn else 'Black') == 'human'

    def _resign_side(self):
        """Who a Resign click resigns for: the only human, or the human to move in hot-seat."""
        if self.status != 'running':
            return None
        humans = [side for side in ('White', 'Black') if self._player(side) == 'human']
        if len(humans) == 2:
            return 'White' if self.board.turn else 'Black'
        return humans[0] if humans else None

    def _pending_offer(self):
        """Side whose draw offer is open (valid until the opponent's next move), else None."""
        offer = self.draw_offer
        if self.status == 'running' and offer and offer['serial'] == self.position_serial:
            return offer['by']
        return None

    def _takeback_plan(self):
        """(plies, side) that Take back would undo, or (0, reason it is unavailable)."""
        reopen = self.status == 'finished' and self.end_kind == 'board'
        if self.status != 'running' and not reopen:
            return 0, 'No game is running.'
        humans = [side for side in ('White', 'Black') if self._player(side) == 'human']
        if not humans:
            return 0, 'Takebacks are only for games with a human player.'
        if not self.config.get('takebacks', True):
            return 0, 'Takebacks are off for this game.'
        if len(humans) == 2:
            return (1, self.moves[-1]['side']) if self.moves else (0, 'Nothing to take back yet.')
        for index in range(len(self.moves) - 1, -1, -1):
            if self.moves[index]['side'] == humans[0]:
                return len(self.moves) - index, humans[0]
        return 0, 'Nothing to take back yet: you have not moved.'

    def _evaluate_position(self):
        if self.evaluator is not None:
            self.evaluator.request(self.board.fen())

    def _on_eval(self, fen, result):
        """Store a finished background evaluation on the move (or start position) it belongs to."""
        stored = {'cp': result['cp'], 'mate': result['mate'], 'white_win': result['white_win']}
        with self.lock:
            if not self.moves and self.start_eval is None and fen == (self.config.get('start_fen') or chess.STARTING_FEN):
                self.start_eval = stored
                self._save()
                return
            for move in reversed(self.moves[-6:]):
                if move.get('fen') == fen and 'eval' not in move:
                    move['eval'] = stored
                    self._save()
                    break

    def review(self, game_id=None):
        """Quick Stockfish review of the current game or a saved one."""
        if self.evaluator is None or not self.evaluator.info()['available']:
            raise ValueError('Game review needs Stockfish. Install it, or start the app with --stockfish PATH.')
        with self.lock:
            current = game_id in (None, '') or game_id == self.game_id
            record = copy.deepcopy(self.record()) if current else None
        if record is None:
            record = self.library.load(game_id)
        elif not record.get('id'):
            raise ValueError('There is no game to review.')
        return review_game(record, lambda fen: self.evaluator.evaluate(fen, think=.1))

    def _progress_callback(self, serial, side, model):
        def report(reasoning, content):
            with self.lock:
                if self.position_serial == serial and self.status == 'running' and reasoning:
                    self.thinking = {'side': side, 'model': model, 'ply': len(self.moves) + 1,
                                     'text': reasoning[-THINKING_TAIL:]}
        return report

    def move_reasoning(self, ply):
        """Full reasoning text for move `ply` (1-based) of the current game."""
        with self.lock:
            if not isinstance(ply, int) or not 1 <= ply <= len(self.moves):
                raise ValueError('No move with that number.')
            move = self.moves[ply - 1]
            return {'ply': ply, 'side': move['side'], 'model': move.get('model'), 'san': move['san'],
                    'reasoning': move.get('reasoning', '')}

    def _commit_move(self, move, side, player, model, seconds, offer_draw=False, usage=None, reasoning=None):
        """Push a move with its log entry (caller holds the lock). Returns its SAN."""
        san = self.board.san(move)
        self.board.push(move)
        entry = {'ply': len(self.moves) + 1, 'side': side, 'player': player, 'model': model,
                 'san': san, 'uci': move.uci(), 'seconds': round(seconds, 3), 'fen': self.board.fen()}
        if usage is not None:
            entry['usage'] = usage
        if offer_draw:
            entry['offer_draw'] = True
        if reasoning:
            entry['reasoning'] = reasoning
        self.moves.append(entry)
        if self.clocks is not None:  # game clock: spend the thinking time, then add the increment
            self.clocks[side] = round(max(0.0, self.clocks[side] - seconds) + self.config.get('clock_increment', 0), 3)
        self.thinking = None
        self._evaluate_position()
        self.position_serial += 1
        self.draw_offer = {'by': side, 'serial': self.position_serial} if offer_draw else None
        self.turn_started = time.monotonic()
        self.deadline, self.turn_limit = None, None
        self.reason = f'{side} played {san}' + (' and offers a draw' if offer_draw else '')
        self._save()
        self.turn_changed.notify_all()
        return san

    def human_move(self, text, offer_draw=False):
        """Apply a human player's move to the live game, or raise ValueError."""
        if not isinstance(offer_draw, bool):
            raise ValueError('offer_draw must be true or false.')
        with self.lock:
            if self.status != 'running' or not (self.worker and self.worker.is_alive()):
                raise ValueError('No game is running. Start a new game first.')
            side = 'White' if self.board.turn else 'Black'
            if self._player(side) != 'human':
                raise ValueError(f'It is not your turn: {side} ({self.config[side.lower()]}) is to move.')
            if self.board.outcome(claim_draw=True):
                raise ValueError('The game has already ended.')
            if self.config['max_moves'] and len(self.moves) >= self.config['max_moves'] * 2:
                raise ValueError('Maximum game length reached.')
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise ValueError('Time is up for this move.')
            move = parse_human_move(text, self.board)
            self._commit_move(move, side, 'human', HUMAN_LABEL,
                              time.monotonic() - self.turn_started, offer_draw)

    def takeback(self):
        """Undo the human's latest move (and any reply to it); cancels an in-flight LLM turn."""
        with self.lock:
            count, side = self._takeback_plan()
            if not count:
                raise ValueError(side)
            reopen = self.status != 'running'
            if reopen:  # checkmate/stalemate etc.: undo it and continue the same game
                self.status, self.result, self.end_kind = 'running', '*', None
                self.stop_event = threading.Event()
            undone = self.moves[-count:]
            for _ in range(count):
                self.board.pop()
            del self.moves[-count:]
            self.takebacks.append({'by': side, 'ply': len(self.moves) + 1,
                                   'undone': [{key: m[key] for key in ('ply', 'side', 'san', 'uci')}
                                              for m in undone]})
            self.position_serial += 1
            self.turn_cancel.set()
            self.draw_offer = None
            self.deadline, self.turn_limit = None, None
            self.turn_started = time.monotonic()
            self.reason = f"{side} took back {' '.join(m['san'] for m in undone)}"
            self.thinking = None
            self._evaluate_position()
            self._save()
            self.turn_changed.notify_all()
            if reopen:
                self._spawn_worker()

    def answer_draw(self, action):
        """Accept or decline the opponent's open draw offer on a human's turn."""
        if action not in ('accept', 'decline'):
            raise ValueError('Invalid draw action; use accept or decline.')
        with self.lock:
            if self.status != 'running':
                raise ValueError('No game is running.')
            side = 'White' if self.board.turn else 'Black'
            if self._player(side) != 'human':
                raise ValueError(f'It is not your turn: {side} ({self.config[side.lower()]}) is to move.')
            offer = self._pending_offer()
            if offer is None or offer == side:
                raise ValueError('There is no draw offer to answer.')
            if action == 'accept':
                self._finish('finished', '1/2-1/2', f'Draw by agreement ({side} accepted)', 'agreement')
                self.turn_changed.notify_all()
            else:
                self.draw_offer = None
                self.reason = f'{side} declined the draw offer'
                self._save()

    def resign(self):
        with self.lock:
            if self.status != 'running':
                raise ValueError('No game is running.')
            side = self._resign_side()
            if side is None:
                raise ValueError('Only a human player can resign. Use Stop to end an LLM-vs-LLM game.')
            # Cancel any in-flight LLM request; the worker exits on its next check.
            self.stop_event.set()
            self._finish('finished', '0-1' if side == 'White' else '1-0', side + ' resigned', 'resign')
            self.turn_changed.notify_all()

    def _await_human(self, side):
        """Wait, holding the lock between checks, until the side to move (a human) moves.

        Returns True after a move or takeback; False when the game ended.
        The caller must hold self.lock and must have checked the turn in the same
        critical section, so a fast human move cannot slip in unobserved.
        """
        serial = self.position_serial
        limit = self.clocks[side] if self.clocks is not None else self.config['human_seconds']
        self.deadline = time.monotonic() + limit if limit or self.clocks is not None else None
        self.turn_limit = limit if self.deadline is not None else None
        while True:
            if self.stop_event.is_set() or self.status != 'running':
                return False
            if self.position_serial != serial:  # a move or a takeback
                return True
            timeout = .5
            if self.deadline is not None:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    self._forfeit(side + ' lost on time', 'time')
                    return False
                timeout = min(timeout, remaining)
            self.turn_changed.wait(timeout)

    def _finish(self, status, result, reason, kind):
        self.status, self.result, self.reason, self.end_kind = status, result, reason, kind
        self.thinking = None
        self.deadline, self.turn_limit = None, None
        self._save()

    def _forfeit(self, reason, kind):
        winner = not self.board.turn
        if kind == 'time' and self.clocks is not None:
            self.clocks['White' if self.board.turn else 'Black'] = 0.0
        if self.board.has_insufficient_material(winner):
            self._finish('finished', '1/2-1/2', reason + '; opponent has insufficient mating material', kind)
        else:
            self._finish('finished', '1-0' if winner else '0-1', reason, kind)

    def _request(self, board, history, feedback, deadline, situation, cancel, progress=None):
        if self.stop_event.is_set():
            raise Cancelled()
        if cancel.is_set():
            raise TurnAbandoned()
        if time.monotonic() >= deadline:
            raise TimeoutError()
        result_queue = queue.Queue(maxsize=1)
        control = RequestControl()
        control.on_progress = progress

        def call():
            try:
                if control.event.is_set():
                    raise Cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                result = self.provider(self.config, board, history, feedback,
                                       remaining, control, situation)
                result_queue.put((True, result))
            except Exception as exc:
                result_queue.put((False, exc))

        threading.Thread(target=call, daemon=True).start()
        try:
            while True:
                if self.stop_event.is_set():
                    raise Cancelled()
                if cancel.is_set():
                    raise TurnAbandoned()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                try:
                    success, value = result_queue.get(timeout=min(.05, remaining))
                except queue.Empty:
                    continue
                if self.stop_event.is_set():
                    raise Cancelled()
                if time.monotonic() >= deadline:
                    raise TimeoutError()
                if success:
                    return value
                raise value
        finally:
            control.cancel()

    def _run_guarded(self):
        try:
            self._run()
        except Cancelled:
            return
        except Exception as exc:
            with self.lock:
                if self.status == 'running':
                    self._finish('interrupted', '*', f'Unexpected server error: {type(exc).__name__}', 'error')

    def _run(self):
        while not self.stop_event.is_set():
            with self.lock:
                # Stop/resign may have finished the game while this thread waited for the lock.
                if self.stop_event.is_set() or self.status != 'running':
                    return
                outcome = self.board.outcome(claim_draw=True)
                if outcome:
                    self._finish('finished', outcome.result(), outcome.termination.name.replace('_', ' ').capitalize(), 'board')
                    return
                if self.config['max_moves'] and len(self.moves) >= self.config['max_moves'] * 2:
                    self._finish('interrupted', '*', 'Maximum game length reached', 'cap')
                    return
                side = 'White' if self.board.turn else 'Black'
                if self._player(side) == 'human':
                    # Same critical section as the turn check (see _await_human).
                    if not self._await_human(side):
                        return
                    continue
                board = self.board.copy()
                history = [m['san'] for m in self.moves]
                model = self.config[side.lower()]
                other = 'Black' if side == 'White' else 'White'
                situation = {'opponent_human': self._player(other) == 'human',
                             'draw_offered': self._pending_offer() == other}
                serial = self.position_serial
                cancel = self.turn_cancel = threading.Event()
                progress = self._progress_callback(serial, side, model)
                self.thinking = None
                started = time.monotonic()
                limit = self.clocks[side] if self.clocks is not None else self.config['turn_seconds']
                deadline = started + limit
                self.deadline, self.turn_limit = deadline, limit
                self.reason = side + (' is considering a draw offer' if situation['draw_offered'] else ' is thinking')
            feedback = ''
            for attempt in range(1, 4):
                response, failure, move = {}, None, None
                accepted, offered, kind = False, False, 'ok'
                api_failure, api_retryable, retry_after = False, False, None
                attempt_started = time.monotonic()
                try:
                    response = self._request(board, history, feedback, deadline, situation, cancel, progress)
                    move, accepted, offered = response_reply(response, board, situation)
                except Cancelled:
                    return
                except TurnAbandoned:
                    failure, kind = 'Cancelled: takeback', 'discarded'
                except TimeoutError:
                    failure, kind = 'Turn deadline exceeded', 'timeout'
                except ValueError as exc:
                    failure, kind = str(exc), 'invalid'
                except ApiError as exc:
                    failure, kind = str(exc), 'api'
                    api_retryable, retry_after = exc.retryable, exc.retry_after
                    api_failure = True
                with self.lock:
                    if self.stop_event.is_set() or self.status != 'running':
                        return
                    if self.position_serial != serial:
                        # A takeback changed the position: never apply this reply.
                        self.attempts.append({'ply': len(self.moves) + 1, 'side': side, 'model': model,
                                              'attempt': attempt, 'seconds': round(time.monotonic() - attempt_started, 3),
                                              'response': response, 'error': 'Discarded: position changed by a takeback',
                                              'kind': 'discarded'})
                        self._save()
                        break
                    elapsed = time.monotonic() - started
                    timed_out = time.monotonic() >= deadline
                    if timed_out:
                        failure, move, kind = 'Turn deadline exceeded', None, 'timeout'
                    entry = {'ply': len(self.moves) + 1, 'side': side, 'model': model,
                             'attempt': attempt, 'seconds': round(time.monotonic() - attempt_started, 3),
                             'response': response, 'error': failure, 'kind': kind}
                    self.attempts.append(entry)
                    if timed_out:
                        self._forfeit(side + ' lost on time', 'time')
                        return
                    if accepted:
                        self._finish('finished', '1/2-1/2', f'Draw by agreement ({side} accepted)', 'agreement')
                        return
                    if move is not None:
                        self._commit_move(move, side, 'llm', model, elapsed, offered, response.get('usage', {}),
                                          response.get('reasoning'))
                        break
                    # Only transport/provider errors are API failures; malformed moves are forfeits.
                    is_api = api_failure
                    if is_api and (not api_retryable or attempt == 3):
                        self._finish('interrupted', '*', failure, 'error')
                        return
                    if attempt == 3:
                        self._forfeit(side + ' returned three invalid moves', 'invalid')
                        return
                    feedback = failure
                    self.reason = f'{side}: retry {attempt + 1}/3'
                    self._save()
                # Backoff counts against the same turn deadline.
                if is_api:
                    wait = max(.5 * attempt, retry_after or 0)
                    self.stop_event.wait(min(wait, max(0, deadline - time.monotonic())))

    def pgn(self):
        game = chess.pgn.Game()
        if self.config.get('start_fen'):
            game.setup(chess.Board(self.config['start_fen']))
        game.headers.update({'Event': self.config.get('event') or ('Local LLM Chess' + (' (demo)' if self.demo else '')),
                             'Site': 'Local', 'Date': datetime.now().strftime('%Y.%m.%d'),
                             'White': self.config.get('white', '?'), 'Black': self.config.get('black', '?'),
                             'Result': self.result})
        if self.config:
            players = {side: self._player(side) for side in SIDES}
            human_limit = self.config['human_seconds']
            human_control = '1/' + str(human_limit) if human_limit else '-'
            if self.config.get('time_control') == 'clock':
                game.headers['TimeControl'] = f"{self.config['clock_seconds']}+{self.config.get('clock_increment', 0)}"
            elif 'llm' in players.values():
                game.headers['TimeControl'] = '1/' + str(self.config['turn_seconds'])
            else:
                game.headers['TimeControl'] = human_control
            for side, player in players.items():
                game.headers[side.capitalize() + 'Player'] = player
                if player == 'llm':
                    game.headers[side.capitalize() + 'ReasoningEffort'] = self.config.get(side + '_reasoning', 'default')
            if 'human' in players.values() and self.config.get('time_control') != 'clock':
                game.headers['HumanTimeControl'] = human_control
            if self.takebacks:
                game.headers['Takebacks'] = str(len(self.takebacks))
        node, comment = game, ''
        for record in self.moves:
            set_pgn_comment(node, comment)
            node = node.add_variation(chess.Move.from_uci(record['uci']))
            comment = f"Time taken: {record['seconds']:.3f}s" + (' Draw offered.' if record.get('offer_draw') else '')
        set_pgn_comment(node, (comment + ' ' + self.reason).strip())
        return str(game) + '\n'

    def record(self):
        return {'app_version': APP_VERSION, 'id': self.game_id, 'demo': self.demo, 'config': self.config,
                'status': self.status, 'result': self.result, 'reason': self.reason, 'end_kind': self.end_kind,
                'fen': self.board.fen(), 'moves': self.moves, 'attempts': self.attempts,
                'takebacks': self.takebacks, 'usage_totals': self.usage_totals(), 'start_eval': self.start_eval,
                'clocks': dict(self.clocks) if self.clocks is not None else None}

    def _save(self):
        if not self.game_id:
            return
        try:
            for suffix, content in [('json', json.dumps(self.record(), ensure_ascii=False, indent=2)), ('pgn', self.pgn())]:
                path = self.directory / f'{self.game_id}.{suffix}'
                temp = path.with_suffix(path.suffix + '.tmp')
                temp.write_text(content, encoding='utf-8')
                temp.replace(path)
            self.storage_error = None
        except OSError as exc:
            self.storage_error = f'Could not save game: {type(exc).__name__}. Downloads remain available.'

    def snapshot(self):
        with self.lock:
            state = copy.deepcopy(self.record())
            last = self.board.peek() if self.board.move_stack else None
            players = {side: self._player(side) for side in SIDES}
            # Draw from Black's side only when Black is the sole human player.
            orientation = 'black' if players == {'white': 'llm', 'black': 'human'} else 'white'
            human_to_move = self._human_to_move()
            active = 'White' if self.board.turn else 'Black'
            offer = self._pending_offer()
            state.update({'can_takeback': self._takeback_plan()[0] > 0,
                          'takebacks_allowed': bool(self.config.get('takebacks', True)) and 'human' in players.values(),
                          'draw_offer': offer,
                          'can_offer_draw': human_to_move,
                          'can_answer_draw': human_to_move and offer is not None and offer != active,
                          'remaining': max(0, self.deadline - time.monotonic()) if self.deadline else None,
                          'turn_elapsed': (time.monotonic() - self.turn_started
                                           if self.status == 'running' and self.turn_started else None),
                          'turn_limit': self.turn_limit,
                          'active': 'White' if self.board.turn else 'Black',
                          'player_types': players,
                          'orientation': orientation,
                          'human_to_move': human_to_move,
                          'legal_moves': [m.uci() for m in self.board.legal_moves] if human_to_move else [],
                          'resign_side': self._resign_side(),
                          'can_start': not (self.worker and self.worker.is_alive()),
                          'key_ready': self.demo or bool(os.environ.get('OPENROUTER_API_KEY', '').strip()),
                          'storage_error': self.storage_error,
                          'can_resume': self.status in ('interrupted', 'stopped') and self.game_id is not None,
                          'svg': render_board(self.board, last, orientation),
                          'thinking': dict(self.thinking) if self.thinking else None,
                          'eval': self.evaluator.cached(self.board.fen()) if self.evaluator else None,
                          'engine': self.evaluator.info() if self.evaluator else
                          {'available': False, 'name': None, 'error': 'Stockfish not found'}})
            # Reasoning can be long; polls carry a flag and /api/reasoning serves the text.
            for move in state['moves']:
                move['has_reasoning'] = bool(move.pop('reasoning', None))
            for attempt in state['attempts']:
                if isinstance(attempt.get('response'), dict):
                    attempt['response'].pop('reasoning', None)
        # Outside the arena lock: the tournament manager may hold its own lock while reading the arena.
        state['tournament'] = self.tournament.brief()
        return state


def bracket_positions(size):
    """Standard knockout seeding order: [1, 8, 4, 5, 2, 7, 3, 6] for 8, so top seeds meet last."""
    positions = [1]
    while len(positions) < size:
        total = len(positions) * 2 + 1
        positions = [seed for top in positions for seed in (top, total - top)]
    return positions


def match_label(matches, index):
    return {1: 'Final', 2: f'Semifinal {index + 1}', 4: f'Quarterfinal {index + 1}'}.get(
        matches, f'Round of {matches * 2}, match {index + 1}')


class TournamentManager:
    """A single-elimination bracket of LLMs, played one game at a time on the arena.

    Lock order is always manager -> arena; the arena never calls into the manager while
    holding its own lock.
    """

    def __init__(self, arena):
        self.arena = arena
        self.lock = threading.RLock()
        self.state = None
        self.runner = None
        self.directory = Path(arena.directory) / 'tournaments'
        self._load_latest()

    # ----- persistence -----
    def _save(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{self.state['id']}.json"
            temp = path.with_suffix('.json.tmp')
            temp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding='utf-8')
            temp.replace(path)
        except OSError as exc:
            self.state['message'] = f'Could not save the tournament ({type(exc).__name__}).'

    def _load_latest(self):
        try:
            paths = sorted((p for p in self.directory.glob('*.json') if GAME_ID_RE.fullmatch(p.stem)), reverse=True)
        except OSError:
            return
        for path in paths:
            try:
                state = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError, UnicodeDecodeError):
                continue
            if isinstance(state, dict) and state.get('id') == path.stem and isinstance(state.get('rounds'), list):
                if state.get('status') == 'running':
                    state['status'] = 'paused'
                    state['message'] = 'The app restarted. Press Continue to carry on.'
                self.state = state
                return

    # ----- views -----
    def view(self):
        with self.lock:
            return copy.deepcopy(self.state)

    def _key(self, seed):
        return next((p['key'] for p in self.state['participants'] if p['seed'] == seed), None)

    def brief(self):
        with self.lock:
            if not self.state:
                return None
            current = None
            for rnd in self.state['rounds']:
                for match in rnd:
                    for game in match['games']:
                        if game['result'] is None and game.get('label'):
                            current = game['label']
            return {'id': self.state['id'], 'name': self.state['name'], 'status': self.state['status'],
                    'message': self.state['message'], 'current': current,
                    'champion': self._key(self.state['champion']) if self.state['champion'] else None}

    # ----- control -----
    def start(self, values):
        with self.lock:
            if self.state and self.state['status'] == 'running':
                raise ValueError('A tournament is already running. Pause or abandon it first.')
            with self.arena.lock:
                if self.arena.worker and self.arena.worker.is_alive():
                    raise ValueError('Stop the current game before starting a tournament.')
            raw = values.get('participants')
            if not isinstance(raw, list) or not 2 <= len(raw) <= 16:
                raise ValueError('Choose between 2 and 16 participants.')
            participants, keys = [], set()
            for seed, item in enumerate(raw, 1):
                if not isinstance(item, dict):
                    raise ValueError(f'Participant {seed} is invalid.')
                model, effort = str(item.get('model', '')).strip(), item.get('effort', 'default')
                if not model or len(model) > 200 or any(ord(c) < 32 for c in model):
                    raise ValueError(f'Participant {seed} needs a model ID.')
                if effort not in REASONING_EFFORTS:
                    raise ValueError(f'Invalid reasoning effort for participant {seed}.')
                key = model + (f' ({effort})' if effort != 'default' else '')
                if key in keys:
                    raise ValueError(f'{key} is listed twice.')
                keys.add(key)
                participants.append({'seed': seed, 'model': model, 'effort': effort, 'key': key})
            per_match = values.get('games_per_match', 1)
            if per_match not in (1, 2):
                raise ValueError('games_per_match must be 1 or 2.')
            settings = {k: values[k] for k in ('turn_seconds', 'max_tokens', 'max_moves', 'prompt_style',
                                               'stream_reasoning', 'constrain_moves', 'time_control', 'clock_seconds',
                                               'clock_increment') if k in values}
            settings.setdefault('max_moves', 150)
            config = None
            for entry in participants:  # same checks as a game: API key, CLI availability, settings
                config, _ = self.arena._parse_config(dict(settings, white=entry['model'], black_player='human',
                                                          skip_model_check=True))
            settings = {k: config[k] for k in ('turn_seconds', 'max_tokens', 'max_moves', 'prompt_style', 'stream_reasoning',
                                               'constrain_moves', 'time_control', 'clock_seconds', 'clock_increment')}
            if not self.arena.demo and values.get('skip_model_check') is not True:
                for entry in participants:
                    if backend_of(entry['model']) == 'openrouter':
                        self.arena.catalog.check(entry['model'], f"participant {entry['seed']}")
            size = 1 << (len(participants) - 1).bit_length()
            positions = [seed if seed <= len(participants) else None for seed in bracket_positions(size)]
            rounds, matches = [], size // 2
            while matches >= 1:
                rounds.append([{'id': f'R{len(rounds) + 1}M{i + 1}', 'label': match_label(matches, i),
                                'a': positions[2 * i] if not rounds else None,
                                'b': positions[2 * i + 1] if not rounds else None,
                                'games': [], 'score': None, 'winner': None} for i in range(matches)])
                matches //= 2
            name = str(values.get('name') or '').strip()[:60] or f'Knockout of {len(participants)}'
            self.state = {'id': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3),
                          'name': name, 'status': 'running', 'message': '', 'games_per_match': per_match,
                          'settings': settings, 'participants': participants, 'rounds': rounds, 'champion': None}
            for index, match in enumerate(rounds[0]):
                if match['a'] is None or match['b'] is None:  # bye for a top seed
                    self._set_winner(0, index, match['a'] or match['b'])
            self._save()
            self._spawn()

    def pause(self):
        with self.lock:
            if not self.state or self.state['status'] != 'running':
                raise ValueError('No tournament is running.')
            self.state['status'] = 'paused'
            self.state['message'] = 'Paused. The current game is played to the end first.'
            self._save()

    def resume(self):
        with self.lock:
            if not self.state or self.state['status'] != 'paused':
                raise ValueError('There is no paused tournament to continue.')
            if not (self.runner and self.runner.is_alive()):
                with self.arena.lock:
                    if self.arena.worker and self.arena.worker.is_alive():
                        raise ValueError('Stop the current game before continuing the tournament.')
            self.state['status'], self.state['message'] = 'running', ''
            self._save()
            self._spawn()

    def abandon(self):
        with self.lock:
            if not self.state or self.state['status'] in ('finished', 'abandoned'):
                raise ValueError('No tournament to abandon.')
            playing = self.runner and self.runner.is_alive()
            self.state['status'], self.state['message'] = 'abandoned', 'Abandoned.'
            self._save()
        if playing:
            self.arena.stop()

    # ----- bracket logic -----
    def _set_winner(self, r, i, seed):
        rounds = self.state['rounds']
        rounds[r][i]['winner'] = seed
        if r + 1 < len(rounds):
            rounds[r + 1][i // 2]['a' if i % 2 == 0 else 'b'] = seed
        else:
            self.state['champion'] = seed

    def _next_job(self):
        """(round, match, game) to play next, creating the game entry if needed; None when done."""
        for r, rnd in enumerate(self.state['rounds']):
            for i, match in enumerate(rnd):
                if match['winner'] is not None or match['a'] is None or match['b'] is None:
                    continue
                for game in match['games']:
                    if game['result'] is None:
                        return r, i, game
                regular = [g for g in match['games'] if not g['armageddon']]
                if len(regular) < self.state['games_per_match']:
                    first = len(regular) % 2 == 0
                    white, black = (match['a'], match['b']) if first else (match['b'], match['a'])
                    game = {'white': white, 'black': black, 'armageddon': False,
                            'label': f"{match['label']} · Game {len(regular) + 1}"}
                else:  # tied: Armageddon, the lower seed (higher number) plays Black with draw odds
                    white, black = sorted((match['a'], match['b']))
                    game = {'white': white, 'black': black, 'armageddon': True, 'label': f"{match['label']} · Armageddon"}
                game.update({'game_id': None, 'result': None, 'note': ''})
                match['games'].append(game)
                return r, i, game
        return None

    def _decide(self, r, i):
        match = self.state['rounds'][r][i]
        a, b = match['a'], match['b']
        regular = [g for g in match['games'] if not g['armageddon'] and g['result']]
        if len(regular) < self.state['games_per_match']:
            return
        points = {a: 0.0, b: 0.0}
        for game in regular:
            white_points = WHITE_SCORE[game['result']]
            points[game['white']] += white_points
            points[game['black']] += 1 - white_points
        match['score'] = [points[a], points[b]]
        armageddon = [g for g in match['games'] if g['armageddon'] and g['result']]
        if armageddon:
            game = armageddon[-1]
            self._set_winner(r, i, game['white'] if game['result'] == '1-0' else game['black'])
        elif points[a] != points[b]:
            self._set_winner(r, i, a if points[a] > points[b] else b)

    def _apply(self, r, i, game, record):
        """Record a finished game, or pause the tournament when it ended without a result."""
        state = self.state
        if record['status'] == 'finished' and record['result'] in WHITE_SCORE:
            game['result'], game['note'] = record['result'], record['reason']
        elif record['status'] == 'interrupted' and record.get('end_kind') == 'cap':
            game['result'], game['note'] = '1/2-1/2', 'Move cap reached; counted as a draw.'
        else:
            if state['status'] == 'abandoned':
                return  # nothing changed; abandon() already saved
            state['status'] = 'paused'
            state['message'] = (f"{game['label']} was {record['status']}: {record['reason']} "
                                'Fix the cause, then press Continue to resume that game.')
            self._save()
            return
        self._decide(r, i)
        self._save()

    def _game_values(self, game):
        seeds = {p['seed']: p for p in self.state['participants']}
        white, black = seeds[game['white']], seeds[game['black']]
        return dict(self.state['settings'], white_player='llm', black_player='llm',
                    white=white['model'], white_reasoning=white['effort'],
                    black=black['model'], black_reasoning=black['effort'], takebacks=False,
                    skip_model_check=True, event=f"{self.state['name']} · {game['label']}"[:120])

    # ----- runner -----
    def _spawn(self):
        if not (self.runner and self.runner.is_alive()):
            self.runner = threading.Thread(target=self._run, daemon=True)
            self.runner.start()

    def _run(self):
        while True:
            with self.lock:
                state = self.state
                if not state or state['status'] != 'running':
                    return
                job = self._next_job()
                if job is None:
                    if state['champion'] is not None:
                        state['status'] = 'finished'
                        state['message'] = f"{self._key(state['champion'])} wins {state['name']}."
                    else:
                        state['status'], state['message'] = 'paused', 'The bracket has no playable match.'
                    self._save()
                    return
                r, i, game = job
                game_id = game['game_id']
                values = None if game_id else self._game_values(game)
                self._save()
            try:
                if game_id:
                    self.arena.resume(game_id)
                else:
                    self.arena.start(values)
                    with self.lock:
                        game['game_id'] = self.arena.game_id
                        self._save()
            except ValueError as exc:
                with self.lock:
                    finished = None
                    if game_id:
                        try:
                            finished = self.arena.library.load(game_id)
                        except ValueError:
                            pass
                    if finished and finished.get('status') == 'finished':
                        self._apply(r, i, game, finished)  # it ended before the app could record it
                        continue
                    if state['status'] == 'running':
                        state['status'], state['message'] = 'paused', f'Could not start {game["label"]}: {exc}'
                        self._save()
                    return
            while True:
                worker = self.arena.worker
                if worker is None or not worker.is_alive():
                    break
                worker.join(.25)
            with self.lock:
                with self.arena.lock:
                    record = {'id': self.arena.game_id, 'status': self.arena.status, 'result': self.arena.result,
                              'end_kind': self.arena.end_kind, 'reason': self.arena.reason}
                if record['id'] != game['game_id']:
                    state['status'], state['message'] = 'paused', 'Another game replaced the tournament game.'
                    self._save()
                    return
                self._apply(r, i, game, record)


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>LLM Chess Arena</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%232f6f4f'/%3E%3Ctext x='16' y='24' font-size='22' text-anchor='middle' fill='%23fff'%3E%E2%99%9E%3C/text%3E%3C/svg%3E">
<script>try{var t=localStorage.getItem('llmchess.theme');if(t==='light'||t==='dark')document.documentElement.dataset.theme=t;}catch(e){}</script>
<style>
:root{color-scheme:dark;--bg:#0f1715;--bar:#0f1715e0;--panel:#17221e;--panel2:#1d2b26;--hover:#23352d;--border:#2c4037;--border-strong:#3d5849;--text:#ecf3ef;--muted:#9fb4a9;--faint:#768c80;--accent:#a8d5b8;--accent-soft:#a8d5b81c;--accent-line:#a8d5b870;--accent-text:#0f2418;--warn:#e8bc82;--warn-soft:#e8bc8214;--warn-line:#e8bc8255;--danger:#3b2720;--danger-border:#80513f;--danger-text:#f2bca8;--offer-bg:#2c2a1a;--offer-border:#8a7a45;--offer-text:#f1e2b0;--focus:#94cba9;--inacc:#d9b13a;--mist:#e8944a;--blun:#f2706f;--shadow:0 1px 0 #ffffff06 inset,0 12px 32px -18px #000c;--radius:16px;--font:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
@media (prefers-color-scheme:light){:root:not([data-theme="dark"]){color-scheme:light;--bg:#f2f5f2;--bar:#f2f5f2e0;--panel:#fff;--panel2:#f2f5f1;--hover:#e8efe9;--border:#d3dcd5;--border-strong:#b6c6ba;--text:#16211c;--muted:#56695f;--faint:#788b80;--accent:#2f6f4f;--accent-soft:#2f6f4f14;--accent-line:#2f6f4f59;--accent-text:#fff;--warn:#9a5208;--warn-soft:#9a52080d;--warn-line:#9a520840;--danger:#fbeae5;--danger-border:#d9a493;--danger-text:#8a2f17;--offer-bg:#fff6da;--offer-border:#d8bf6a;--offer-text:#5c470a;--focus:#2f6f4f;--inacc:#8f6c00;--mist:#b45309;--blun:#c4232a;--shadow:0 1px 2px #10211a0a,0 10px 28px -16px #10211a33}}
:root[data-theme="light"]{color-scheme:light;--bg:#f2f5f2;--bar:#f2f5f2e0;--panel:#fff;--panel2:#f2f5f1;--hover:#e8efe9;--border:#d3dcd5;--border-strong:#b6c6ba;--text:#16211c;--muted:#56695f;--faint:#788b80;--accent:#2f6f4f;--accent-soft:#2f6f4f14;--accent-line:#2f6f4f59;--accent-text:#fff;--warn:#9a5208;--warn-soft:#9a52080d;--warn-line:#9a520840;--danger:#fbeae5;--danger-border:#d9a493;--danger-text:#8a2f17;--offer-bg:#fff6da;--offer-border:#d8bf6a;--offer-text:#5c470a;--focus:#2f6f4f;--inacc:#8f6c00;--mist:#b45309;--blun:#c4232a;--shadow:0 1px 2px #10211a0a,0 10px 28px -16px #10211a33}
*{box-sizing:border-box}[hidden]{display:none!important}
html{background:var(--bg)}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 var(--font);-webkit-font-smoothing:antialiased;-webkit-tap-highlight-color:transparent}
h1,h2,h3{margin:0}h2{font-size:15px;font-weight:650;letter-spacing:-.01em}h3{font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}
p{margin:0}
.ic{width:18px;height:18px;flex:none;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}.ic.sm{width:15px;height:15px}
:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
/* App bar */
.topbar{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:20px;height:60px;padding:0 24px;background:var(--bar);border-bottom:1px solid var(--border)}
@media (min-width:721px){.topbar{-webkit-backdrop-filter:saturate(1.3) blur(12px);backdrop-filter:saturate(1.3) blur(12px)}}
.brand{display:flex;align-items:center;gap:10px;font-weight:750;font-size:16px;letter-spacing:-.015em;white-space:nowrap}
.logo{display:grid;place-items:center;width:32px;height:32px;border-radius:10px;background:var(--accent);color:var(--accent-text);font-size:21px;line-height:1}
.tabs{display:flex;gap:2px;margin:0 auto;padding:4px;background:var(--panel);border:1px solid var(--border);border-radius:12px}
.tabs button{position:relative;display:flex;align-items:center;gap:8px;border:0;background:none;color:var(--muted);padding:7px 14px;border-radius:9px;font-weight:600}
@media (hover:hover){.tabs button:hover:not(:disabled){color:var(--text);background:var(--hover)}}
.tabs button[aria-selected=true]{background:var(--accent-soft);color:var(--text);box-shadow:inset 0 0 0 1px var(--accent-line)}
.tabs button[aria-selected=true] .ic{color:var(--accent)}
.tabs button.live::after{content:'';position:absolute;top:6px;right:7px;width:7px;height:7px;border-radius:50%;background:var(--accent);box-shadow:0 0 0 2px var(--panel)}
.top-right{display:flex;align-items:center;gap:8px;min-width:0}
.tag{font-size:11px;color:var(--muted);border:1px solid var(--border);padding:5px 10px;border-radius:99px;white-space:nowrap;font-weight:600;overflow:hidden;text-overflow:ellipsis;max-width:42vw}
/* Buttons and fields */
button{display:inline-flex;align-items:center;justify-content:center;gap:7px;border:1px solid var(--border);border-radius:10px;background:var(--panel2);color:var(--text);padding:8px 14px;cursor:pointer;font:inherit;font-size:13px;font-weight:600;line-height:1.2;transition:background .15s,border-color .15s,color .15s,box-shadow .15s}
@media (hover:hover){button:hover:not(:disabled){background:var(--hover);border-color:var(--border-strong)}}
button.primary{background:var(--accent);color:var(--accent-text);border-color:transparent;font-weight:700}
button.primary:hover:not(:disabled){background:var(--accent);border-color:transparent;filter:brightness(1.07)}
button.danger{background:var(--danger);border-color:var(--danger-border);color:var(--danger-text)}
button.danger:hover:not(:disabled){background:var(--danger);filter:brightness(1.1)}
button.ghost{background:none;border-color:transparent;color:var(--muted)}button.ghost:hover:not(:disabled){color:var(--text)}
button.link{background:none;border:0;padding:0;color:var(--accent);text-decoration:underline;text-underline-offset:2px;font-weight:600}button.link:hover:not(:disabled){background:none}
button.sm{padding:6px 10px;font-size:12px;border-radius:9px}button.lg{padding:12px 20px;font-size:15px;border-radius:12px}
button.icon-btn{padding:7px;border-radius:9px}
button:disabled{opacity:.45;cursor:not-allowed}
label{display:block;font-size:12px;color:var(--muted);font-weight:600}
input,select{width:100%;padding:9px 11px;margin-top:6px;background:var(--bg);border:1px solid var(--border);border-radius:9px;color:var(--text);font:inherit;font-size:14px;min-width:0;transition:border-color .15s,box-shadow .15s}
input:hover,select:hover{border-color:var(--border-strong)}
input:focus,select:focus{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
input::placeholder{color:var(--faint)}
.check{display:flex;gap:9px;align-items:flex-start;font-size:13px;color:var(--text);cursor:pointer;font-weight:500;line-height:1.4}
.check input{width:16px;height:16px;margin:1px 0 0;padding:0;accent-color:var(--accent);flex:none;box-shadow:none}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.hint{font-size:12px;color:var(--muted);line-height:1.45;font-weight:400}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.notice{font-size:13px;overflow-wrap:anywhere;color:var(--warn);background:var(--warn-soft);border:1px solid var(--warn-line);border-radius:10px;padding:10px 12px}.notice:empty{display:none}
/* Layout */
.layout{display:grid;grid-template-columns:auto minmax(0,620px);justify-content:center;gap:28px;align-items:start;max-width:1400px;margin:0 auto;padding:22px 24px 40px}
.board-col{--bs:max(300px,min(700px,calc(100vh - 318px),calc(100vw - 600px)));width:var(--bs);display:grid;grid-template-columns:minmax(0,1fr);gap:10px;min-width:0}
.side-col{min-width:0}
.stack,.panel{display:grid;grid-template-columns:minmax(0,1fr);gap:14px;align-content:start;min-width:0}
.slot{display:contents}
.card{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:16px;box-shadow:var(--shadow);min-width:0}
.card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;min-height:30px}
.card-head .row{gap:6px}
/* Status strip */
.statusline{display:flex;align-items:center;gap:10px;min-height:34px}
.st-dot{width:9px;height:9px;border-radius:50%;background:var(--faint);flex:none}
.statusline[data-state=running] .st-dot{background:var(--accent);box-shadow:0 0 0 4px var(--accent-soft);animation:pulse 1.6s ease-in-out infinite}
.statusline[data-state=replay] .st-dot{background:var(--offer-border)}.statusline[data-state=lost] .st-dot{background:var(--warn)}
.st-text{display:flex;align-items:baseline;gap:0 10px;flex-wrap:wrap;min-width:0;flex:1}
#status{font-size:17px;font-weight:750;letter-spacing:-.015em;white-space:nowrap}#reason{color:var(--muted);font-size:13px;overflow-wrap:anywhere}
.chips{display:flex;gap:6px;flex:none}
.chip{font-size:12px;padding:5px 10px;border-radius:99px;color:var(--muted)}
.chip[aria-pressed=true]{background:var(--accent-soft);border-color:var(--accent-line);color:var(--text)}.chip[aria-pressed=true] .ic{color:var(--accent)}
@keyframes pulse{50%{opacity:.35}}
/* Player cards */
.pcard{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:8px 8px 8px 8px;background:var(--panel);border:1px solid var(--border);border-radius:12px;transition:border-color .2s,box-shadow .2s}
.pcard.active{border-color:var(--accent-line);box-shadow:0 0 0 3px var(--accent-soft)}
.pc-main{display:flex;align-items:center;gap:11px;min-width:0}
.avatar{display:grid;place-items:center;width:38px;height:38px;border-radius:10px;flex:none;font-size:26px;line-height:1}
[data-side=White] .avatar{background:#efece2;color:#26332d;box-shadow:inset 0 0 0 1px #0000001a}[data-side=White] .avatar::before{content:'\2654\FE0E'}
[data-side=Black] .avatar{background:#26332d;color:#efece2;box-shadow:inset 0 0 0 1px #ffffff1c}[data-side=Black] .avatar::before{content:'\265A\FE0E'}
.pc-text{min-width:0}
.pc-name{display:block;font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pc-sub{display:block;font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pcard.winner .pc-name::after{content:'Winner';margin-left:8px;font-size:10px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;padding:2px 7px;border-radius:99px;background:var(--accent);color:var(--accent-text);vertical-align:2px}
.dots{display:none;gap:3px;align-items:center;flex:none}.pcard.thinking .dots{display:inline-flex}
.dots i{width:5px;height:5px;border-radius:50%;background:var(--accent);animation:blink 1.2s infinite}.dots i:nth-child(2){animation-delay:.18s}.dots i:nth-child(3){animation-delay:.36s}
@keyframes blink{0%,80%,100%{opacity:.2}40%{opacity:1}}
.pc-clock{font-size:20px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums;padding:8px 12px;border-radius:9px;background:var(--panel2);min-width:88px;text-align:right;color:var(--muted);flex:none}
.pc-clock:empty{display:none}
.pcard.active .pc-clock{background:var(--accent);color:var(--accent-text)}
.pcard.active .pc-clock.up{background:var(--accent-soft);color:var(--text)}
.pcard.active .pc-clock.low{background:var(--warn);color:#201405}
/* Board */
.boardrow{display:flex;gap:10px}
.board-wrap{position:relative;flex:1;min-width:0;border-radius:10px;overflow:hidden;box-shadow:0 0 0 1px #00000024,0 20px 44px -22px #000b;container-type:inline-size}
#board svg{display:block;width:100%;height:auto}
#board svg *{pointer-events:none}#board svg rect.square{pointer-events:auto}
#board.interactive{touch-action:none}#board.interactive rect.square.movable{cursor:grab}#board.interactive rect.square.target{cursor:pointer}
#board.interactive rect.square.target:hover{fill:#c6d58f}#board.dragging,#board.dragging rect.square{cursor:grabbing!important}
.evalbar{position:relative;width:26px;flex:none;border-radius:8px;overflow:hidden;background:#2b302d;box-shadow:0 0 0 1px var(--border)}
.evalbar .fill{position:absolute;left:0;right:0;bottom:0;height:50%;background:#f1f1ec;transition:height .45s ease}.evalbar.flipped .fill{top:0;bottom:auto}
.evalbar span{position:absolute;left:0;right:0;text-align:center;font-size:10px;font-weight:800;font-variant-numeric:tabular-nums;padding:5px 0}.evalbar span.low{bottom:0}.evalbar span.high{top:0}.evalbar span.on-white{color:#1f2622}.evalbar span.on-black{color:#eef2ee}
.evalbar::after{content:'';position:absolute;left:0;right:0;top:50%;height:1px;background:#d7a53f99}
.promotion{position:absolute;inset:0;z-index:3;display:grid;place-items:center;align-content:center;gap:14px;background:#0a130fc2;padding:16px}
.promotion .pl{color:#eef3ef;font-weight:700;font-size:15px}
.pick{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;width:min(88%,420px)}
.promotion [data-piece]{aspect-ratio:1;padding:0;border:0;border-radius:14px;background:#e9e5d9;box-shadow:0 10px 24px -8px #000c}
.promotion [data-piece]:hover:not(:disabled){background:#d9cf7f;border:0}
.glyph{font-size:44px;font-size:clamp(30px,13cqw,64px);line-height:1}.glyph.w{color:#fbfaf6;-webkit-text-stroke:1.5px #1d2420}.glyph.b{color:#1d2420}
#promoCancel{background:none;border-color:#ffffff40;color:#eef3ef}
/* Under the board */
.dock{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
.dock>.play{flex:1 1 260px;display:grid;gap:8px;min-width:0}
.dock.human-game>#playBar[hidden]{display:grid!important;visibility:hidden}
.dock>.controls{display:flex;gap:8px;margin-left:auto;flex-wrap:wrap}
.dock>.replaybar,.dock>.banner,.dock>.notice,.dock>.offer{flex:1 1 100%}
.moverow{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#moveForm{display:flex;gap:6px;flex:1 1 170px;min-width:0}#moveForm input{margin:0}
.offer{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:10px 12px;border:1px solid var(--offer-border);background:var(--offer-bg);border-radius:12px}.offer span{flex:1 1 180px;font-size:14px;color:var(--offer-text);font-weight:600}
.replaybar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:6px;border-radius:12px;background:var(--panel);border:1px solid var(--border)}
.rp-nav{display:flex;align-items:center;gap:2px}
#rpPos{font-variant-numeric:tabular-nums;font-size:13px;color:var(--muted);min-width:70px;text-align:center;font-weight:700}
#rpSpeed{width:auto;margin:0;padding:6px 8px;font-size:12px}
.grow{flex:1}
.banner{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:9px 12px;border:1px solid var(--accent-line);border-radius:12px;background:var(--accent-soft);font-size:13px}
/* Game panel */
.result{position:relative;overflow:hidden}
.result::before{content:'';position:absolute;inset:0 0 auto 0;height:3px;background:var(--accent)}.result[data-kind=open]::before{background:var(--warn)}
.result-head{display:flex;gap:14px;align-items:center;margin-bottom:14px}
.result-badge{display:grid;place-items:center;min-width:60px;height:60px;padding:0 8px;border-radius:14px;background:var(--accent-soft);color:var(--accent);font-weight:800;font-size:17px;font-variant-numeric:tabular-nums;flex:none}
.result[data-kind=open] .result-badge{background:var(--warn-soft);color:var(--warn)}
#resultTitle{font-size:19px;display:block;letter-spacing:-.015em;font-weight:750}#resultReason{margin-top:3px;color:var(--muted);font-size:13px}
.event{display:flex;gap:8px;align-items:center;padding:9px 12px;border-radius:12px;background:var(--offer-bg);border:1px solid var(--offer-border);color:var(--offer-text);font-size:13px;font-weight:650}
.thinking .card-head{margin-bottom:10px}
.th-title{display:flex;align-items:center;gap:8px;min-width:0}.th-title .ic{color:var(--accent)}
#thinkTitle{font-size:13px;text-transform:none;letter-spacing:0;color:var(--text);font-weight:650;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.live-pill{display:none;align-items:center;gap:6px;font-size:10px;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);flex:none}.live-pill::before{content:'';width:7px;height:7px;border-radius:50%;background:var(--accent);animation:pulse 1.2s infinite}.thinking.live .live-pill{display:inline-flex}
#thinkText{margin:0;max-height:260px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:12.5px/1.6 var(--mono);color:var(--text);background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:12px}
.moves{display:grid;grid-template-columns:46px 1fr 1fr;max-height:330px;overflow:auto;font-size:14px;border:1px solid var(--border);border-radius:10px;background:var(--panel)}
.moves>div{display:flex;align-items:center;gap:3px;padding:6px 10px;min-height:32px}
.moves .n{justify-content:flex-end;padding-right:12px;color:var(--faint);background:var(--panel2);font-size:12px;font-variant-numeric:tabular-nums}
.moves .mv{font-weight:600}
.moves .clickable{cursor:pointer}.moves .clickable:hover{background:var(--hover)}
.moves .last{background:var(--accent-soft)!important;box-shadow:inset 3px 0 0 var(--accent)}
.moves small{margin-left:auto;padding-left:8px;color:var(--faint);font-size:11px;font-weight:500;font-variant-numeric:tabular-nums}
.moves .empty{grid-column:1/-1;justify-content:center;padding:30px 12px;color:var(--muted);background:none}
.mark{margin-left:1px;font-weight:800}.mark.inacc{color:var(--inacc)}.mark.mist{color:var(--mist)}.mark.blun{color:var(--blun)}
.totals{font-size:12px;color:var(--muted);margin-top:10px}.totals:empty{display:none}
.review-sum{display:grid;gap:14px}
.rv-side{display:grid;grid-template-columns:58px minmax(0,1fr);gap:6px 12px;align-items:center}
.rv-name{font-weight:700;font-size:13px}
.rv-acc{display:flex;align-items:baseline;gap:6px;flex-wrap:wrap}.rv-acc b{font-size:20px;font-variant-numeric:tabular-nums;letter-spacing:-.01em}.rv-acc span{color:var(--muted);font-size:12px}.rv-acc em{margin-left:auto;font-style:normal;color:var(--faint);font-size:12px}
.meter{grid-column:2;height:6px;border-radius:99px;background:var(--panel2);overflow:hidden;box-shadow:inset 0 0 0 1px var(--border)}.meter i{display:block;height:100%;background:var(--accent);border-radius:inherit}
.rv-marks{grid-column:2;display:flex;gap:6px;flex-wrap:wrap}
.mchip{display:inline-flex;align-items:center;gap:5px;padding:2px 9px;border-radius:99px;background:var(--panel2);border:1px solid var(--border);font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.actions{display:flex;gap:8px;flex-wrap:wrap}
details.adv>summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:9px;font-weight:650;color:var(--text);user-select:none}
details.adv>summary::-webkit-details-marker{display:none}
details.adv>summary::after{content:'';margin-left:auto;width:7px;height:7px;border-right:2px solid var(--muted);border-bottom:2px solid var(--muted);transform:translateY(-2px) rotate(45deg);transition:transform .2s}
details.adv[open]>summary::after{transform:translateY(2px) rotate(-135deg)}
details.adv>summary .ic{color:var(--muted)}
.reqwrap{max-height:280px;overflow:auto;margin-top:12px;border:1px solid var(--border);border-radius:10px}
/* Tables */
.tablewrap{max-height:340px;overflow:auto;border:1px solid var(--border);border-radius:10px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:middle}
tbody tr:last-child td{border-bottom:0}
th{position:sticky;top:0;z-index:1;background:var(--panel2);color:var(--muted);font-weight:700;font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;white-space:nowrap}
td.err{color:var(--warn);overflow-wrap:anywhere}td.empty{text-align:center;color:var(--muted);padding:30px 12px}
tr.click{cursor:pointer}tr.click:hover td,tr.click:focus-visible td{background:var(--hover)}
#lbRows{counter-reset:rank}#lbRows tr.p{counter-increment:rank}
#lbRows tr.p td:first-child{font-weight:650;white-space:nowrap}
#lbRows tr.p td:first-child::before{content:counter(rank);display:inline-grid;place-items:center;min-width:22px;height:22px;margin-right:9px;border-radius:7px;background:var(--panel2);color:var(--muted);font-size:11px;font-weight:800;vertical-align:1px}
#lbRows tr.p:first-child td:first-child::before{background:var(--accent);color:var(--accent-text)}
#lbRows tr.p td:nth-child(2){font-weight:800;font-variant-numeric:tabular-nums}
#lbRows td,#gameRows td{font-variant-numeric:tabular-nums}
.res{display:inline-block;padding:2px 8px;border-radius:99px;background:var(--panel2);border:1px solid var(--border);font-size:12px;font-weight:700;white-space:nowrap}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}.filters select{width:auto;margin:0;padding:6px 12px;font-size:12px;border-radius:99px;background:var(--panel2)}
.foot{margin-top:10px}
/* New game */
.modes{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.mode{display:grid;grid-template-columns:auto minmax(0,1fr);column-gap:12px;row-gap:1px;align-items:center;justify-content:stretch;text-align:left;padding:12px;border-radius:12px;background:var(--panel2)}
.mode-ic{grid-row:1/3;display:grid;place-items:center;width:42px;height:42px;border-radius:11px;font-size:26px;line-height:1;background:var(--panel);border:1px solid var(--border);color:var(--text)}
.mode-ic .ic{width:22px;height:22px}
.mode-t{font-weight:700;font-size:14px}.mode-d{font-size:12px;color:var(--muted);font-weight:450}
.mode[aria-pressed=true]{border-color:var(--accent);background:var(--accent-soft);box-shadow:inset 0 0 0 1px var(--accent)}
.mode[aria-pressed=true] .mode-ic{background:var(--accent);color:var(--accent-text);border-color:transparent}
.keybox{border-style:dashed}
.key-title{display:flex;align-items:center;gap:8px;font-weight:650;color:var(--text);font-size:14px;margin-bottom:4px}.key-title .ic{color:var(--accent)}
.keyrow{display:flex;gap:8px;margin-top:10px}.keyrow input{margin:0}
.keyready{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--muted);padding:2px 4px}.keyready .ic{color:var(--accent)}
.side{display:grid;grid-template-columns:minmax(0,1fr);gap:12px;min-width:0}
.side-head{display:flex;align-items:center;gap:10px}
.side-head h3{flex:1;font-size:15px;color:var(--text);text-transform:none;letter-spacing:-.01em;font-weight:700}
.side .avatar{width:34px;height:34px;font-size:23px}
.side-fields{display:grid;grid-template-columns:minmax(0,1fr) 168px;gap:10px;align-items:start}
.swaprow{display:flex;align-items:center;gap:10px;margin:14px 0}.swaprow::before,.swaprow::after{content:'';flex:1;height:1px;background:var(--border)}
.seg{display:inline-flex;padding:3px;gap:2px;border-radius:10px;background:var(--panel2);border:1px solid var(--border);flex:none}
.seg label{margin:0;color:var(--muted);position:relative;font-weight:600}
.seg input{position:absolute;opacity:0;width:1px;height:1px;margin:0;pointer-events:none}
.seg span{display:flex;align-items:center;gap:6px;padding:5px 12px;font-size:13px;border-radius:7px;cursor:pointer}
.seg label:hover span{color:var(--text)}
.seg input:checked+span{background:var(--accent);color:var(--accent-text)}
.seg input:focus-visible+span{outline:2px solid var(--focus);outline-offset:1px}
.groups{display:grid;gap:18px;margin-top:16px}
fieldset.group{border:0;padding:0;margin:0;min-width:0}
fieldset.group legend{padding:0;margin-bottom:10px;font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--faint);font-weight:800}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;align-items:end}.full{grid-column:1/-1}
.startbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}#startBtn{flex:1 1 220px}
/* Tournament */
.entrants{display:grid;gap:8px;margin:14px 0 10px}
.entrant{display:grid;grid-template-columns:36px minmax(0,1fr) 128px 38px;gap:8px;align-items:center}
.entrant input,.entrant select{margin:0}.entrant button{padding:9px 0}
.seed{display:grid;place-items:center;height:32px;border-radius:9px;background:var(--panel2);border:1px solid var(--border);color:var(--muted);font-size:12px;font-weight:800}
.tn-head{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:6px}
.bracket{display:flex;gap:16px;overflow-x:auto;padding:4px 2px 8px;margin-top:14px}
.round{display:flex;flex-direction:column;justify-content:space-around;gap:12px;min-width:200px}
.mcard{border:1px solid var(--border);border-radius:12px;background:var(--panel2);font-size:13px;overflow:hidden}
.mcard.current{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.mcard .ent{display:flex;justify-content:space-between;gap:8px;padding:7px 10px;overflow-wrap:anywhere}.mcard .ent+.ent{border-top:1px solid var(--border)}
.mcard .ent.win{font-weight:750}.mcard .ent.win span:last-child{color:var(--accent)}.mcard .ent.lose{color:var(--faint)}
.mcard .games{padding:6px 10px 8px;font-size:11px;display:flex;gap:10px;flex-wrap:wrap;border-top:1px dashed var(--border)}
.champion{display:flex;align-items:center;gap:12px;padding:14px 16px;border-radius:14px;background:var(--offer-bg);border:1px solid var(--offer-border);color:var(--offer-text);font-size:16px;font-weight:750;margin-top:12px}.champion .ic{width:26px;height:26px}
/* Replay header */
.rp-head{display:flex;align-items:center;gap:8px;margin:-6px 0 8px -8px}
#replayTitle{font-size:17px;overflow-wrap:anywhere}#replayMeta{margin-top:4px}
@media (max-width:1100px){.layout{gap:22px}.board-col{--bs:max(300px,min(700px,calc(100vh - 318px),calc(100vw - 470px)))}.side-col{max-width:none}.layout{grid-template-columns:auto minmax(0,1fr)}}
@media (max-width:900px){.layout{grid-template-columns:minmax(0,1fr);padding:16px 16px 28px;gap:18px}.board-col{--bs:calc(100vw - 32px);width:100%;max-width:640px;justify-self:center}body.setup .side-col{order:-1}}
@media (max-width:720px){
.topbar{height:54px;padding:0 14px;gap:10px;justify-content:space-between;background:var(--bg)}
.tabs{position:fixed;left:0;right:0;bottom:0;z-index:40;margin:0;border:0;border-top:1px solid var(--border);border-radius:0;padding:6px 6px calc(6px + env(safe-area-inset-bottom));background:var(--panel);justify-content:space-around;box-shadow:0 -8px 24px -18px #000a}
.tabs button{flex:1;flex-direction:column;gap:3px;padding:6px 2px;font-size:11px;min-height:50px}
.tabs button[aria-selected=true]{background:none;box-shadow:none;color:var(--accent)}
.tabs button.live::after{right:calc(50% - 18px)}
body{padding-bottom:calc(72px + env(safe-area-inset-bottom))}
button{min-height:40px}.chip{min-height:32px}.icon-btn{min-width:40px}
.side-fields{grid-template-columns:1fr}
.mode-d{font-size:11px}
.card{padding:14px}
.entrant{grid-template-columns:32px minmax(0,1fr) 38px}.entrant select{grid-column:2/3}
#status{font-size:16px}
}
@media (max-width:420px){.brand-name{display:none}.chip span{display:none}.mode{grid-template-columns:1fr;justify-items:center;text-align:center;row-gap:8px;padding:14px 8px}.mode-ic{grid-row:auto}.mode-d{display:none}.card-head .hint{display:none}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head>
<body>
<svg aria-hidden="true" style="position:absolute;width:0;height:0;overflow:hidden">
<symbol id="i-board" viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="17" height="17" rx="2.5"/><path d="M3.5 12h17M12 3.5v17M7.75 3.5v4.25H3.5M16.25 12v4.25H12M20.5 7.75h-4.25V3.5M12 16.25H7.75v4.25"/></symbol>
<symbol id="i-plus" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/></symbol>
<symbol id="i-trophy" viewBox="0 0 24 24"><path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M17 5h3v2a3 3 0 0 1-3 3M7 5H4v2a3 3 0 0 0 3 3"/></symbol>
<symbol id="i-book" viewBox="0 0 24 24"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></symbol>
<symbol id="i-monitor" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/></symbol>
<symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4 6 18M18 6l1.4-1.4"/></symbol>
<symbol id="i-moon" viewBox="0 0 24 24"><path d="M20.5 13.2A8.5 8.5 0 1 1 10.8 3.5a6.6 6.6 0 0 0 9.7 9.7z"/></symbol>
<symbol id="i-undo" viewBox="0 0 24 24"><path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></symbol>
<symbol id="i-flag" viewBox="0 0 24 24"><path d="M5 21V4M5 4h12l-2.5 4.5L17 13H5"/></symbol>
<symbol id="i-stop" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></symbol>
<symbol id="i-swap" viewBox="0 0 24 24"><path d="M7 20V4M3.5 7.5 7 4l3.5 3.5M17 4v16M13.5 16.5 17 20l3.5-3.5"/></symbol>
<symbol id="i-download" viewBox="0 0 24 24"><path d="M12 4v11M7 10.5l5 5 5-5M5 20h14"/></symbol>
<symbol id="i-replay" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M10 8.5v7l5.5-3.5z"/></symbol>
<symbol id="i-refresh" viewBox="0 0 24 24"><path d="M20 12a8 8 0 1 1-2.6-5.9"/><path d="M20 4v5h-5"/></symbol>
<symbol id="i-shuffle" viewBox="0 0 24 24"><path d="M16 4h4v4M4 20 20 4M20 16v4h-4M14.5 14.5 20 20M4 4l5 5"/></symbol>
<symbol id="i-x" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6 6 18"/></symbol>
<symbol id="i-first" viewBox="0 0 24 24"><path d="M6 5v14M18 6l-7 6 7 6"/></symbol>
<symbol id="i-prev" viewBox="0 0 24 24"><path d="M15 6l-6 6 6 6"/></symbol>
<symbol id="i-next" viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></symbol>
<symbol id="i-last" viewBox="0 0 24 24"><path d="M18 5v14M6 6l7 6-7 6"/></symbol>
<symbol id="i-play" viewBox="0 0 24 24"><path d="M7 5v14l11-7z" fill="currentColor"/></symbol>
<symbol id="i-pause" viewBox="0 0 24 24"><path d="M8 5v14M16 5v14"/></symbol>
<symbol id="i-key" viewBox="0 0 24 24"><circle cx="8" cy="15" r="4"/><path d="M11 12l9-9M16.5 6.5l3 3M14 9l2 2"/></symbol>
<symbol id="i-cpu" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/><path d="M10 10h4v4h-4zM9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/></symbol>
<symbol id="i-user" viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></symbol>
<symbol id="i-users" viewBox="0 0 24 24"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 4.6a3.5 3.5 0 0 1 0 6.8M18 14a6 6 0 0 1 3.5 6"/></symbol>
<symbol id="i-bubble" viewBox="0 0 24 24"><path d="M4 5h16v11H9l-5 4z"/><path d="M8 9.5h8M8 12.5h5"/></symbol>
<symbol id="i-gauge" viewBox="0 0 24 24"><rect x="8" y="3" width="8" height="18" rx="2"/><path d="M8 13h8"/></symbol>
<symbol id="i-sliders" viewBox="0 0 24 24"><path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/></symbol>
<symbol id="i-check" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.8"/></symbol>
<symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></symbol>
</svg>
<header class="topbar">
<div class="brand"><span class="logo" aria-hidden="true">&#9822;&#xFE0E;</span><span class="brand-name">LLM Chess Arena</span></div>
<nav class="tabs" role="tablist" aria-label="Panels"><button type="button" role="tab" data-view="game" id="tabGame"><svg class="ic"><use href="#i-board"/></svg><span>Game</span></button><button type="button" role="tab" data-view="setup" id="tabSetup"><svg class="ic"><use href="#i-plus"/></svg><span>New game</span></button><button type="button" role="tab" data-view="tournament" id="tabTournament"><svg class="ic"><use href="#i-trophy"/></svg><span>Tournament</span></button><button type="button" role="tab" data-view="library" id="tabLibrary"><svg class="ic"><use href="#i-book"/></svg><span>Library</span></button></nav>
<div class="top-right"><span class="tag" id="mode">LOCAL</span><button type="button" class="ghost icon-btn" id="themeBtn" aria-label="Theme" title="Theme"><svg class="ic"><use href="#i-monitor"/></svg></button></div>
</header>
<main class="layout">
<section class="board-col" aria-label="Game board">
<div class="statusline" id="statusLine" aria-live="polite"><span class="st-dot" aria-hidden="true"></span><div class="st-text"><b id="status">Ready</b><span id="reason">Connecting…</span></div><div class="chips"><button type="button" class="chip" id="chipReasoning" aria-pressed="true" aria-label="Reasoning" title="Show the models' reasoning"><svg class="ic sm"><use href="#i-bubble"/></svg><span>Reasoning</span></button><button type="button" class="chip" id="chipEval" aria-pressed="false" aria-label="Eval bar" hidden title="Stockfish evaluation bar"><svg class="ic sm"><use href="#i-gauge"/></svg><span>Eval bar</span></button></div></div>
<div class="pcard" id="topCard" data-side="Black"><div class="pc-main"><span class="avatar" aria-hidden="true"></span><div class="pc-text"><span class="pc-name">Black</span><span class="pc-sub"></span></div><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span></div><div class="pc-clock"></div></div>
<div class="boardrow"><div class="evalbar" id="evalBar" hidden><div class="fill" id="evalFill"></div><span id="evalLabel"></span></div><div class="board-wrap"><div id="board" aria-label="Chessboard" aria-describedby="playHint"></div>
<div class="promotion" id="promotion" role="dialog" aria-label="Promote to" hidden><span class="pl">Promote to</span><div class="pick"><button type="button" data-piece="q" aria-label="Queen" title="Queen"><span class="glyph"></span></button><button type="button" data-piece="r" aria-label="Rook" title="Rook"><span class="glyph"></span></button><button type="button" data-piece="b" aria-label="Bishop" title="Bishop"><span class="glyph"></span></button><button type="button" data-piece="n" aria-label="Knight" title="Knight"><span class="glyph"></span></button></div><button type="button" class="sm" id="promoCancel">Cancel</button></div></div></div>
<div class="pcard" id="bottomCard" data-side="White"><div class="pc-main"><span class="avatar" aria-hidden="true"></span><div class="pc-text"><span class="pc-name">White</span><span class="pc-sub"></span></div><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span></div><div class="pc-clock"></div></div>
<div class="dock" id="dock">
<div class="offer" id="offerBanner" role="status" hidden><span id="offerText"></span><button type="button" class="primary sm" id="acceptDraw">Accept draw</button><button type="button" class="sm" id="declineDraw">Decline</button></div>
<div class="play" id="playBar" hidden>
<div class="moverow"><form id="moveForm"><input id="typed" autocomplete="off" spellcheck="false" maxlength="16" placeholder="Type a move (e4, Nf3)" aria-label="Type your move"><button class="primary" type="submit">Play</button></form><label class="check" id="offerRow" title="Offer a draw with my move"><input type="checkbox" id="offerDraw"> Offer draw</label></div>
<p class="sr-only" id="playHint">Drag a piece, or click it and then a highlighted square.</p></div>
<div class="controls" id="controls" hidden><button type="button" id="takeback"><svg class="ic sm"><use href="#i-undo"/></svg><span>Take back</span></button><button type="button" class="danger" id="resign"><svg class="ic sm"><use href="#i-flag"/></svg><span>Resign</span></button></div>
<div class="replaybar" id="replayBar" hidden><div class="rp-nav"><button type="button" class="ghost icon-btn" id="rpFirst" aria-label="First position" title="First position (Home)"><svg class="ic"><use href="#i-first"/></svg></button><button type="button" class="ghost icon-btn" id="rpPrev" aria-label="Previous move" title="Previous move (←)"><svg class="ic"><use href="#i-prev"/></svg></button><span id="rpPos">0 / 0</span><button type="button" class="ghost icon-btn" id="rpNext" aria-label="Next move" title="Next move (→)"><svg class="ic"><use href="#i-next"/></svg></button><button type="button" class="ghost icon-btn" id="rpLast" aria-label="Last position" title="Last position (End)"><svg class="ic"><use href="#i-last"/></svg></button></div><button type="button" class="sm" id="rpAuto" aria-pressed="false" title="Autoplay (Space)"><svg class="ic sm"><use href="#i-play"/></svg><span>Autoplay</span></button><select id="rpSpeed" aria-label="Autoplay speed"><option value="500">0.5 s/move</option><option value="1000" selected>1 s/move</option><option value="2000">2 s/move</option></select><span class="grow"></span><button type="button" class="primary sm" id="rpResume" hidden>Resume game</button><button type="button" class="sm" id="rpClose"><svg class="ic sm"><use href="#i-x"/></svg><span>Close replay</span></button></div>
<div class="banner" id="liveBanner" hidden><span>A live game is still running.</span><button type="button" class="link" id="toLive">Back to live game</button></div>
<div class="notice" id="playNotice" role="alert"></div>
</div>
</section>
<aside class="side-col">
<section class="panel" id="setupPanel" hidden>
<div class="card"><div class="card-head"><h2>New game</h2><span class="hint">Pick who plays, then start.</span></div>
<div class="modes" role="group" aria-label="Quick setups"><button type="button" class="mode" data-preset="white" aria-pressed="false"><span class="mode-ic" aria-hidden="true">&#9812;&#xFE0E;</span><span class="mode-t">Play White</span><span class="mode-d">You move first against an LLM</span></button><button type="button" class="mode" data-preset="black" aria-pressed="false"><span class="mode-ic" aria-hidden="true">&#9818;&#xFE0E;</span><span class="mode-t">Play Black</span><span class="mode-d">An LLM opens, you reply</span></button><button type="button" class="mode" data-preset="llm" aria-pressed="false"><span class="mode-ic" aria-hidden="true"><svg class="ic"><use href="#i-cpu"/></svg></span><span class="mode-t">LLM vs LLM</span><span class="mode-d">Watch two models play</span></button><button type="button" class="mode" data-preset="hot" aria-pressed="false"><span class="mode-ic" aria-hidden="true"><svg class="ic"><use href="#i-users"/></svg></span><span class="mode-t">Two players</span><span class="mode-d">Hot-seat on one board</span></button></div></div>
<form id="keyForm" class="card keybox" hidden><div class="key-title"><svg class="ic"><use href="#i-key"/></svg>OpenRouter API key</div><p class="hint">Needed for OpenRouter models. It stays in this server's memory and is never written to game files. Requests use your OpenRouter credits.</p><div class="keyrow"><input id="api_key" type="password" autocomplete="off" spellcheck="false" placeholder="sk-or-…" maxlength="1024" required aria-label="OpenRouter API key"><button type="submit" class="primary" id="connect">Use key</button></div><div class="notice" id="keyNotice" role="alert" style="margin-top:10px"></div></form>
<div class="keyready" id="keyReady" hidden><svg class="ic sm"><use href="#i-check"/></svg><span>OpenRouter key loaded for this session.</span><button type="button" class="link" id="changeKey">Change</button></div>
<form id="setup" class="stack">
<div class="card">
<div class="side" data-side="White"><div class="side-head"><span class="avatar" aria-hidden="true"></span><h3>White</h3><div class="seg" role="radiogroup" aria-label="White player"><label><input type="radio" name="white_player" value="llm" checked><span><svg class="ic sm"><use href="#i-cpu"/></svg>LLM</span></label><label><input type="radio" name="white_player" value="human"><span><svg class="ic sm"><use href="#i-user"/></svg>Human</span></label></div></div>
<p class="hint" id="whiteHumanNote" hidden>White moves on the board: drag or click a piece, or type a move.</p>
<div class="side-fields"><label id="whiteModelRow">Model ID<input id="white" list="modelList" required placeholder="provider/model, claude-cli/sonnet, local/…" maxlength="200" autocomplete="off" spellcheck="false"><div class="hint" id="whiteHint"></div></label><label id="whiteReasoningRow">Reasoning effort<select id="white_reasoning"><option value="default">Model default</option><option value="none">None</option><option value="minimal">Minimal</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="xhigh">Extra high</option><option value="max">Max</option></select></label></div></div>
<div class="swaprow"><button type="button" class="sm" id="swapBtn"><svg class="ic sm"><use href="#i-swap"/></svg><span>Swap sides</span></button></div>
<div class="side" data-side="Black"><div class="side-head"><span class="avatar" aria-hidden="true"></span><h3>Black</h3><div class="seg" role="radiogroup" aria-label="Black player"><label><input type="radio" name="black_player" value="llm" checked><span><svg class="ic sm"><use href="#i-cpu"/></svg>LLM</span></label><label><input type="radio" name="black_player" value="human"><span><svg class="ic sm"><use href="#i-user"/></svg>Human</span></label></div></div>
<p class="hint" id="blackHumanNote" hidden>Black moves on the board: drag or click a piece, or type a move.</p>
<div class="side-fields"><label id="blackModelRow">Model ID<input id="black" list="modelList" required placeholder="provider/model, claude-cli/sonnet, local/…" maxlength="200" autocomplete="off" spellcheck="false"><div class="hint" id="blackHint"></div></label><label id="blackReasoningRow">Reasoning effort<select id="black_reasoning"><option value="default">Model default</option><option value="none">None</option><option value="minimal">Minimal</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="xhigh">Extra high</option><option value="max">Max</option></select></label></div></div>
<datalist id="modelList"></datalist>
</div>
<details class="card adv" id="advanced"><summary><svg class="ic"><use href="#i-sliders"/></svg>Advanced settings</summary><div class="groups">
<fieldset class="group"><legend>Time</legend><div class="grid2">
<label id="timeControlRow">Time control<select id="time_control"><option value="move">Limit per move</option><option value="clock">Game clock with increment</option></select></label>
<label id="clockMinutesRow" hidden>Minutes per side<input id="clock_minutes" type="number" value="5" min="1" max="180"></label>
<label id="clockIncrementRow" hidden>Increment (seconds per move)<input id="clock_increment" type="number" value="3" min="0" max="60"></label>
<label id="llmSecondsRow">Seconds per LLM turn<input id="turn_seconds" type="number" value="120" min="1" max="600" required></label>
<label id="humanSecondsRow">Seconds per human turn (0 = untimed)<input id="human_seconds" type="number" value="0" min="0" max="3600" required></label></div></fieldset>
<fieldset class="group"><legend>Model requests</legend><div class="grid2">
<label id="tokensRow">Tokens per request<input id="max_tokens" type="number" value="8192" min="64" max="32768" required></label>
<label class="full" id="promptRow">Prompt style<select id="prompt_style"><option value="rich" selected>Rich: board diagram and numbered moves (recommended)</option><option value="classic">Classic: the v1.0–v1.3 prompt, to compare with older games</option></select></label>
<label class="check full" id="constrainRow"><input type="checkbox" id="constrain_moves"> Legal moves only: constrain OpenRouter answers with structured outputs (models that support it; other models are unaffected)</label>
<label class="check full" id="streamRow"><input type="checkbox" id="stream_reasoning" checked> Stream reasoning live (OpenRouter models; the Claude and Codex CLIs always stream)</label></div></fieldset>
<fieldset class="group"><legend>Position &amp; rules</legend><div class="grid2">
<label>Move cap (0 = none)<input id="max_moves" type="number" value="0" min="0" max="1000" required></label>
<label class="full">Start position (FEN, optional)<input id="start_fen" maxlength="100" placeholder="Empty: the standard starting position" autocomplete="off" spellcheck="false"></label>
<label class="check full" id="takebacksRow"><input type="checkbox" id="takebacks" checked> Allow takebacks</label></div></fieldset>
<p class="hint">Higher reasoning effort usually needs more tokens and a longer turn. LLM retries share one turn deadline. Claimable draws are accepted automatically.</p></div></details>
<div class="startbar"><button class="primary lg" id="startBtn" type="submit"><svg class="ic"><use href="#i-play"/></svg><span>Start game</span></button><button type="button" id="anywayBtn" hidden>Start anyway</button></div>
<p class="hint" id="fenNote" hidden>Starts from the custom position in Advanced settings.</p>
<div class="notice" id="setupNotice" role="alert"></div></form>
</section>
<section class="panel" id="gamePanel" hidden>
<div class="card result" id="resultBox" hidden><div class="result-head"><span class="result-badge" id="resultBadge" aria-hidden="true"></span><div><b id="resultTitle"></b><p id="resultReason"></p></div></div><div class="row"><button class="primary" type="button" id="rematch"><svg class="ic sm"><use href="#i-refresh"/></svg><span>Rematch</span></button><button type="button" id="rematchSwap"><svg class="ic sm"><use href="#i-swap"/></svg><span>Rematch, swap colours</span></button><button type="button" id="newSetup">New setup</button><button type="button" class="primary" id="resumeBtn" hidden>Resume game</button></div></div>
<p class="event" id="eventLine" hidden><svg class="ic sm"><use href="#i-trophy"/></svg><span id="eventText"></span></p>
<div class="slot" id="thinkSlotGame"><section class="card thinking" id="thinkBox" hidden><div class="card-head"><div class="th-title"><svg class="ic sm"><use href="#i-bubble"/></svg><h3 id="thinkTitle">Reasoning</h3></div><span class="live-pill">Live</span></div><pre id="thinkText"></pre></section></div>
<div class="card"><div class="card-head"><h2>Moves</h2><button type="button" class="danger sm" id="stop" hidden><svg class="ic sm"><use href="#i-stop"/></svg><span>Stop game</span></button></div><div class="moves" id="moves" aria-label="Move list"></div><div class="totals" id="totals"></div></div>
<div class="card" id="reviewBox" hidden><div class="card-head"><h2>Game review</h2><button type="button" class="sm" id="reviewRun"><svg class="ic sm"><use href="#i-search"/></svg><span>Review with Stockfish</span></button></div><div class="review-sum" id="reviewSummary"></div></div>
<div class="actions"><button type="button" id="reviewBtn"><svg class="ic sm"><use href="#i-replay"/></svg><span>Replay step by step</span></button><button type="button" id="pgn" title="Download PGN"><svg class="ic sm"><use href="#i-download"/></svg><span>PGN</span></button><button type="button" id="json" title="Download JSON"><svg class="ic sm"><use href="#i-download"/></svg><span>JSON</span></button></div>
<details class="card adv"><summary><span>LLM requests (<span id="reqCount">0</span>)</span></summary><div class="reqwrap"><table><thead><tr><th>Ply</th><th>Side</th><th>Try</th><th>Time</th><th>Tokens</th><th>Credits</th><th>Result</th></tr></thead><tbody id="reqRows"></tbody></table></div></details>
<div class="notice" id="gameNotice" role="alert"></div>
</section>
<section class="panel" id="tournamentPanel" hidden>
<div class="card" id="tnSetup"><div class="card-head"><h2>Knockout tournament</h2></div>
<p class="hint">Pick 2 to 16 LLMs. They play a single-elimination bracket on the main board, one game at a time, until one champion is left. Seeds follow the list order.</p>
<label style="margin-top:14px">Name<input id="tnName" maxlength="60" placeholder="Knockout of N"></label>
<div class="entrants" id="entrants"></div>
<div class="row"><button type="button" class="sm" id="tnAdd"><svg class="ic sm"><use href="#i-plus"/></svg><span>Add participant</span></button><button type="button" class="sm" id="tnShuffle"><svg class="ic sm"><use href="#i-shuffle"/></svg><span>Shuffle seeds</span></button></div>
<div class="grid2" style="margin-top:16px"><label>Games per match<select id="tnGames"><option value="1">1 game, Armageddon if drawn</option><option value="2">2 games with colours swapped, Armageddon if tied</option></select></label><label>Move cap per game (0 = none)<input id="tnCap" type="number" value="150" min="0" max="1000"></label></div>
<p class="hint" style="margin-top:12px">Armageddon is one extra game where a draw counts as a win for Black; the lower seed plays Black. A game that reaches the move cap counts as a draw. Turn time, tokens, prompt style and live reasoning come from New game, Advanced settings.</p>
<div class="startbar" style="margin-top:16px"><button class="primary lg" type="button" id="tnStart"><svg class="ic"><use href="#i-trophy"/></svg><span>Start tournament</span></button></div></div>
<div class="card" id="tnLive" hidden><div class="tn-head"><div><h2 id="tnTitle"></h2><p class="hint" id="tnStatus"></p></div><div class="row"><button type="button" class="sm" id="tnPause"><svg class="ic sm"><use href="#i-pause"/></svg><span>Pause after this game</span></button><button type="button" class="primary sm" id="tnContinue"><svg class="ic sm"><use href="#i-play"/></svg><span>Continue</span></button><button type="button" class="danger sm" id="tnAbandon">Abandon</button><button type="button" class="sm" id="tnNew"><svg class="ic sm"><use href="#i-plus"/></svg><span>New tournament</span></button></div></div>
<div class="champion" id="tnChampion" hidden><svg class="ic"><use href="#i-trophy"/></svg><span id="tnChampionText"></span></div><div class="bracket" id="bracket" aria-label="Bracket"></div></div>
<div class="notice" id="tnNotice" role="alert"></div>
</section>
<section class="panel" id="libraryPanel" hidden>
<div class="stack" id="replayBox" hidden>
<div class="card"><div class="rp-head"><button type="button" class="ghost sm" id="rpClose2"><svg class="ic sm"><use href="#i-prev"/></svg><span>Back to library</span></button></div><h2 id="replayTitle">Replay</h2><p class="hint" id="replayMeta"></p></div>
<div class="slot" id="thinkSlotReplay"></div>
<div class="card"><div class="card-head"><h2>Moves</h2><span class="hint">← → Home End · Space plays</span></div><div class="moves" id="replayMoves" aria-label="Replay moves"></div></div>
<div class="card"><div class="card-head"><h2>Game review</h2><button type="button" class="sm" id="rpReview"><svg class="ic sm"><use href="#i-search"/></svg><span>Review with Stockfish</span></button></div><div class="review-sum" id="rpReviewSummary"></div></div>
</div>
<div class="stack" id="libLists">
<div class="card"><div class="card-head"><h2>Leaderboard</h2><button type="button" class="sm" id="libRefresh"><svg class="ic sm"><use href="#i-refresh"/></svg><span>Refresh</span></button></div>
<div class="filters" id="lbFilters"><select id="lbStyle" aria-label="Prompt style filter"></select><select id="lbBackend" aria-label="Backend filter"></select><select id="lbEvent" aria-label="Tournament filter"></select></div>
<div class="tablewrap"><table><thead><tr><th>Player</th><th>Elo</th><th>Rated</th><th>W-D-L</th><th>Score</th><th>Accuracy</th><th>??/game</th><th>Invalid</th><th>Credits/game</th><th>s/move</th></tr></thead><tbody id="lbRows"></tbody></table></div>
<p class="hint foot">From the saved games in this app's data folder; demo games are excluded. Elo starts at 1500 (K = 32), so a few games say little. Invalid = share of a model's answers that were not a legal move.</p></div>
<div class="card"><div class="card-head"><h2>Saved games</h2><span class="hint">Click a game to replay it</span></div>
<div class="tablewrap"><table><thead><tr><th>Date</th><th>White</th><th>Black</th><th>Result</th><th>Moves</th></tr></thead><tbody id="gameRows"></tbody></table></div></div>
</div>
<div class="notice" id="libNotice" role="alert"></div>
</section>
</aside></main>
<script>
const token='__TOKEN__';const $=id=>document.getElementById(id);
const SIDES=['white','black'],NUMS=['turn_seconds','human_seconds','max_moves','max_tokens'];
const PRESETS={white:['human','llm'],black:['llm','human'],llm:['llm','llm'],hot:['human','human']};
const SVGNS='http://www.w3.org/2000/svg';
let current=null,receivedAt=0,lastBoard='',lastMoves='',lastAttempts='',lastReview='',initialized=false,selected=null,promo=null,turnKey='',view=null,catalog=new Map(),catalogError=null,keyEditing=false,pendingBody=null,drag=null,boardMoved=false;
const cap=t=>t.charAt(0).toUpperCase()+t.slice(1);
const say=(id,text)=>{$(id).textContent=text||'';};
// A button's visible label lives in its <span>, next to its icon.
function label(button,text){const s=button.querySelector('span');(s||button).textContent=text;}
function setIcon(el,href){const u=el.querySelector('use');if(u)u.setAttribute('href',href);}
async function api(path,body){const r=await fetch(path,{method:body===undefined?'GET':'POST',headers:{'X-Arena-Token':token,'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});if(!r.ok){let e={};try{e=await r.json();}catch(_){}const err=new Error(e.error||'Request failed');err.code=e.code;throw err;}return r;}
async function refresh(){try{render(await(await api('/api/state')).json());}catch(e){}}

/* Theme: System follows the OS; Light and Dark override it. */
const THEMES=['system','light','dark'],THEME_ICON={system:'#i-monitor',light:'#i-sun',dark:'#i-moon'};
let theme='system';try{theme=localStorage.getItem('llmchess.theme')||'system';}catch(e){}if(!THEMES.includes(theme))theme='system';
function applyTheme(){const root=document.documentElement;if(theme==='system')delete root.dataset.theme;else root.dataset.theme=theme;const b=$('themeBtn'),t='Theme: '+cap(theme)+'. Click to change.';setIcon(b,THEME_ICON[theme]);b.title=t;b.setAttribute('aria-label',t);}
$('themeBtn').onclick=()=>{theme=THEMES[(THEMES.indexOf(theme)+1)%THEMES.length];try{localStorage.setItem('llmchess.theme',theme);}catch(e){}applyTheme();};
applyTheme();

/* New game form */
function player(side){return document.querySelector('input[name="'+side+'_player"]:checked').value;}
function setPlayer(side,value){document.querySelector('input[name="'+side+'_player"][value="'+value+'"]').checked=true;}
const isCli=id=>/^(claude|codex)-cli\//.test((id||'').trim()),isLocal=id=>/^local\//.test((id||'').trim());
function needsKey(){return SIDES.some(s=>player(s)==='llm'&&!isCli($(s).value)&&!isLocal($(s).value));}
function money(v){return v===null||v===undefined?'?':v===0?'free':'$'+(v<1?v.toFixed(3):v.toFixed(2));}
function modelHint(side){const id=$(side).value.trim(),m=catalog.get(id)||catalog.get(id.split(':')[0]),sel=$(side+'_reasoning');let text='';
if(m&&m.local)text=m.name+' · runs on your local model server; no key or credits';
else if(m&&m.subscription)text=m.name+' · uses your subscription login on this computer; no OpenRouter key or credits';
else if(m)text=m.name+' · '+money(m.prompt_per_m)+' in / '+money(m.completion_per_m)+' out per 1M tokens'+(m.context?' · '+Math.round(m.context/1000)+'k context':'')+(m.reasoning?' · reasoning':' · no reasoning controls')+(m.structured?' · structured outputs':'');
else if(isLocal(id))text='Local model: needs your OpenAI-compatible server (Ollama by default) running. See --local-url.';
else if(isCli(id))text='Needs the '+(id.trim().startsWith('claude')?'Claude Code CLI (claude)':'Codex CLI (codex)')+' installed and logged in on this computer.';
else if(id&&catalog.size)text='Not in OpenRouter\'s model list. Check the ID.';else if(id&&catalogError)text=catalogError;
say(side+'Hint',text);for(const o of sel.options)o.disabled=!!(m&&o.value!=='default'&&(!m.reasoning||(m.efforts&&!m.efforts.includes(o.value))));if(sel.selectedOptions[0]&&sel.selectedOptions[0].disabled)sel.value='default';}
function syncSetup(){for(const side of SIDES){const human=player(side)==='human';$(side+'ModelRow').hidden=human;$(side+'ReasoningRow').hidden=human;$(side+'HumanNote').hidden=!human;$(side).required=!human;modelHint(side);}
const anyLlm=SIDES.some(s=>player(s)==='llm'),human=SIDES.some(s=>player(s)==='human');
for(const id of ['llmSecondsRow','tokensRow','promptRow','streamRow','constrainRow'])$(id).hidden=!anyLlm;for(const id of ['humanSecondsRow','takebacksRow'])$(id).hidden=!human;
const clock=$('time_control').value==='clock';$('clockMinutesRow').hidden=$('clockIncrementRow').hidden=!clock;if(clock)$('llmSecondsRow').hidden=$('humanSecondsRow').hidden=true;
for(const g of document.querySelectorAll('#advanced .group'))g.hidden=[...g.querySelectorAll('.grid2>label')].every(l=>l.hidden);
const combo=player('white')+','+player('black');for(const b of document.querySelectorAll('[data-preset]'))b.setAttribute('aria-pressed',String(PRESETS[b.dataset.preset].join()===combo));
$('fenNote').hidden=!$('start_fen').value.trim();keyUI();}
function keyUI(){const s=current;if(!s)return;const need=!s.demo&&needsKey();$('keyForm').hidden=!need||(s.key_ready&&!keyEditing);$('keyReady').hidden=!need||!s.key_ready||keyEditing;$('startBtn').disabled=!s.can_start||(need&&!s.key_ready);}
async function loadCatalog(){try{const d=await(await api('/api/models')).json();catalogError=d.error;catalog=new Map(d.models.map(m=>[m.id,m]));$('modelList').replaceChildren(...d.models.map(m=>{const o=document.createElement('option');o.value=m.id;o.label=m.name;return o;}));}catch(e){catalogError='Model list unavailable.';}for(const side of SIDES)modelHint(side);}
function initForm(s){const c=s.config;for(const side of SIDES){if(c[side+'_player'])setPlayer(side,c[side+'_player']);if(c[side+'_player']==='llm'&&c[side])$(side).value=c[side];else if(s.demo)$(side).value='demo/random-legal';if(c[side+'_reasoning'])$(side+'_reasoning').value=c[side+'_reasoning'];}
for(const k of NUMS)if(c[k]!==undefined)$(k).value=c[k];if(c.takebacks!==undefined)$('takebacks').checked=c.takebacks;if(c.stream_reasoning!==undefined)$('stream_reasoning').checked=c.stream_reasoning;if(c.constrain_moves!==undefined)$('constrain_moves').checked=c.constrain_moves;if(c.time_control)$('time_control').value=c.time_control;if(c.clock_seconds)$('clock_minutes').value=Math.max(1,Math.round(c.clock_seconds/60));if(c.clock_increment!==undefined)$('clock_increment').value=c.clock_increment;if(c.prompt_style)$('prompt_style').value=c.prompt_style;if('start_fen' in c)$('start_fen').value=c.start_fen||'';syncSetup();}
const timeBody=()=>({constrain_moves:$('constrain_moves').checked,time_control:$('time_control').value,clock_seconds:Math.round(Number($('clock_minutes').value)*60),clock_increment:$('clock_increment').value});
function setupBody(){const b={...timeBody(),stream_reasoning:$('stream_reasoning').checked,takebacks:$('takebacks').checked,prompt_style:$('prompt_style').value,start_fen:$('start_fen').value.trim()};for(const side of SIDES){b[side+'_player']=player(side);b[side]=$(side).value.trim();b[side+'_reasoning']=$(side+'_reasoning').value;}for(const k of NUMS)b[k]=$(k).value;return b;}
function rematchBody(swap){const c=current.config,b={constrain_moves:!!c.constrain_moves,time_control:c.time_control||'move',clock_seconds:c.clock_seconds||300,clock_increment:c.clock_increment||0,stream_reasoning:!!c.stream_reasoning,takebacks:c.takebacks!==false,prompt_style:c.prompt_style||'classic',start_fen:c.start_fen||'',skip_model_check:true};for(const k of NUMS)b[k]=c[k];
for(const side of SIDES){const from=swap?(side==='white'?'black':'white'):side;b[side+'_player']=c[from+'_player']||'llm';if(b[side+'_player']==='llm'){b[side]=c[from];b[side+'_reasoning']=c[from+'_reasoning']||'default';}}return b;}
async function startGame(body,noticeId){say(noticeId,'');$('anywayBtn').hidden=true;try{await api('/api/start',body);if(replay)closeReplay(null);view='game';say('playNotice','');await refresh();}catch(e){say(noticeId,e.message);if(e.code==='unknown_model'){pendingBody=Object.assign({},body,{skip_model_check:true});$('anywayBtn').hidden=noticeId!=='setupNotice';}}}

/* Board: coordinates inside the edge squares, move targets, click and drag */
function squareOf(el){const rect=el&&el.closest?el.closest('rect.square'):null;return rect?[...rect.classList].find(c=>/^[a-h][1-8]$/.test(c))||null:null;}
function rectFor(sq){return $('board').querySelector('rect.square.'+sq);}
const num=(el,a)=>parseFloat(el.getAttribute(a));
function addCoords(svg){const rects=[...svg.querySelectorAll('rect.square')];if(!rects.length)return;const minX=Math.min(...rects.map(r=>num(r,'x'))),maxY=Math.max(...rects.map(r=>num(r,'y'))),frag=document.createDocumentFragment();
for(const r of rects){const sq=squareOf(r);if(!sq)continue;const x=num(r,'x'),y=num(r,'y'),size=num(r,'width'),fill=r.classList.contains('light')?'#5f7b6e':'#eef0e6';
const add=(text,tx,ty,anchor)=>{const t=document.createElementNS(SVGNS,'text');t.setAttribute('x',tx);t.setAttribute('y',ty);t.setAttribute('font-size',size*.2);t.setAttribute('font-weight','700');t.setAttribute('font-family','system-ui,sans-serif');t.setAttribute('fill',fill);if(anchor)t.setAttribute('text-anchor',anchor);t.textContent=text;frag.append(t);};
if(x===minX)add(sq[1],x+size*.07,y+size*.25);if(y===maxY)add(sq[0],x+size*.93,y+size*.93,'end');}
rects[rects.length-1].after(frag);}
function paintBoard(svg){$('board').innerHTML=svg;boardMoved=false;drag=null;$('board').classList.remove('dragging');const el=$('board').querySelector('svg');if(el)addCoords(el);}
function occupied(fen){const occ=new Set();(fen||'').split(' ')[0].split('/').forEach((row,i)=>{let f=0;for(const ch of row){if(/\d/.test(ch))f+=Number(ch);else{occ.add('abcdefgh'[f]+(8-i));f++;}}});return occ;}
function targetsOf(sq){return current&&sq?[...new Set(current.legal_moves.filter(u=>u.startsWith(sq)).map(u=>u.slice(2,4)))]:[];}
const liveBoard=()=>!replay&&!!(current&&current.human_to_move);
function decorate(){const svg=$('board').querySelector('svg');if(!svg)return;svg.querySelectorAll('[data-deco]').forEach(e=>e.remove());svg.querySelectorAll('rect.square').forEach(r=>{r.style.fill='';r.classList.remove('target','movable');});
const live=liveBoard();$('board').classList.toggle('interactive',live);if(!live)return;
for(const u of current.legal_moves){const r=rectFor(u.slice(0,2));if(r)r.classList.add('movable');}
if(!selected)return;const from=rectFor(selected);if(from)from.style.fill='#9fc27a';const occ=occupied(current.fen);
for(const to of targetsOf(selected)){const r=rectFor(to);if(!r)continue;r.classList.add('target');const size=num(r,'width'),c=document.createElementNS(SVGNS,'circle');c.setAttribute('cx',num(r,'x')+size/2);c.setAttribute('cy',num(r,'y')+size/2);
if(occ.has(to)){c.setAttribute('r',size*.43);c.setAttribute('fill','none');c.setAttribute('stroke','rgba(16,37,25,.42)');c.setAttribute('stroke-width',size*.09);}else{c.setAttribute('r',size*.16);c.setAttribute('fill','rgba(16,37,25,.42)');}
c.setAttribute('data-deco',to);svg.append(c);}}
function clearSelection(repaint){selected=null;promo=null;$('promotion').hidden=true;if(repaint&&boardMoved&&current&&!replay){paintBoard(current.svg);lastBoard=current.svg;}decorate();}
async function act(path,body){say('playNotice','');try{await api(path,body);clearSelection(false);await refresh();return true;}catch(e){say('playNotice',e.message);clearSelection(true);return false;}}
async function play(move){if(await act('/api/move',{move,offer_draw:$('offerDraw').checked})){$('typed').value='';$('offerDraw').checked=false;}}
const GLYPHS={White:{q:'♛',r:'♜',b:'♝',n:'♞'},Black:{q:'♛',r:'♜',b:'♝',n:'♞'}};
function showPromotion(){const white=current.active==='White';document.querySelectorAll('#promotion [data-piece]').forEach(b=>{const g=b.querySelector('.glyph');g.textContent=GLYPHS[current.active][b.dataset.piece]+'︎';g.className='glyph '+(white?'w':'b');});$('promotion').hidden=false;$('promotion').querySelector('[data-piece]').focus();}
function tryMove(from,to){const matches=current.legal_moves.filter(u=>u.slice(0,4)===from+to);if(matches.length===1){play(matches[0]);return true;}if(matches.length>1){promo=from+to;showPromotion();return true;}return false;}
function pieceAt(svg,sq){const r=rectFor(sq);if(!r)return null;const x=num(r,'x'),y=num(r,'y');return [...svg.querySelectorAll('use')].find(u=>{const m=/translate\(\s*([-\d.]+)[ ,]+([-\d.]+)\s*\)/.exec(u.getAttribute('transform')||'');return m&&Math.abs(Number(m[1])-x)<.5&&Math.abs(Number(m[2])-y)<.5;})||null;}
function svgPoint(svg,e){const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;return pt.matrixTransform(svg.getScreenCTM().inverse());}
function endDrag(restore){const d=drag;drag=null;$('board').classList.remove('dragging');if(d&&d.moved&&restore&&d.piece&&d.piece.isConnected){d.piece.setAttribute('transform',d.orig);d.next?d.next.before(d.piece):d.piece.parentNode.append(d.piece);}return d;}
$('board').addEventListener('pointerdown',e=>{if(!liveBoard()||promo||e.button>0)return;const sq=squareOf(e.target);if(!sq)return;e.preventDefault();
if(selected&&sq!==selected&&targetsOf(selected).includes(sq)){tryMove(selected,sq);return;}
if(!current.legal_moves.some(u=>u.startsWith(sq))){selected=null;decorate();return;}
const was=selected===sq;selected=sq;decorate();const svg=$('board').querySelector('svg'),piece=pieceAt(svg,sq);
drag={sq,was,svg,piece,orig:piece&&piece.getAttribute('transform'),next:piece&&piece.nextSibling,x:e.clientX,y:e.clientY,id:e.pointerId,moved:false};try{$('board').setPointerCapture(e.pointerId);}catch(_){}});
$('board').addEventListener('pointermove',e=>{const d=drag;if(!d||e.pointerId!==d.id)return;if(!d.moved&&Math.hypot(e.clientX-d.x,e.clientY-d.y)<5)return;if(!d.piece||!d.piece.isConnected){drag=null;return;}
if(!d.moved){d.moved=true;d.svg.append(d.piece);$('board').classList.add('dragging');}const p=svgPoint(d.svg,e),size=num(rectFor(d.sq),'width');d.piece.setAttribute('transform','translate('+(p.x-size/2)+', '+(p.y-size/2)+')');});
$('board').addEventListener('pointerup',e=>{const d=drag;if(!d||e.pointerId!==d.id)return;
if(d.moved){const to=squareOf(document.elementFromPoint(e.clientX,e.clientY));if(to&&to!==d.sq&&targetsOf(d.sq).includes(to)){endDrag(false);const r=rectFor(to);if(d.piece&&r)d.piece.setAttribute('transform','translate('+num(r,'x')+', '+num(r,'y')+')');boardMoved=true;tryMove(d.sq,to);return;}endDrag(true);return;}
endDrag(false);if(d.was){selected=null;decorate();}});
$('board').addEventListener('pointercancel',()=>endDrag(true));

/* Player cards, clocks, review */
function fmt(sec){sec=Math.max(0,sec);if(sec<60)return sec.toFixed(1)+'s';const m=Math.floor(sec/60),r=Math.floor(sec%60);return m+':'+String(r).padStart(2,'0');}
function tokensOf(a){const u=(a.response||{}).usage||{};return (u.prompt_tokens||0)+(u.completion_tokens||0);}
const winnerOf=result=>result==='1-0'?'White':result==='0-1'?'Black':null;
function card(pos,side,s){const el=$(pos+'Card'),Side=cap(side),type=s.player_types[side],t=(s.usage_totals||{})[Side];const active=s.status==='running'&&s.active===Side;
el.classList.toggle('active',active);el.classList.toggle('thinking',active&&type==='llm');el.classList.toggle('winner',!!s.id&&s.status!=='running'&&winnerOf(s.result)===Side);el.dataset.side=Side;
if(!active){const c=el.querySelector('.pc-clock');c.textContent=s.clocks&&s.id?fmt(s.clocks[Side]):'';c.className='pc-clock up';}
const name=s.config[side]||(type==='human'?'Human':Side),n=el.querySelector('.pc-name');n.textContent=name;n.title=name;
let sub=Side+' · '+(type==='human'?'Human':'LLM');if(type==='llm'&&t&&t.requests)sub+=' · '+(t.prompt_tokens+t.completion_tokens).toLocaleString()+' tokens · '+t.cost.toFixed(4)+' credits';el.querySelector('.pc-sub').textContent=sub;}
let reviews={};
function marksOf(review,count){return review&&review.moves.length===count?review.moves.map(m=>m.mark):null;}
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function renderReview(box,review,engineOn){box.replaceChildren();
if(!review){box.append(el('p','hint',engineOn?'Stockfish flags weak moves with ?!, ? or ?? and rates how well each side played.':'Install Stockfish to review games (see the README).'));return;}
for(const k of ['White','Black']){const x=review.sides[k],row=el('div','rv-side');row.append(el('span','rv-name',k));
if(x.accuracy===null){row.append(el('span','hint','not enough evaluated positions'));box.append(row);continue;}
const acc=el('div','rv-acc');acc.append(el('b','',x.accuracy+'%'),el('span','','accuracy'));if(x.acpl!==null)acc.append(el('em','','avg centipawn loss '+x.acpl));
const meter=el('div','meter'),fill=el('i');fill.style.width=Math.max(0,Math.min(100,x.accuracy))+'%';meter.append(fill);
const marks=el('div','rv-marks');for(const [sym,cls,count] of [['?!','inacc',x.inaccuracies],['?','mist',x.mistakes],['??','blun',x.blunders]]){const chip=el('span','mchip');chip.append(el('span','mark '+cls,sym),document.createTextNode(String(count)));chip.title={'?!':'Inaccuracies','?':'Mistakes','??':'Blunders'}[sym];marks.append(chip);}
row.append(acc,el('span'),meter,el('span'),marks);box.append(row);}
if(!review.complete)box.append(el('p','hint','Some positions could not be evaluated.'));}
async function runReview(id,noticeId,button){say(noticeId,'');button.disabled=true;label(button,'Reviewing…');
try{const review=(await(await api('/api/review'+(id?'?id='+encodeURIComponent(id):''))).json()).review;reviews[id||current.id]=review;lastMoves='';lastReview='';refreshViews();}catch(e){say(noticeId,e.message);}finally{button.disabled=false;label(button,'Review with Stockfish');}}
function fillMoves(box,moves,startFen,emptyText,highlight,onPick,marks){box.replaceChildren();
if(!moves.length){box.append(el('div','empty',emptyText));return;}
const first=moves[0].side==='Black';const cells=first?[null,...moves]:moves.slice();const startNo=startFen?parseInt(startFen.split(' ')[5],10)||1:1;
for(let i=0;i<cells.length;i+=2){box.append(el('div','n',(startNo+i/2)+'.'));
for(const move of [cells[i],cells[i+1]]){const d=el('div','mv');if(move){const index=moves.indexOf(move);d.textContent=move.san+(move.offer_draw?' (=)':'');if(marks&&marks[index]){d.append(el('span','mark '+{'?!':'inacc','?':'mist','??':'blun'}[marks[index]],marks[index]));}d.title=(move.model||'')+' · '+move.uci+(move.offer_draw?' · draw offered':'');d.append(el('small','',(typeof move.seconds==='number'?move.seconds.toFixed(1):'?')+'s'));if(index===highlight)d.classList.add('last');
if(onPick){d.classList.add('clickable');d.tabIndex=0;d.onclick=()=>onPick(index+1);d.onkeydown=e=>{if(e.key==='Enter')onPick(index+1);};}}else d.textContent=i===0&&first?'…':'';box.append(d);}}
const mark=box.querySelector('.last');if(onPick&&mark){const top=mark.offsetTop-box.offsetTop;if(top<box.scrollTop||top>box.scrollTop+box.clientHeight-mark.offsetHeight)box.scrollTop=top-box.clientHeight/2;}else if(!onPick)box.scrollTop=box.scrollHeight;}
let selectedPly=null,lastGameId=null,reasoningCache={},lastTourney='',tourney=null,tnEditing=false,entrants=[{model:'',effort:'default'},{model:'',effort:'default'}];
let prefs={reasoning:true,evalHuman:false,evalAuto:true};try{Object.assign(prefs,JSON.parse(localStorage.getItem('llmchess.view')||'{}'));}catch(e){}
function savePrefs(){try{localStorage.setItem('llmchess.view',JSON.stringify(prefs));}catch(e){}}
function pickMove(ply){selectedPly=selectedPly===ply?null:ply;lastMoves='';if(current)render(current);}
function renderMoves(s){const marks=marksOf(reviews[s.id],s.moves.length);const signature=JSON.stringify(s.moves)+':'+selectedPly+':'+JSON.stringify(marks);if(signature===lastMoves)return;lastMoves=signature;fillMoves($('moves'),s.moves,s.config.start_fen,s.id?'No moves yet.':'Moves will appear here.',selectedPly?selectedPly-1:s.moves.length-1,s.moves.length?pickMove:null,marks);}

/* Reasoning: beside the board for live games, in the replay panel for replays */
const NO_REASONING='No reasoning was returned for this move. Many models keep their reasoning hidden; try a reasoning model or set a reasoning effort.';
const hasLlm=c=>!!c&&(c.white_player!=='human'||c.black_player!=='human');
const humanGame=()=>replay?[replay.record.config.white_player,replay.record.config.black_player].includes('human'):!!current&&Object.values(current.player_types).includes('human');
function setThink(title,text,live){say('thinkTitle',title);$('thinkTitle').title=title;$('thinkBox').classList.toggle('live',!!live);const pre=$('thinkText');if(pre.textContent!==text){const bottom=pre.scrollHeight-pre.scrollTop-pre.clientHeight<24;pre.textContent=text;if(live&&bottom)pre.scrollTop=pre.scrollHeight;}}
async function reasoningFor(s,ply){const key=s.id+':'+ply;if(!(key in reasoningCache)){try{reasoningCache[key]=(await(await api('/api/reasoning?ply='+ply)).json()).reasoning||'';}catch(e){return '';}}return reasoningCache[key];}
function placeThink(){const slot=$(replay?'thinkSlotReplay':'thinkSlotGame'),box=$('thinkBox');if(box.parentNode!==slot)slot.append(box);}
async function renderThinking(s){const box=$('thinkBox');placeThink();
if(replay){const rec=replay.record,show=prefs.reasoning&&hasLlm(rec.config);box.hidden=!show;if(!show)return;const m=replay.ply?rec.moves[replay.ply-1]:null;
setThink(m?m.side+' · '+m.san+(m.model?' · '+m.model:''):'Reasoning',m?(m.reasoning||(m.player==='human'?'Human move.':NO_REASONING)):'Step through the game to see the reasoning behind each move.');return;}
if(!s)return;const show=prefs.reasoning&&!!s.id&&hasLlm(s.config);box.hidden=!show;if(!show)return;const side=s.active.toLowerCase();
if(selectedPly===null&&s.thinking){setThink(s.thinking.side+' ('+s.thinking.model+') is thinking…',s.thinking.text,true);return;}
if(selectedPly===null&&s.status==='running'&&s.player_types[side]==='llm'){setThink(s.active+' ('+s.config[side]+') is thinking…',s.config.stream_reasoning||isCli(s.config[side])?'Waiting for the first reasoning tokens…':'Live reasoning is off for this game; the reasoning appears here when the move arrives.',true);return;}
let ply=selectedPly;if(ply===null)for(let i=s.moves.length-1;i>=0;i--)if(s.moves[i].player==='llm'){ply=i+1;break;}
if(!ply||!s.moves[ply-1]){setThink('Reasoning','The models\' reasoning will appear here.');return;}
const m=s.moves[ply-1],title=m.side+' · '+m.san+' · '+m.model;if(!m.has_reasoning){setThink(title,m.player==='human'?'Human move.':NO_REASONING);return;}
const text=await reasoningFor(s,ply);if(current&&current.id===s.id&&!replay)setThink(title,text||NO_REASONING);}

/* Evaluation bar */
function evalWanted(engine){return !!(engine&&engine.available)&&(humanGame()?prefs.evalHuman:prefs.evalAuto);}
function setEval(ev,orientation,show){const bar=$('evalBar');bar.hidden=!show;if(!show)return;bar.classList.toggle('flipped',orientation==='black');const lab=$('evalLabel');
if(!ev){lab.textContent='…';return;}const pct=Math.max(0,Math.min(100,ev.white_win)),whiteAhead=pct>=50;$('evalFill').style.height=pct+'%';lab.textContent=ev.label;
lab.className=(whiteAhead!==(orientation==='black')?'low':'high')+(whiteAhead?' on-white':' on-black');bar.title='Stockfish: '+ev.label+' · White '+Math.round(pct)+'%';}
function syncChips(){const ok=!!(current&&current.engine&&current.engine.available);$('chipEval').hidden=!ok;$('chipEval').setAttribute('aria-pressed',String(ok&&(humanGame()?prefs.evalHuman:prefs.evalAuto)));$('chipEval').title=humanGame()?'Engine help in a game with a human: off by default':'Stockfish evaluation bar';$('chipReasoning').setAttribute('aria-pressed',String(prefs.reasoning));}
function refreshViews(){syncChips();if(replay)showReplay();else if(current)render(current);}

/* Tournament */
function roundName(n){return n===1?'Final':n===2?'Semifinals':n===4?'Quarterfinals':'Round of '+n*2;}
function renderEntrants(){const box=$('entrants');box.replaceChildren();entrants.forEach((e,i)=>{const row=el('div','entrant');const seed=el('span','seed','#'+(i+1));
const input=document.createElement('input');input.setAttribute('list','modelList');input.placeholder='provider/model or claude-cli/sonnet';input.maxLength=200;input.value=e.model;input.autocomplete='off';input.spellcheck=false;input.setAttribute('aria-label','Participant '+(i+1)+' model');input.oninput=()=>{e.model=input.value;};
const sel=$('white_reasoning').cloneNode(true);sel.removeAttribute('id');for(const o of sel.options)o.disabled=false;sel.value=e.effort;sel.setAttribute('aria-label','Participant '+(i+1)+' reasoning effort');sel.onchange=()=>{e.effort=sel.value;};
const remove=el('button','ghost icon-btn');remove.type='button';remove.innerHTML='<svg class="ic sm"><use href="#i-x"/></svg>';remove.disabled=entrants.length<=2;remove.setAttribute('aria-label','Remove participant '+(i+1));remove.title='Remove';remove.onclick=()=>{entrants.splice(i,1);renderEntrants();};row.append(seed,input,sel,remove);box.append(row);});$('tnAdd').disabled=entrants.length>=16;}
async function loadTournament(){try{tourney=(await(await api('/api/tournament')).json()).tournament;}catch(e){}renderTournament();}
async function tnAction(path,body){say('tnNotice','');try{await api('/api/tournament/'+path,body||{});tnEditing=false;await loadTournament();await refresh();}catch(e){say('tnNotice',e.message);}}
function renderTournament(){const t=tourney,live=!!t&&!tnEditing;$('tnSetup').hidden=live;$('tnLive').hidden=!live;if(!live)return;
const active=['running','paused'].includes(t.status);say('tnTitle',t.name);say('tnStatus',{running:'Running',paused:'Paused',finished:'Finished',abandoned:'Abandoned'}[t.status]+(t.message?' · '+t.message:''));
$('tnPause').hidden=t.status!=='running';$('tnContinue').hidden=t.status!=='paused';$('tnAbandon').hidden=!active;$('tnNew').hidden=active;
const seeds={};for(const e of t.participants)seeds[e.seed]=e;$('tnChampion').hidden=!t.champion;if(t.champion)say('tnChampionText','Champion: '+seeds[t.champion].key);
const bracket=$('bracket');bracket.replaceChildren();t.rounds.forEach((round,r)=>{const col=el('div','round');col.append(el('h3','',roundName(round.length)));
for(const m of round){const mc=el('div','mcard'+(t.status==='running'&&m.games.some(g=>g.result===null)?' current':''));
['a','b'].forEach((slot,k)=>{const seed=m[slot],row=el('div','ent'+(m.winner?(m.winner===seed?' win':' lose'):''));row.append(el('span','',seed?'#'+seed+' '+seeds[seed].key:(r===0?'bye':'—')),el('span','',m.score?String(m.score[k]):''));mc.append(row);});
if(m.games.length){const list=el('div','games');m.games.forEach((g,i)=>{const b=el('button','link',(g.armageddon?'Armageddon':'G'+(i+1))+' '+(g.result===null?'…':g.result));b.type='button';b.title=g.label+(g.note?' · '+g.note:'');b.disabled=!g.game_id;b.onclick=()=>{setView('library');openReplay(g.game_id,false,'tournament');};list.append(b);});mc.append(list);}
col.append(mc);}bracket.append(col);});}

/* Library and replay */
const START_FEN='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';let replay=null;
const outcome=g=>g.result==='*'?cap(g.status):g.result;const sideName=(rec,side)=>rec.config[side]||cap(side);
function cell(tr,text){const td=document.createElement('td');td.textContent=text;tr.append(td);return td;}
function emptyRow(body,text,span){const tr=document.createElement('tr');const td=cell(tr,text);td.colSpan=span;td.className='empty';body.append(tr);}
function fillSelect(id,values,all){const sel=$(id),keep=sel.value;sel.replaceChildren(new Option(all,''),...values.map(v=>new Option(v,v)));sel.value=values.includes(keep)?keep:'';}
async function loadLibrary(){say('libNotice','');try{const q='?style='+encodeURIComponent($('lbStyle').value)+'&backend='+encodeURIComponent($('lbBackend').value)+'&event='+encodeURIComponent($('lbEvent').value);
const [g,l]=await Promise.all([api('/api/games').then(r=>r.json()),api('/api/leaderboard'+q).then(r=>r.json())]);fillSelect('lbStyle',l.filters.styles,'All prompt styles');fillSelect('lbBackend',l.filters.backends,'All backends');fillSelect('lbEvent',l.filters.events,'All games');renderLibrary(g.games,l.players);}catch(e){say('libNotice',e.message);}}
function renderLibrary(games,players){const lb=$('lbRows');lb.replaceChildren();if(!players.length)emptyRow(lb,'No saved non-demo games match.',10);
for(const p of players){const tr=document.createElement('tr');tr.className='p';for(const v of [p.key,p.elo??'—',p.rated,p.wins+'-'+p.draws+'-'+p.losses,p.score===null?'—':p.score+'%',p.accuracy===null?'—':p.accuracy+'%',p.blunders_per_game??'—',p.invalid_rate===null?'—':p.invalid_rate+'%',p.avg_cost===null?'—':p.avg_cost.toFixed(4),p.avg_move_seconds??'—'])cell(tr,v);lb.append(tr);}
const rows=$('gameRows');rows.replaceChildren();if(!games.length)emptyRow(rows,'No saved games yet. Finished and stopped games appear here.',5);
for(const g of games){const tr=document.createElement('tr');tr.className='click';tr.tabIndex=0;tr.title='Open replay';cell(tr,g.date+(g.demo?' · demo':''));cell(tr,g.sides.White.name);cell(tr,g.sides.Black.name);const res=cell(tr,'');res.append(el('span','res',outcome(g)));cell(tr,g.moves);
tr.onclick=()=>openReplay(g.id);tr.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();openReplay(g.id);}};rows.append(tr);}}
let autoTimer=null;
function setAuto(on){$('rpAuto').setAttribute('aria-pressed',String(on));label($('rpAuto'),on?'Pause':'Autoplay');setIcon($('rpAuto'),on?'#i-pause':'#i-play');}
function stopAuto(){if(autoTimer){clearInterval(autoTimer);autoTimer=null;}setAuto(false);}
function startAuto(){if(!replay)return;if(replay.ply>=replay.positions.length-1)step(0);setAuto(true);
autoTimer=setInterval(()=>{if(!replay||replay.ply>=replay.positions.length-1){stopAuto();return;}step(replay.ply+1);},Number($('rpSpeed').value));}
async function openReplay(id,fromStart,back){stopAuto();say('libNotice','');try{const rec=await(await api('/api/games/'+encodeURIComponent(id))).json();const positions=[{fen:rec.config.start_fen||START_FEN,last:''}].concat(rec.moves.map(m=>({fen:m.fen,last:m.uci})));
replay={record:rec,ply:fromStart?0:positions.length-1,positions,svgs:{},evals:{},back:back||null,orientation:rec.config.white_player!=='human'&&rec.config.black_player==='human'?'black':'white'};lastReview='';clearSelection(false);showReplay();if(matchMedia('(max-width:900px)').matches)window.scrollTo({top:0});}catch(e){say('libNotice',e.message);}}
async function showReplay(){const r=replay;if(!r)return;const rec=r.record,key=r.ply,pos=r.positions[key],last=r.positions.length-1;
$('replayBox').hidden=$('replayBar').hidden=false;$('libLists').hidden=true;$('dock').classList.remove('human-game');$('playBar').hidden=$('controls').hidden=true;$('liveBanner').hidden=!(current&&current.status==='running');
label($('rpClose2'),{game:'Back to game',tournament:'Back to bracket'}[r.back]||'Back to library');
say('replayTitle',sideName(rec,'white')+' vs '+sideName(rec,'black'));say('replayMeta','Replay · '+rec.id.slice(0,4)+'-'+rec.id.slice(4,6)+'-'+rec.id.slice(6,8)+' · '+outcome(rec)+' · '+rec.reason);
$('statusLine').dataset.state='replay';say('status','Replay');say('reason',(key?'After '+rec.moves[key-1].san:'Start position')+' · '+outcome(rec));say('rpPos',key+' / '+last);
$('rpFirst').disabled=$('rpPrev').disabled=key===0;$('rpNext').disabled=$('rpLast').disabled=key===last;$('rpResume').hidden=!(['interrupted','stopped'].includes(rec.status)&&current&&current.can_start);
fillMoves($('replayMoves'),rec.moves,rec.config.start_fen,'No moves in this game.',key-1,step,marksOf(reviews[rec.id],rec.moves.length));
const rk=rec.id+JSON.stringify(reviews[rec.id]||null)+!!(current&&current.engine&&current.engine.available);if(rk!==lastReview){lastReview=rk;renderReview($('rpReviewSummary'),reviews[rec.id],!!(current&&current.engine&&current.engine.available));}
for(const [pos2,side] of [['top',r.orientation==='black'?'white':'black'],['bottom',r.orientation]]){const c=$(pos2+'Card'),Side=cap(side),t=(rec.usage_totals||{})[Side];c.classList.remove('active','thinking');c.classList.toggle('winner',key===last&&winnerOf(rec.result)===Side);c.dataset.side=Side;c.querySelector('.pc-clock').textContent='';const n=c.querySelector('.pc-name');n.textContent=sideName(rec,side);n.title=n.textContent;
c.querySelector('.pc-sub').textContent=Side+' · '+(rec.config[side+'_player']==='human'?'Human':'LLM')+(t&&t.requests?' · '+t.cost.toFixed(4)+' credits':'');}
if(!r.svgs[key]){try{r.svgs[key]=(await(await api('/api/board?fen='+encodeURIComponent(pos.fen)+'&last='+encodeURIComponent(pos.last)+'&orientation='+r.orientation)).json()).svg;}catch(e){say('libNotice',e.message);return;}}
if(replay===r&&r.ply===key){paintBoard(r.svgs[key]);lastBoard='';decorate();}renderThinking(current);
const engine=current&&current.engine;if(!evalWanted(engine)){setEval(null,r.orientation,false);return;}
if(!(key in r.evals)){try{r.evals[key]=(await(await api('/api/eval?fen='+encodeURIComponent(pos.fen))).json()).eval;}catch(e){r.evals[key]=null;}}
if(replay===r&&r.ply===key)setEval(r.evals[key],r.orientation,true);}
function step(to){if(!replay)return;replay.ply=Math.max(0,Math.min(replay.positions.length-1,to));showReplay();}
// Closing returns to where the replay was opened from, or to the view given.
function closeReplay(to){const back=to!==undefined?to:(replay&&replay.back);stopAuto();replay=null;lastBoard='';lastReview='';$('replayBox').hidden=$('replayBar').hidden=$('liveBanner').hidden=true;$('libLists').hidden=false;placeThink();if(back)setView(back);else if(current)render(current);}
async function resumeGame(id,noticeId){say(noticeId,'');try{await api('/api/resume',id?{id}:{});if(replay)closeReplay(null);view='game';await refresh();}catch(e){say(noticeId,e.message);}}
function setView(v){view=v;if(v==='library')loadLibrary();if(current)render(current);}
function renderRequests(s){const signature=JSON.stringify(s.attempts);if(signature===lastAttempts)return;lastAttempts=signature;say('reqCount',String(s.attempts.length));const rows=$('reqRows');rows.replaceChildren();
if(!s.attempts.length)emptyRow(rows,'No LLM requests yet.',7);
for(const a of s.attempts.slice().reverse()){const tr=document.createElement('tr');const cost=((a.response||{}).usage||{}).cost;for(const [text,cls] of [[a.ply],[a.side],[a.attempt],[a.seconds.toFixed(1)+'s'],[tokensOf(a)||'—'],[typeof cost==='number'?cost.toFixed(4):'—'],[a.error||'OK',a.error?'err':'']]){const td=cell(tr,text);if(cls)td.className=cls;}rows.append(tr);}
const t=s.usage_totals||{},spent=['White','Black'].filter(k=>t[k]&&t[k].requests);say('totals',spent.length?'Spent: '+spent.map(k=>k+' '+t[k].cost.toFixed(4)+' credits ('+t[k].requests+' requests)').join(' · '):'');}
const RESULT_BADGE={'1-0':'1–0','0-1':'0–1','1/2-1/2':'½–½'};

/* Main render, called on every poll */
function render(s){current=s;receivedAt=performance.now();$('mode').textContent=(s.demo?'DEMO · random mover':'OpenRouter')+' · v'+s.app_version;if(!initialized){initForm(s);initialized=true;}
const running=s.status==='running',humans=Object.values(s.player_types).filter(p=>p==='human').length;if(view===null)view=s.id?'game':'setup';if(running&&view==='setup')view='game';
$('setupPanel').hidden=view!=='setup';$('gamePanel').hidden=view!=='game';$('libraryPanel').hidden=view!=='library';$('tournamentPanel').hidden=view!=='tournament';document.body.classList.toggle('setup',view==='setup');keyUI();
for(const b of document.querySelectorAll('.tabs [data-view]'))b.setAttribute('aria-selected',String(b.dataset.view===view));$('tabGame').disabled=!s.id;$('tabSetup').disabled=running||!!(s.tournament&&s.tournament.status==='running');$('tabGame').classList.toggle('live',running&&view!=='game');
document.title=(running&&s.human_to_move?'● Your move · ':'')+'LLM Chess Arena';
syncChips();if(s.id!==lastGameId){lastGameId=s.id;selectedPly=null;}
const tk=JSON.stringify(s.tournament);if(tk!==lastTourney){lastTourney=tk;loadTournament();}
$('eventLine').hidden=!s.config.event;if(s.config.event)say('eventText',s.config.event);
if(replay){$('liveBanner').hidden=!running;$('rpResume').hidden=!(['interrupted','stopped'].includes(replay.record.status)&&s.can_start);}else{
$('statusLine').dataset.state=running?'running':'idle';
say('status',running?(s.human_to_move&&humans===1?'Your move':s.active+' to move'):(s.result!=='*'?'Game over · '+s.result:(s.id?cap(s.status):'Ready')));say('reason',s.id?s.reason:'Choose players, then start a game.');
const key=s.id+':'+s.moves.length+':'+s.status+':'+s.human_to_move;if(key!==turnKey){turnKey=key;if(drag)endDrag(true);selected=null;promo=null;$('promotion').hidden=true;$('offerDraw').checked=false;}
if(s.svg!==lastBoard&&!(drag&&drag.moved)){paintBoard(s.svg);lastBoard=s.svg;}if(!drag)decorate();
const top=s.orientation==='black'?'white':'black';card('top',top,s);card('bottom',top==='white'?'black':'white',s);
$('playBar').hidden=!s.human_to_move;$('playHint').textContent=(humans===2?s.active+' to move. ':'')+'Drag a piece, or click it and then a highlighted square.';
$('offerBanner').hidden=!s.can_answer_draw;if(s.can_answer_draw){const who=s.draw_offer.toLowerCase();$('offerText').textContent=s.draw_offer+(s.player_types[who]==='llm'?' ('+s.config[who]+')':'')+' offers a draw. Making a move declines it.';}
$('offerRow').hidden=!s.can_offer_draw||s.can_answer_draw;$('controls').hidden=!((running||s.can_takeback)&&humans>0);$('dock').classList.toggle('human-game',running&&humans>0);}
$('takeback').hidden=!s.takebacks_allowed;$('takeback').disabled=!s.can_takeback;$('resign').hidden=!s.resign_side;if(s.resign_side){const t='Resign as '+s.resign_side;label($('resign'),humans===2?t:'Resign');$('resign').title=t;}
$('stop').hidden=!running;$('resultBox').hidden=running||!s.id;
if(!running&&s.id){const decided=s.result!=='*';say('resultTitle',!decided?cap(s.status):(s.result==='1/2-1/2'?'Draw':(s.result==='1-0'?'White wins':'Black wins'))+' · '+s.result);say('resultReason',s.reason);say('resultBadge',RESULT_BADGE[s.result]||'—');$('resultBox').dataset.kind=decided?'done':'open';$('rematch').disabled=$('rematchSwap').disabled=!s.can_start;}
$('resumeBtn').hidden=!s.can_resume;$('resumeBtn').disabled=!s.can_start;
renderMoves(s);renderRequests(s);const engineOn=!!(s.engine&&s.engine.available);$('reviewBox').hidden=!s.id||!s.moves.length;$('reviewRun').disabled=!engineOn;$('reviewRun').title=engineOn?'':'Install Stockfish to review games';
const rk=s.id+JSON.stringify(reviews[s.id]||null)+engineOn;if(!replay&&rk!==lastReview){lastReview=rk;renderReview($('reviewSummary'),reviews[s.id],engineOn);}
if(!replay){renderThinking(s);setEval(s.eval,s.orientation,!!s.id&&evalWanted(s.engine));}$('pgn').disabled=$('json').disabled=!s.id;$('reviewBtn').disabled=!s.id||!s.moves.length;if(s.storage_error)say('gameNotice',s.storage_error);}
async function poll(){try{render(await(await api('/api/state')).json());}catch(e){$('statusLine').dataset.state='lost';say('status','Connection lost');say('reason',e.message+'. Is the server still running?');current=null;}setTimeout(poll,350);}
setInterval(()=>{if(!current)return;const dt=(performance.now()-receivedAt)/1000;for(const pos of ['top','bottom']){const c=$(pos+'Card'),clock=c.querySelector('.pc-clock');if(!c.classList.contains('active')){clock.textContent=!replay&&current.clocks&&current.id?fmt(current.clocks[c.dataset.side]):'';clock.className='pc-clock up';continue;}
if(current.remaining!==null){const left=Math.max(0,current.remaining-dt);clock.textContent=fmt(left);clock.className='pc-clock'+(left<10?' low':'');}else{clock.textContent=fmt((current.turn_elapsed||0)+dt);clock.className='pc-clock up';}}},100);

/* Controls */
document.querySelectorAll('#promotion [data-piece]').forEach(b=>b.onclick=()=>{if(promo)play(promo+b.dataset.piece);});
$('promoCancel').onclick=()=>clearSelection(true);$('moveForm').onsubmit=e=>{e.preventDefault();play($('typed').value);};
$('takeback').onclick=()=>act('/api/takeback',{});$('acceptDraw').onclick=()=>act('/api/draw',{action:'accept'});$('declineDraw').onclick=()=>act('/api/draw',{action:'decline'});
$('resign').onclick=()=>{if(current&&current.resign_side&&confirm('Resign as '+current.resign_side+'?'))act('/api/resign',{});};
$('stop').onclick=async()=>{try{await api('/api/stop',{});await refresh();}catch(e){say('gameNotice',e.message);}};
document.querySelectorAll('input[type=radio]').forEach(r=>r.onchange=syncSetup);for(const side of SIDES)$(side).oninput=()=>{modelHint(side);keyUI();};$('start_fen').oninput=()=>{$('fenNote').hidden=!$('start_fen').value.trim();};
document.querySelectorAll('[data-preset]').forEach(b=>b.onclick=()=>{const p=PRESETS[b.dataset.preset];setPlayer('white',p[0]);setPlayer('black',p[1]);syncSetup();});
$('swapBtn').onclick=()=>{const w=[player('white'),$('white').value,$('white_reasoning').value];setPlayer('white',player('black'));$('white').value=$('black').value;$('white_reasoning').value=$('black_reasoning').value;setPlayer('black',w[0]);$('black').value=w[1];$('black_reasoning').value=w[2];syncSetup();};
$('setup').onsubmit=e=>{e.preventDefault();startGame(setupBody(),'setupNotice');};$('anywayBtn').onclick=()=>{if(pendingBody)startGame(pendingBody,'setupNotice');};
$('rematch').onclick=()=>startGame(rematchBody(false),'gameNotice');$('rematchSwap').onclick=()=>startGame(rematchBody(true),'gameNotice');
$('newSetup').onclick=()=>{if(current)initForm(current);setView('setup');};
// A tab click while replaying closes the replay and goes to that tab.
document.querySelectorAll('.tabs [data-view]').forEach(b=>b.onclick=()=>{if(replay)closeReplay(b.dataset.view);else setView(b.dataset.view);});$('libRefresh').onclick=loadLibrary;
$('rpFirst').onclick=()=>{stopAuto();step(0);};$('rpPrev').onclick=()=>{stopAuto();step(replay.ply-1);};$('rpNext').onclick=()=>{stopAuto();step(replay.ply+1);};$('rpLast').onclick=()=>{stopAuto();step(replay.positions.length-1);};
$('rpAuto').onclick=()=>autoTimer?stopAuto():startAuto();$('rpSpeed').onchange=()=>{if(autoTimer){stopAuto();startAuto();}};
$('reviewBtn').onclick=()=>{if(current&&current.id){setView('library');openReplay(current.id,true,'game');}};
$('rpClose').onclick=$('rpClose2').onclick=()=>closeReplay();$('toLive').onclick=()=>closeReplay('game');
$('rpResume').onclick=()=>resumeGame(replay.record.id,'libNotice');$('resumeBtn').onclick=()=>resumeGame(null,'gameNotice');
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&(selected||promo)){clearSelection(true);return;}
if(!replay||e.target.closest('input,select,textarea'))return;if(e.key===' '&&!e.target.closest('button')){e.preventDefault();autoTimer?stopAuto():startAuto();return;}if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key))stopAuto();const moves={ArrowLeft:replay.ply-1,ArrowRight:replay.ply+1,Home:0,End:replay.positions.length-1};if(e.key in moves){e.preventDefault();step(moves[e.key]);}});
$('reviewRun').onclick=()=>runReview(null,'gameNotice',$('reviewRun'));$('rpReview').onclick=()=>{if(replay)runReview(replay.record.id,'libNotice',$('rpReview'));};
for(const id of ['lbStyle','lbBackend','lbEvent'])$(id).onchange=loadLibrary;$('time_control').onchange=syncSetup;
$('chipReasoning').onclick=()=>{prefs.reasoning=!prefs.reasoning;savePrefs();refreshViews();};
$('chipEval').onclick=()=>{if(humanGame())prefs.evalHuman=!prefs.evalHuman;else prefs.evalAuto=!prefs.evalAuto;savePrefs();refreshViews();};
$('tnAdd').onclick=()=>{entrants.push({model:'',effort:'default'});renderEntrants();};
$('tnShuffle').onclick=()=>{for(let i=entrants.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[entrants[i],entrants[j]]=[entrants[j],entrants[i]];}renderEntrants();};
$('tnStart').onclick=()=>tnAction('start',{participants:entrants.map(e=>({model:e.model.trim(),effort:e.effort})),games_per_match:Number($('tnGames').value),max_moves:$('tnCap').value,name:$('tnName').value.trim(),turn_seconds:$('turn_seconds').value,max_tokens:$('max_tokens').value,prompt_style:$('prompt_style').value,stream_reasoning:$('stream_reasoning').checked,...timeBody()});
$('tnPause').onclick=()=>tnAction('pause');$('tnContinue').onclick=()=>tnAction('continue');$('tnAbandon').onclick=()=>{if(confirm('Abandon the tournament? Its current game stops.'))tnAction('abandon');};
$('tnNew').onclick=()=>{tnEditing=true;renderTournament();};
$('changeKey').onclick=()=>{keyEditing=true;keyUI();$('api_key').focus();};
$('keyForm').onsubmit=async e=>{e.preventDefault();say('keyNotice','');try{await api('/api/key',{key:$('api_key').value});$('api_key').value='';keyEditing=false;await refresh();}catch(err){say('keyNotice',err.message);}};
for(const ext of ['pgn','json'])$(ext).onclick=async()=>{try{const r=await api('/api/export/'+ext);const url=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=url;a.download=(current.id||'chess')+'.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){say('gameNotice',e.message);}};
renderEntrants();loadCatalog();poll();</script></body></html>'''


def make_handler(arena, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, value, content_type='application/json; charset=utf-8'):
            data = value.encode('utf-8') if isinstance(value, str) else json.dumps(value).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authorized(self):
            expected = f'127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') not in (expected, f'localhost:{self.server.server_port}'):
                self.send(403, {'error': 'Use the local address printed by the server.'})
                return False
            if not secrets.compare_digest(self.headers.get('X-Arena-Token', ''), token):
                self.send(403, {'error': 'Reload the app to reconnect.'})
                return False
            return True

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                if self.headers.get('Host') not in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'):
                    return self.send(403, {'error': 'Invalid host'})
                return self.send(200, HTML.replace('__TOKEN__', token), 'text/html; charset=utf-8')
            if not self.authorized():
                return
            if path == '/api/state':
                return self.send(200, arena.snapshot())
            try:
                if path == '/api/games':
                    return self.send(200, {'games': arena.library.summaries(limit=500)})
                if path.startswith('/api/games/'):
                    return self.send(200, arena.library.load(path[len('/api/games/'):]))
                if path == '/api/leaderboard':
                    query = parse_qs(urlparse(self.path).query)
                    pick = lambda name: (query.get(name, [''])[0] or None)
                    summaries = arena.library.summaries()
                    return self.send(200, {'players': leaderboard(summaries, pick('style'), pick('backend'), pick('event')),
                                           'filters': leaderboard_options(summaries)})
                if path == '/api/review':
                    game_id = parse_qs(urlparse(self.path).query).get('id', [''])[0]
                    return self.send(200, {'review': arena.review(game_id or None)})
                if path == '/api/tournament':
                    return self.send(200, {'tournament': arena.tournament.view()})
                if path == '/api/reasoning':
                    try:
                        ply = int(parse_qs(urlparse(self.path).query).get('ply', [''])[0])
                    except ValueError:
                        raise ValueError('No move with that number.') from None
                    return self.send(200, arena.move_reasoning(ply))
                if path == '/api/eval':
                    fen = parse_qs(urlparse(self.path).query).get('fen', [''])[0]
                    if len(fen) > 100:
                        raise ValueError('Invalid position.')
                    chess.Board(fen)
                    evaluator = arena.evaluator
                    return self.send(200, {'eval': evaluator.evaluate(fen) if evaluator else None,
                                           'engine': evaluator.info() if evaluator else
                                           {'available': False, 'name': None, 'error': 'Stockfish not found'}})
                if path == '/api/board':
                    query = parse_qs(urlparse(self.path).query)
                    fen = query.get('fen', [''])[0]
                    last = query.get('last', [''])[0]
                    orientation = query.get('orientation', ['white'])[0]
                    if len(fen) > 100 or orientation not in ('white', 'black'):
                        raise ValueError('Invalid board request.')
                    if last and not re.fullmatch(r'[a-h][1-8][a-h][1-8][qrbn]?', last):
                        raise ValueError('Invalid last move.')
                    board = chess.Board(fen)
                    return self.send(200, {'svg': render_board(board, chess.Move.from_uci(last) if last else None,
                                                               orientation)})
            except GameNotFound as exc:
                return self.send(404, {'error': str(exc)})
            except ValueError as exc:
                return self.send(400, {'error': str(exc)})
            if path == '/api/models':
                if arena.demo:
                    return self.send(200, {'models': [{'id': 'demo/random-legal', 'name': 'Demo random mover',
                                                       'prompt_per_m': 0, 'completion_per_m': 0, 'context': None,
                                                       'reasoning': False, 'efforts': None}], 'error': None})
                models, error = arena.catalog.get()
                local = arena.provider.models() if isinstance(arena.provider, CliRouter) else []
                return self.send(200, {'models': local + (models or []), 'error': error})
            with arena.lock:
                if path == '/api/export/pgn':
                    return self.send(200, arena.pgn(), 'application/x-chess-pgn; charset=utf-8')
                if path == '/api/export/json':
                    return self.send(200, arena.record())
            self.send(404, {'error': 'Not found'})

        def do_POST(self):
            if not self.authorized():
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 8192:
                    raise ValueError('Invalid request length')
                self.connection.settimeout(5)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('Expected a JSON object')
                if self.path == '/api/start':
                    arena.start(body)
                elif self.path == '/api/stop':
                    arena.stop()
                elif self.path == '/api/key':
                    arena.set_key(body.get('key'))
                elif self.path == '/api/move':
                    arena.human_move(body.get('move'), body.get('offer_draw', False))
                elif self.path == '/api/takeback':
                    arena.takeback()
                elif self.path == '/api/draw':
                    arena.answer_draw(body.get('action'))
                elif self.path == '/api/resign':
                    arena.resign()
                elif self.path == '/api/tournament/start':
                    arena.tournament.start(body)
                elif self.path == '/api/tournament/pause':
                    arena.tournament.pause()
                elif self.path == '/api/tournament/continue':
                    arena.tournament.resume()
                elif self.path == '/api/tournament/abandon':
                    arena.tournament.abandon()
                elif self.path == '/api/resume':
                    arena.resume(body.get('id'))
                else:
                    return self.send(404, {'error': 'Not found'})
                self.send(200, {'ok': True})
            except UnknownModel as exc:
                self.send(400, {'error': str(exc), 'code': 'unknown_model'})
            except (ValueError, OSError) as exc:
                self.send(400, {'error': str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--demo', action='store_true', help='Use random legal moves; no API key or charges')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--data-dir', type=Path, default=Path.cwd() / 'chess_games')
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--stockfish', metavar='PATH', help='Stockfish binary for the evaluation bar (default: auto-detect)')
    parser.add_argument('--no-engine', action='store_true', help='Do not start Stockfish')
    parser.add_argument('--claude-cli', metavar='PATH', help='Claude Code CLI for claude-cli/* models (default: auto-detect)')
    parser.add_argument('--codex-cli', metavar='PATH', help='Codex CLI for codex-cli/* models (default: auto-detect)')
    parser.add_argument('--local-url', metavar='URL', default=os.environ.get('LOCAL_LLM_URL', DEFAULT_LOCAL_URL),
                        help='OpenAI-compatible server for local/* models (default: Ollama at %(default)s)')
    args = parser.parse_args()
    engine_path = None if args.no_engine else find_stockfish(args.stockfish)
    evaluator = EvalService(engine_path) if engine_path else None
    clis = {'claude': find_cli('claude', args.claude_cli), 'codex': find_cli('codex', args.codex_cli)}
    try:
        local_endpoint(args.local_url)
    except ValueError as exc:
        parser.error(str(exc))
    router = CliRouter(clis, args.local_url, os.environ.get('LOCAL_LLM_API_KEY'))
    arena = Arena(args.data_dir, demo_provider if args.demo else router, args.demo, evaluator=evaluator)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(arena, secrets.token_urlsafe(32)))
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'LLM Chess v{APP_VERSION}: {url}\nSource: {Path(__file__).resolve()}\nMode: {"DEMO (random legal moves)" if args.demo else "OpenRouter"}\nLogs: {args.data_dir.resolve()}\nPress Ctrl+C to stop.')
    print(f'Local models: local/<name> via {args.local_url}')
    print('Subscription CLIs: ' + (', '.join(f'{kind} ({path})' for kind, path in clis.items() if path) or 'none found'))
    print('Engine: ' + (engine_path if engine_path else 'off (--no-engine)' if args.no_engine else
                        'Stockfish not found; install it or pass --stockfish PATH for the evaluation bar'))
    if not args.demo and not os.environ.get('OPENROUTER_API_KEY'):
        print('Enter your OpenRouter API key and both model IDs in the local browser UI.')
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        arena.stop()
        if evaluator:
            evaluator.close()
        server.server_close()


if __name__ == '__main__':
    main()
