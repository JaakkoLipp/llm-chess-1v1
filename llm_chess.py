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
import threading
import time
from urllib.parse import urlparse
import webbrowser

try:
    import chess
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


class Cancelled(Exception):
    pass


class TurnAbandoned(Exception):
    """The position changed (takeback) while an LLM request was in flight."""


APP_VERSION = '1.3.0'
REASONING_EFFORTS = ('default', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
PROMPT_STYLES = ('classic', 'rich')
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


def openrouter_result(status, raw, retry_after, model):
    """Map an OpenRouter HTTP response to a provider result, or raise ApiError."""
    if status != 200:
        detail = provider_error_detail(raw)
        retryable = status in (408, 429) or status >= 500
        message = OPENROUTER_FINAL.get(status, f'OpenRouter HTTP {status}')
        raise ApiError(message + (': ' + detail if detail else ''), retryable,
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
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ApiError('OpenRouter returned no completion.', True)
    return {'content': content or '', 'usage': data.get('usage') or {},
            'finish_reason': choice.get('finish_reason'),
            'model': data.get('model', model), 'id': data.get('id')}


def openrouter(config, board, history, feedback, remaining, control, situation):
    prompt = build_prompt(board, history, feedback, situation, config.get('prompt_style', 'classic'))
    payload = {
        'model': config['white'] if board.turn else config['black'],
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': config['max_tokens'],
        'stream': False,
    }
    effort = config.get('white_reasoning' if board.turn else 'black_reasoning', 'default')
    if effort != 'default':
        payload['reasoning'] = {'effort': effort}
    connection = http.client.HTTPSConnection('openrouter.ai', timeout=max(.05, remaining))
    control.attach(connection)
    try:
        connection.request('POST', '/api/v1/chat/completions', json.dumps(payload), {
            'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY'],
            'Content-Type': 'application/json',
            'X-Title': 'Local LLM Chess',
        })
        response = connection.getresponse()
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ApiError('Provider response exceeded 2 MB.')
        return openrouter_result(response.status, raw, parse_retry_after(response.getheader('Retry-After')),
                                 payload['model'])
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ApiError(f'Transport/response error: {type(exc).__name__}', True) from exc
    finally:
        connection.close()


def demo_provider(config, board, history, feedback, remaining, control, situation):
    if control.event.wait(1.2):
        raise Cancelled()
    if situation.get('draw_offered') and random.random() < .5:
        reply = {'draw': 'accept'}
    else:
        reply = {'move': random.choice(list(board.legal_moves)).uci()}
    return {'content': json.dumps(reply), 'usage': {}, 'model': 'demo/random-legal'}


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
            'reasoning': bool(efforts) or 'reasoning' in params, 'efforts': efforts or None}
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

    def check(self, model_id, side):
        """Raise UnknownModel if a loaded catalog lacks this ID (or its base before ':')."""
        with self.lock:
            models = self.models
        if not models or model_id in models or model_id.split(':')[0] in models:
            return
        close = difflib.get_close_matches(model_id, list(models), n=3, cutoff=.6)
        raise UnknownModel(f'Unknown {side} model "{model_id}".' + (f' Did you mean: {", ".join(close)}?' if close else '')
                           + ' If the ID is right, choose Start anyway.')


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
    def __init__(self, directory, provider=openrouter, demo=False, catalog=None):
        self.directory = Path(directory)
        self.provider = provider
        self.demo = demo
        self.catalog = catalog or ModelCatalog()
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
                                          ('max_moves', 0, 0, 1000),
                                          ('max_tokens', 8192, 64, 32768)]:
                try:
                    value = float(values.get(key, default))
                except (ValueError, TypeError):
                    raise ValueError(f'Invalid {key}.')
                if not math.isfinite(value) or not low <= value <= high or not value.is_integer():
                    raise ValueError(f'{key} must be an integer from {low} to {high}.')
                config[key] = int(value)
            takebacks = values.get('takebacks', True)
            if not isinstance(takebacks, bool):
                raise ValueError('Invalid takebacks setting; use true or false.')
            config['takebacks'] = takebacks
            style = values.get('prompt_style', 'classic')
            if style not in PROMPT_STYLES:
                raise ValueError('Invalid prompt style; use classic or rich.')
            config['prompt_style'] = style
            board, config['start_fen'] = self._start_board(values.get('start_fen'))
            if not self.demo and values.get('skip_model_check') is not True:
                for side in SIDES:
                    if config[side + '_player'] == 'llm':
                        self.catalog.check(config[side], side)
            needs_key = any(config[side + '_player'] == 'llm' for side in SIDES)
            if (needs_key and not self.demo and self.provider is openrouter
                    and not os.environ.get('OPENROUTER_API_KEY', '').strip()):
                raise ValueError('Add your OpenRouter API key above before starting a match with an LLM.')
            self.directory.mkdir(parents=True, exist_ok=True)
            self.board = board
            self.config = config
            self.game_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3)
            self.moves, self.attempts, self.takebacks = [], [], []
            self.status, self.reason, self.result = 'running', 'Game started', '*'
            self.deadline, self.turn_limit, self.storage_error = None, None, None
            self.turn_started = time.monotonic()
            self.position_serial += 1
            self.turn_cancel = threading.Event()
            self.draw_offer = None
            self.stop_event = threading.Event()
            self._save()
            if self.storage_error:
                self.status, self.reason = 'interrupted', 'Cannot save game files.'
                raise ValueError(self.reason + ' Check the data directory permissions.')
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
                self._finish('stopped', '*', 'Stopped by user')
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
        if self.status != 'running':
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

    def _commit_move(self, move, side, player, model, seconds, offer_draw=False, usage=None):
        """Push a move with its log entry (caller holds the lock). Returns its SAN."""
        san = self.board.san(move)
        self.board.push(move)
        entry = {'ply': len(self.moves) + 1, 'side': side, 'player': player, 'model': model,
                 'san': san, 'uci': move.uci(), 'seconds': round(seconds, 3), 'fen': self.board.fen()}
        if usage is not None:
            entry['usage'] = usage
        if offer_draw:
            entry['offer_draw'] = True
        self.moves.append(entry)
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
            self._save()
            self.turn_changed.notify_all()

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
                self._finish('finished', '1/2-1/2', f'Draw by agreement ({side} accepted)')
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
            self._finish('finished', '0-1' if side == 'White' else '1-0', side + ' resigned')
            self.turn_changed.notify_all()

    def _await_human(self, side):
        """Wait, holding the lock between checks, until the side to move (a human) moves.

        Returns True after a move or takeback; False when the game ended.
        The caller must hold self.lock and must have checked the turn in the same
        critical section, so a fast human move cannot slip in unobserved.
        """
        serial = self.position_serial
        limit = self.config['human_seconds']
        self.deadline = time.monotonic() + limit if limit else None
        self.turn_limit = limit or None
        while True:
            if self.stop_event.is_set() or self.status != 'running':
                return False
            if self.position_serial != serial:  # a move or a takeback
                return True
            timeout = .5
            if self.deadline is not None:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    self._forfeit(side + ' lost on time')
                    return False
                timeout = min(timeout, remaining)
            self.turn_changed.wait(timeout)

    def _finish(self, status, result, reason):
        self.status, self.result, self.reason = status, result, reason
        self.deadline, self.turn_limit = None, None
        self._save()

    def _forfeit(self, reason):
        winner = not self.board.turn
        if self.board.has_insufficient_material(winner):
            self._finish('finished', '1/2-1/2', reason + '; opponent has insufficient mating material')
        else:
            self._finish('finished', '1-0' if winner else '0-1', reason)

    def _request(self, board, history, feedback, deadline, situation, cancel):
        if self.stop_event.is_set():
            raise Cancelled()
        if cancel.is_set():
            raise TurnAbandoned()
        if time.monotonic() >= deadline:
            raise TimeoutError()
        result_queue = queue.Queue(maxsize=1)
        control = RequestControl()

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
                    self._finish('interrupted', '*', f'Unexpected server error: {type(exc).__name__}')

    def _run(self):
        while not self.stop_event.is_set():
            with self.lock:
                # Stop/resign may have finished the game while this thread waited for the lock.
                if self.stop_event.is_set() or self.status != 'running':
                    return
                outcome = self.board.outcome(claim_draw=True)
                if outcome:
                    self._finish('finished', outcome.result(), outcome.termination.name.replace('_', ' ').capitalize())
                    return
                if self.config['max_moves'] and len(self.moves) >= self.config['max_moves'] * 2:
                    self._finish('interrupted', '*', 'Maximum game length reached')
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
                started = time.monotonic()
                deadline = started + self.config['turn_seconds']
                self.deadline, self.turn_limit = deadline, self.config['turn_seconds']
                self.reason = side + (' is considering a draw offer' if situation['draw_offered'] else ' is thinking')
            feedback = ''
            for attempt in range(1, 4):
                response, failure, move = {}, None, None
                accepted, offered = False, False
                api_failure, api_retryable, retry_after = False, False, None
                attempt_started = time.monotonic()
                try:
                    response = self._request(board, history, feedback, deadline, situation, cancel)
                    move, accepted, offered = response_reply(response, board, situation)
                except Cancelled:
                    return
                except TurnAbandoned:
                    failure = 'Cancelled: takeback'
                except TimeoutError:
                    failure = 'Turn deadline exceeded'
                except ValueError as exc:
                    failure = str(exc)
                except ApiError as exc:
                    failure = str(exc)
                    api_retryable, retry_after = exc.retryable, exc.retry_after
                    api_failure = True
                with self.lock:
                    if self.stop_event.is_set() or self.status != 'running':
                        return
                    if self.position_serial != serial:
                        # A takeback changed the position: never apply this reply.
                        self.attempts.append({'ply': len(self.moves) + 1, 'side': side, 'model': model,
                                              'attempt': attempt, 'seconds': round(time.monotonic() - attempt_started, 3),
                                              'response': response, 'error': 'Discarded: position changed by a takeback'})
                        self._save()
                        break
                    elapsed = time.monotonic() - started
                    timed_out = time.monotonic() >= deadline
                    if timed_out:
                        failure, move = 'Turn deadline exceeded', None
                    entry = {'ply': len(self.moves) + 1, 'side': side, 'model': model,
                             'attempt': attempt, 'seconds': round(time.monotonic() - attempt_started, 3),
                             'response': response, 'error': failure}
                    self.attempts.append(entry)
                    if timed_out:
                        self._forfeit(side + ' lost on time')
                        return
                    if accepted:
                        self._finish('finished', '1/2-1/2', f'Draw by agreement ({side} accepted)')
                        return
                    if move is not None:
                        self._commit_move(move, side, 'llm', model, elapsed, offered, response.get('usage', {}))
                        break
                    # Only transport/provider errors are API failures; malformed moves are forfeits.
                    is_api = api_failure
                    if is_api and (not api_retryable or attempt == 3):
                        self._finish('interrupted', '*', failure)
                        return
                    if attempt == 3:
                        self._forfeit(side + ' returned three invalid moves')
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
        game.headers.update({'Event': 'Local LLM Chess' + (' (demo)' if self.demo else ''),
                             'Site': 'Local', 'Date': datetime.now().strftime('%Y.%m.%d'),
                             'White': self.config.get('white', '?'), 'Black': self.config.get('black', '?'),
                             'Result': self.result})
        if self.config:
            players = {side: self._player(side) for side in SIDES}
            human_limit = self.config['human_seconds']
            human_control = '1/' + str(human_limit) if human_limit else '-'
            if 'llm' in players.values():
                game.headers['TimeControl'] = '1/' + str(self.config['turn_seconds'])
            else:
                game.headers['TimeControl'] = human_control
            for side, player in players.items():
                game.headers[side.capitalize() + 'Player'] = player
                if player == 'llm':
                    game.headers[side.capitalize() + 'ReasoningEffort'] = self.config.get(side + '_reasoning', 'default')
            if 'human' in players.values():
                game.headers['HumanTimeControl'] = human_control
            if self.takebacks:
                game.headers['Takebacks'] = str(len(self.takebacks))
        node = game
        for record in self.moves:
            node = node.add_variation(chess.Move.from_uci(record['uci']))
            node.comment = f"Time taken: {record['seconds']:.3f}s" + (' Draw offered.' if record.get('offer_draw') else '')
        node.comment = (node.comment + ' ' + self.reason).strip()
        return str(game) + '\n'

    def record(self):
        return {'app_version': APP_VERSION, 'id': self.game_id, 'demo': self.demo, 'config': self.config,
                'status': self.status, 'result': self.result, 'reason': self.reason,
                'fen': self.board.fen(), 'moves': self.moves, 'attempts': self.attempts,
                'takebacks': self.takebacks, 'usage_totals': self.usage_totals()}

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
                          'can_answer_draw': human_to_move and offer is not None and offer != active,'remaining': max(0, self.deadline - time.monotonic()) if self.deadline else None,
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
                          'svg': chess.svg.board(self.board, lastmove=last,
                              orientation=chess.BLACK if orientation == 'black' else chess.WHITE,
                              check=self.board.king(self.board.turn) if self.board.is_check() else None,
                              size=560, colors={'square light': '#e9e5d9', 'square dark': '#769085',
                                                'square light lastmove': '#d9cf7f', 'square dark lastmove': '#b7b463'})})
            return state


HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Chess Arena</title><style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#101917;color:#edf3ef}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;padding:32px;max-width:1260px;margin-inline:auto}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:26px}h1{font-size:29px;margin:0}h2{font-size:17px;margin:0}h3{font-size:12px;margin:0;color:#dfeee5;letter-spacing:1px;text-transform:uppercase}p{color:#a9bcb2;font-size:14px;line-height:1.5}
.tag{font-size:12px;color:#abd5bd;border:1px solid #3a5748;padding:6px 10px;border-radius:20px}
.layout{display:grid;grid-template-columns:minmax(320px,1.2fr) minmax(320px,1fr);gap:24px}.panel{background:#192521;border:1px solid #30443a;border-radius:16px;padding:20px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:16px}.side{display:grid;gap:10px;align-content:start}.small-fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:14px 0}
label{display:block;font-size:12px;color:#b2c7ba}input,select{width:100%;padding:11px;margin-top:6px;background:#101917;border:1px solid #40584b;border-radius:7px;color:#fff;min-width:0}input:focus,select:focus{outline:2px solid #94cba9}
button,.download{border:1px solid #466050;border-radius:7px;background:#263c30;color:#eff8f1;padding:10px 16px;cursor:pointer;font:inherit;font-size:13px;text-decoration:none}
button.primary{background:#acd6ba;color:#102519;border:0;font-weight:650}button.danger{border-color:#80513f;background:#3b2720}button:disabled{opacity:.4;cursor:not-allowed}.actions{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
#board{max-width:560px;margin:0 auto}#board svg{display:block;width:100%;height:auto}#board svg *{pointer-events:none}#board svg rect.square{pointer-events:auto}#board.interactive rect.square{cursor:pointer}
.player{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:13px 5px;font-size:14px;overflow-wrap:anywhere}.player span{color:#a9bcb2;font-size:12px}
.play{max-width:560px;margin:4px auto 0;display:grid;gap:10px}.controls{max-width:560px;margin:12px auto 0;display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap}
.check{display:flex;gap:8px;align-items:center;font-size:13px;color:#b2c7ba;cursor:pointer}.check input{width:auto;margin:0;padding:0;accent-color:#acd6ba}
.offer{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:10px 12px;border:1px solid #8a7a45;background:#2c2a1a;border-radius:9px}.offer span{flex:1 1 180px;font-size:14px;color:#f1e2b0}.play form{display:flex;gap:8px}.play input{margin-top:0}.play p{margin:0;font-size:13px}.promotion{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.promotion button{font-size:14px}.promotion span{font-size:13px;color:#a9bcb2}
.clock{font-size:32px;font-variant-numeric:tabular-nums;font-weight:650}.status{display:flex;justify-content:space-between;align-items:center;margin:18px 0 8px;gap:12px}.status p{margin:5px 0}.bar{height:4px;background:#30443a;border-radius:5px;margin-bottom:20px;overflow:hidden}#fill{height:100%;background:#acd6ba;width:0;transition:width .1s linear}
.log{max-height:300px;overflow:auto;margin:16px 0}table{width:100%;border-collapse:collapse;font-size:14px;text-align:left}th{color:#a8beb0;font-size:11px;text-transform:uppercase;letter-spacing:1px;position:sticky;top:0;background:#192521}td,th{padding:10px 7px;border-bottom:1px solid #30443a}td small{color:#a4b7ab;margin-left:8px;font-variant-numeric:tabular-nums}.empty{padding:32px 0;text-align:center;color:#8aa394}.notice{color:#e8bc82;min-height:20px;font-size:13px;margin:12px 0}details{margin-top:16px;font-size:13px;color:#a9bcb2}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:220px;overflow:auto;font-size:11px}summary{cursor:pointer}.footnote{font-size:12px;margin-bottom:0}
@media(max-width:800px){body{padding:18px}.layout{grid-template-columns:1fr}header{gap:10px}.fields{grid-template-columns:1fr}}
</style>
<header><div><h1>LLM Chess Arena</h1><p>Models or humans. One board. Every move on the clock.</p></div><span class="tag" id="mode">LOCAL</span></header>
<main class="layout"><section class="panel"><div class="player"><b id="topName">Black</b><span id="topSide">BLACK</span></div><div id="board" aria-label="Live chessboard"></div><div class="player"><b id="bottomName">White</b><span id="bottomSide">WHITE</span></div>
<div class="play" id="playBar" hidden><div class="offer" id="offerBanner" role="status" hidden><span id="offerText"></span><button type="button" class="primary" id="acceptDraw">Accept draw</button><button type="button" id="declineDraw">Decline</button></div><p id="playHint">Click a piece, then a highlighted square. Or type a move.</p>
<div class="promotion" id="promotion" hidden><span>Promote to</span><button type="button" data-piece="q">Queen</button><button type="button" data-piece="r">Rook</button><button type="button" data-piece="b">Bishop</button><button type="button" data-piece="n">Knight</button><button type="button" id="promoCancel">Cancel</button></div>
<form id="moveForm"><input id="typed" autocomplete="off" spellcheck="false" maxlength="16" placeholder="e4, Nf3, O-O or e7e8q" aria-label="Type your move"><button class="primary" type="submit">Play</button></form><label class="check" id="offerRow"><input type="checkbox" id="offerDraw"> Offer a draw with my move</label></div>
<div class="controls" id="controls" hidden><button type="button" id="takeback">Take back</button><button type="button" class="danger" id="resign">Resign</button></div></section>
<section><div class="panel"><h2>Match setup</h2>
<form id="connection" style="margin-top:16px"><label>OpenRouter API key<input id="api_key" type="password" autocomplete="off" spellcheck="false" placeholder="Paste your OpenRouter key" maxlength="1024" required></label><div class="actions" style="margin-top:10px"><button id="connect" type="submit">Use key for this session</button><span id="connectionStatus" class="footnote">Key required</span></div><p class="footnote">Needed only for LLM players. Kept in server memory for this session. Sent only to this local server and OpenRouter; never saved in game logs. Model requests use your OpenRouter credits.</p></form>
<form id="setup"><div class="fields">
<div class="side"><h3>White</h3><label>White player<select id="white_player"><option value="llm">LLM (OpenRouter)</option><option value="human">Human</option></select></label><label id="whiteModelRow">White model ID<input id="white" required placeholder="Enter an OpenRouter model ID" maxlength="200"></label><label id="whiteReasoningRow">White reasoning effort<select id="white_reasoning"><option value="default">Model default</option><option value="none">None</option><option value="minimal">Minimal</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="xhigh">Extra high</option><option value="max">Max</option></select></label></div>
<div class="side"><h3>Black</h3><label>Black player<select id="black_player"><option value="llm">LLM (OpenRouter)</option><option value="human">Human</option></select></label><label id="blackModelRow">Black model ID<input id="black" required placeholder="Enter an OpenRouter model ID" maxlength="200"></label><label id="blackReasoningRow">Black reasoning effort<select id="black_reasoning"><option value="default">Model default</option><option value="none">None</option><option value="minimal">Minimal</option><option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="xhigh">Extra high</option><option value="max">Max</option></select></label></div></div>
<p class="footnote" id="reasoningNote">Choose an effort supported by each model. Model default leaves reasoning unchanged. Higher effort may need more tokens and a longer turn limit; reasoning usually shares the request's token budget.</p>
<div class="small-fields"><label id="llmSecondsRow">Seconds / LLM turn<input id="turn_seconds" type="number" value="120" min="1" max="600" required></label><label id="humanSecondsRow">Seconds / human turn (0 = untimed)<input id="human_seconds" type="number" value="0" min="0" max="3600" required></label><label>Move cap (0 = none)<input id="max_moves" type="number" value="0" min="0" max="1000" required></label><label id="tokensRow">Tokens / request<input id="max_tokens" type="number" value="8192" min="64" max="32768" required></label></div>
<label class="check" id="takebacksRow" style="margin-bottom:14px"><input type="checkbox" id="takebacks" checked> Allow takebacks</label>
<div class="actions"><button class="primary" id="start">Start game</button><button type="button" id="stop" disabled>Stop</button></div></form><div class="notice" id="notice" role="alert"></div>
<p class="footnote">Starts from the standard position and plays automatically until a result. LLM retries share the LLM turn deadline. Human turns are untimed unless you set a limit; running out of time loses. Claimable draws are accepted automatically. Leave the move cap at 0 for a full match.</p></div>
<div class="panel" style="margin-top:18px"><div class="status"><div><h2 id="status" aria-live="polite">Ready</h2><p id="reason">Connecting to the local server…</p></div><div class="clock" id="clock">—</div></div><div class="bar"><div id="fill"></div></div>
<div class="log" id="log"><div class="empty">The first move will appear here.</div></div>
<div class="actions"><button id="pgn" type="button">Download PGN</button><button id="json" type="button">Download JSON log</button></div><details><summary>Request details &amp; errors</summary><pre id="details">No requests yet.</pre></details></div></section></main>
<script>
const token='__TOKEN__';const $=id=>document.getElementById(id);
const FIELDS=['white_player','black_player','white','black','white_reasoning','black_reasoning','turn_seconds','human_seconds','max_moves','max_tokens'];
let current=null,receivedAt=0,lastBoard='',lastMoves='',lastAttempts='',notice='',initialized=false,selected=null,promo=null,turnKey='';
async function api(path,body){const r=await fetch(path,{method:body===undefined?'GET':'POST',headers:{'X-Arena-Token':token,'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});if(!r.ok){const e=await r.json();throw new Error(e.error||'Request failed')}return r;}
const cap=t=>t.charAt(0).toUpperCase()+t.slice(1);
function needsKey(){return $('white_player').value==='llm'||$('black_player').value==='llm';}
function syncPlayers(){for(const side of ['white','black']){const human=$(side+'_player').value==='human';$(side+'ModelRow').hidden=human;$(side+'ReasoningRow').hidden=human;$(side).required=!human;}
const llm=needsKey(),human=$('white_player').value==='human'||$('black_player').value==='human';for(const id of ['reasoningNote','llmSecondsRow','tokensRow'])$(id).hidden=!llm;$('humanSecondsRow').hidden=!human;$('takebacksRow').hidden=!human;}
function squareOf(el){const rect=el&&el.closest?el.closest('rect.square'):null;return rect?[...rect.classList].find(c=>/^[a-h][1-8]$/.test(c))||null:null;}
function rectFor(sq){return $('board').querySelector('rect.square.'+sq);}
function decorate(){const svg=$('board').querySelector('svg');if(!svg)return;svg.querySelectorAll('[data-deco]').forEach(e=>e.remove());svg.querySelectorAll('rect.square').forEach(r=>r.style.fill='');
const live=!!(current&&current.human_to_move);$('board').classList.toggle('interactive',live);if(!live||!selected)return;
const from=rectFor(selected);if(from)from.style.fill='#9fc27a';const done=new Set();
for(const uci of current.legal_moves){const to=uci.slice(2,4);if(!uci.startsWith(selected)||done.has(to))continue;done.add(to);const r=rectFor(to);if(!r)continue;const size=parseFloat(r.getAttribute('width'));const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',parseFloat(r.getAttribute('x'))+size/2);c.setAttribute('cy',parseFloat(r.getAttribute('y'))+size/2);c.setAttribute('r',size*.17);c.setAttribute('fill','rgba(16,37,25,.5)');c.setAttribute('data-deco',to);svg.append(c);}}
function clearSelection(){selected=null;promo=null;$('promotion').hidden=true;decorate();}
async function refresh(){try{render(await(await api('/api/state')).json());}catch(e){}}
async function act(path,body){notice='';try{await api(path,body);clearSelection();await refresh();return true;}catch(e){notice=e.message;$('notice').textContent=notice;return false;}}
async function play(move){if(await act('/api/move',{move,offer_draw:$('offerDraw').checked})){$('typed').value='';$('offerDraw').checked=false;}}
function render(s){current=s;receivedAt=performance.now();$('mode').textContent=(s.demo?'DEMO · RANDOM MOVES':'OPENROUTER · 1v1')+' · v'+s.app_version;
if(!initialized){for(const k of FIELDS){const side=k==='white'||k==='black'?k:null;const human=side&&s.config[side+'_player']==='human';if(s.config[k]!==undefined&&!human)$(k).value=s.config[k];else if(side&&s.demo)$(k).value='demo/random-legal';}if(s.config.takebacks!==undefined)$('takebacks').checked=s.config.takebacks;syncPlayers();initialized=true;}
$('connection').hidden=s.demo;$('connectionStatus').textContent=s.key_ready?'Key loaded · verified when a match starts':(needsKey()?'Key required for LLM players':'Not needed for human-only games');$('connect').disabled=!s.can_start;$('api_key').disabled=!s.can_start;
const key=s.id+':'+s.moves.length+':'+s.status+':'+s.human_to_move;if(key!==turnKey){turnKey=key;selected=null;promo=null;$('promotion').hidden=true;$('offerDraw').checked=false;}
if(s.svg!==lastBoard){$('board').innerHTML=s.svg;lastBoard=s.svg;}decorate();
const top=s.orientation==='black'?'white':'black',bottom=top==='white'?'black':'white';
$('topName').textContent=s.config[top]||cap(top);$('topSide').textContent=top.toUpperCase();$('bottomName').textContent=s.config[bottom]||cap(bottom);$('bottomSide').textContent=bottom.toUpperCase();
const humans=Object.values(s.player_types).filter(p=>p==='human').length;
$('status').textContent=s.status==='running'?(s.human_to_move&&humans===1?'Your move · '+s.active:s.active+' to move'):(s.result==='*'?cap(s.status):'Game over · '+s.result);
$('reason').textContent=s.reason;$('start').disabled=!s.can_start||(needsKey()&&!s.key_ready);$('start').textContent=s.id?'New game':'Start game';$('stop').disabled=s.status!=='running';
$('controls').hidden=!(s.status==='running'&&humans>0);$('takeback').hidden=!s.takebacks_allowed;$('takeback').disabled=!s.can_takeback;
$('resign').hidden=!s.resign_side;if(s.resign_side)$('resign').textContent='Resign as '+s.resign_side;
$('offerBanner').hidden=!s.can_answer_draw;if(s.can_answer_draw){const who=s.draw_offer.toLowerCase();$('offerText').textContent=s.draw_offer+(s.player_types[who]==='llm'?' ('+s.config[who]+')':'')+' offers a draw. Making a move declines it.';}
$('offerRow').hidden=!s.can_offer_draw||s.can_answer_draw;
$('playBar').hidden=!s.human_to_move;$('playHint').textContent=(humans===2?s.active+' to move. ':'')+'Click a piece, then a highlighted square. Or type a move.';
document.querySelectorAll('#setup input, #setup select').forEach(e=>e.disabled=!s.can_start);
$('notice').textContent=notice||s.storage_error||(!s.key_ready&&needsKey()?'Add your OpenRouter key, or set both players to Human.':'');
const signature=JSON.stringify(s.moves);if(signature!==lastMoves){lastMoves=signature;const log=$('log');log.replaceChildren();if(!s.moves.length){const e=document.createElement('div');e.className='empty';e.textContent='The first move will appear here.';log.append(e);}else{const table=document.createElement('table');table.innerHTML='<thead><tr><th>Move</th><th>White</th><th>Black</th></tr></thead>';const body=document.createElement('tbody');for(let i=0;i<s.moves.length;i+=2){const tr=document.createElement('tr');const number=document.createElement('td');number.textContent=i/2+1;tr.append(number);for(const move of [s.moves[i],s.moves[i+1]]){const td=document.createElement('td');if(move){td.textContent=move.san+(move.offer_draw?' (=)':'');td.title=move.model+' · '+move.uci+(move.offer_draw?' · draw offered':'');const timing=document.createElement('small');timing.textContent=move.seconds.toFixed(1)+'s';td.append(timing);}else{td.textContent='—';}tr.append(td);}body.append(tr);}table.append(body);log.append(table);log.scrollTop=log.scrollHeight;}}
const attempts=JSON.stringify(s.attempts);if(attempts!==lastAttempts){lastAttempts=attempts;$('details').textContent=s.attempts.length?JSON.stringify(s.attempts,null,2):'No requests yet.';}
$('pgn').disabled=!s.id;$('json').disabled=!s.id;}
async function poll(){try{render(await(await api('/api/state')).json());}catch(e){$('notice').textContent='Connection lost: '+e.message;$('start').disabled=true;$('stop').disabled=true;current=null;$('clock').textContent='—';}setTimeout(poll,350);}
setInterval(()=>{if(!current)return;const r=current.remaining;if(r===null){$('clock').textContent=current.human_to_move?'∞':'—';$('fill').style.width='0';return;}const left=Math.max(0,r-(performance.now()-receivedAt)/1000);const limit=current.turn_limit||current.config.turn_seconds;$('clock').textContent=left.toFixed(1)+'s';$('fill').style.width=(100*left/limit)+'%';$('fill').style.background=left<5?'#e8a177':'#acd6ba';},80);
$('board').addEventListener('click',e=>{if(!current||!current.human_to_move||promo)return;const sq=squareOf(e.target);if(!sq)return;
if(selected){const matches=current.legal_moves.filter(u=>u.slice(0,4)===selected+sq);if(matches.length===1){play(matches[0]);return;}if(matches.length>1){promo=selected+sq;$('promotion').hidden=false;$('promotion').querySelector('button').focus();return;}}
selected=sq!==selected&&current.legal_moves.some(u=>u.startsWith(sq))?sq:null;decorate();});
document.querySelectorAll('#promotion [data-piece]').forEach(b=>b.onclick=()=>{if(promo)play(promo+b.dataset.piece);});
$('promoCancel').onclick=clearSelection;
$('takeback').onclick=()=>act('/api/takeback',{});
$('acceptDraw').onclick=()=>act('/api/draw',{action:'accept'});
$('declineDraw').onclick=()=>act('/api/draw',{action:'decline'});
$('moveForm').onsubmit=e=>{e.preventDefault();play($('typed').value);};
for(const side of ['white','black'])$(side+'_player').onchange=()=>{syncPlayers();if(current)render(current);};
$('connection').onsubmit=async e=>{e.preventDefault();notice='';$('connect').disabled=true;try{await api('/api/key',{key:$('api_key').value});$('api_key').value='';render(await(await api('/api/state')).json());}catch(e){notice=e.message;}};
$('setup').onsubmit=async e=>{e.preventDefault();notice='';$('start').disabled=true;const body={takebacks:$('takebacks').checked};for(const k of FIELDS)body[k]=$(k).value;try{await api('/api/start',body);await refresh();}catch(e){notice=e.message;}};
$('stop').onclick=async()=>{try{await api('/api/stop',{});}catch(e){notice=e.message;}};
$('resign').onclick=async()=>{if(!current||!current.resign_side||!confirm('Resign as '+current.resign_side+'?'))return;try{await api('/api/resign',{});await refresh();}catch(e){notice=e.message;}};
for(const ext of ['pgn','json'])$(ext).onclick=async()=>{try{const r=await api('/api/export/'+ext);const url=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=url;a.download=(current.id||'chess')+'.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){notice=e.message;}};
poll();</script></html>'''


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
            if path == '/api/models':
                if arena.demo:
                    return self.send(200, {'models': [{'id': 'demo/random-legal', 'name': 'Demo random mover',
                                                       'prompt_per_m': 0, 'completion_per_m': 0, 'context': None,
                                                       'reasoning': False, 'efforts': None}], 'error': None})
                models, error = arena.catalog.get()
                return self.send(200, {'models': models or [], 'error': error})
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
    args = parser.parse_args()
    arena = Arena(args.data_dir, demo_provider if args.demo else openrouter, args.demo)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(arena, secrets.token_urlsafe(32)))
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'LLM Chess v{APP_VERSION}: {url}\nSource: {Path(__file__).resolve()}\nMode: {"DEMO (random legal moves)" if args.demo else "OpenRouter"}\nLogs: {args.data_dir.resolve()}\nPress Ctrl+C to stop.')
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
        server.server_close()


if __name__ == '__main__':
    main()
