"""Tests for llm_chess.py. Stdlib only, no network.

Run:  python -m unittest -v test_llm_chess
"""

import json
import os
import tempfile
import threading
import time
import unittest

import chess

import llm_chess
from llm_chess import Arena, parse_move


class ScriptedProvider:
    """Provider that replies with the given UCI moves in order (one per request)."""

    def __init__(self, moves, delay=0.0):
        self.moves = list(moves)
        self.delay = delay
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, config, board, history, feedback, remaining, control):
        if self.delay and control.event.wait(self.delay):
            raise llm_chess.Cancelled()
        with self.lock:
            self.calls += 1
            move = self.moves.pop(0) if self.moves else 'a1a1'
        return {'content': json.dumps({'move': move}), 'usage': {}, 'model': 'test/scripted'}


def wait_for(predicate, timeout=5.0, message='condition not met'):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


class ArenaTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saved_key = os.environ.pop('OPENROUTER_API_KEY', None)
        self.addCleanup(self._restore_key)

    def _restore_key(self):
        os.environ.pop('OPENROUTER_API_KEY', None)
        if self.saved_key is not None:
            os.environ['OPENROUTER_API_KEY'] = self.saved_key

    def make_arena(self, provider):
        arena = Arena(self.tmp.name, provider)
        self.addCleanup(self._shutdown, arena)
        return arena

    @staticmethod
    def _shutdown(arena):
        arena.stop()
        if arena.worker:
            arena.worker.join(2)

    def wait_finished(self, arena, timeout=5.0):
        wait_for(lambda: arena.status != 'running' and not arena.worker.is_alive(), timeout,
                 f'game did not finish (status={arena.status}, reason={arena.reason})')

    def saved_record(self, arena):
        path = os.path.join(self.tmp.name, arena.game_id + '.json')
        with open(path, encoding='utf-8') as handle:
            return json.load(handle)

    def saved_pgn(self, arena):
        path = os.path.join(self.tmp.name, arena.game_id + '.pgn')
        with open(path, encoding='utf-8') as handle:
            return handle.read()


class ParseMoveTests(unittest.TestCase):
    def test_parse_move_plain_json(self):
        self.assertEqual(parse_move('{"move":"e2e4"}', chess.Board()), chess.Move.from_uci('e2e4'))

    def test_parse_move_fenced_with_prose(self):
        text = 'I like the centre.\n```json\n{"move": "d2d4"}\n```'
        self.assertEqual(parse_move(text, chess.Board()), chess.Move.from_uci('d2d4'))

    def test_parse_move_conflicting_rejected(self):
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            parse_move('{"move":"e2e4"} or maybe {"move":"d2d4"}', chess.Board())

    def test_parse_move_illegal_rejected(self):
        with self.assertRaisesRegex(ValueError, 'illegal'):
            parse_move('{"move":"e2e5"}', chess.Board())


class LlmVsLlmTests(ArenaTestCase):
    def test_llm_vs_llm_fools_mate(self):
        arena = self.make_arena(ScriptedProvider(['f2f3', 'e7e5', 'g2g4', 'd8h4']))
        arena.start({'white': 'test/w', 'black': 'test/b'})
        self.wait_finished(arena)
        self.assertEqual(arena.status, 'finished')
        self.assertEqual(arena.result, '0-1')
        self.assertIn('Checkmate', arena.reason)
        record = self.saved_record(arena)
        self.assertEqual([m['uci'] for m in record['moves']], ['f2f3', 'e7e5', 'g2g4', 'd8h4'])
        self.assertIn('[Result "0-1"]', self.saved_pgn(arena))

    def test_three_invalid_moves_forfeit(self):
        arena = self.make_arena(ScriptedProvider(['e2e5', 'e2e5', 'e2e5']))
        arena.start({'white': 'test/w', 'black': 'test/b'})
        self.wait_finished(arena)
        self.assertEqual(arena.result, '0-1')
        self.assertEqual(arena.reason, 'White returned three invalid moves')
        self.assertEqual(len(arena.attempts), 3)

    def test_start_requires_models_for_llm_sides(self):
        arena = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'white model'):
            arena.start({'white': '', 'black': 'test/b'})
        self.assertIsNone(arena.worker)

    def test_start_requires_key_for_openrouter(self):
        arena = self.make_arena(llm_chess.openrouter)
        with self.assertRaisesRegex(ValueError, 'API key'):
            arena.start({'white': 'test/w', 'black': 'test/b'})


if __name__ == '__main__':
    unittest.main()
