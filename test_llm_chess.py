"""Tests for llm_chess.py. Stdlib only, no network.

Run:  python -m unittest -v test_llm_chess
"""

import http.client
import json
import re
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


HUMAN_WHITE = {'white_player': 'human', 'black_player': 'llm', 'black': 'test/b'}
HUMAN_BLACK = {'white_player': 'llm', 'white': 'test/w', 'black_player': 'human'}
HOT_SEAT = {'white_player': 'human', 'black_player': 'human'}


class HumanPlayerTests(ArenaTestCase):
    def wait_human_turn(self, arena, ply):
        wait_for(lambda: len(arena.moves) == ply and arena.snapshot()['human_to_move'],
                 message=f'human turn at ply {ply} never arrived ({arena.reason})')

    def test_human_vs_llm_full_flow(self):
        provider = ScriptedProvider(['e7e5', 'd8h4'])
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('f2f3')
        self.wait_human_turn(arena, 2)
        arena.human_move('g4')
        self.wait_finished(arena)
        self.assertEqual((arena.status, arena.result), ('finished', '0-1'))
        self.assertIn('Checkmate', arena.reason)
        self.assertEqual(provider.calls, 2)
        self.assertEqual([m['player'] for m in arena.moves], ['human', 'llm', 'human', 'llm'])

    def test_human_accepts_san_and_uci(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.human_move('Nf3')
        self.wait_human_turn(arena, 1)
        arena.human_move(' g8f6 ')
        self.wait_human_turn(arena, 2)
        arena.human_move('e2-e4')
        self.wait_human_turn(arena, 3)
        arena.human_move('E7E5')
        self.wait_human_turn(arena, 4)
        arena.human_move('Bc4')
        self.wait_human_turn(arena, 5)
        arena.human_move('Bc5')
        self.wait_human_turn(arena, 6)
        arena.human_move('0-0')
        self.assertEqual([m['san'] for m in arena.moves], ['Nf3', 'Nf6', 'e4', 'e5', 'Bc4', 'Bc5', 'O-O'])

    def test_human_move_validation_messages(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        for bad, pattern in [('e2e5', 'illegal'), ('Qxh7', 'not a legal move'),
                             ('', 'Enter a move'), (None, 'Enter a move'), ('x' * 50, 'Enter a move')]:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, pattern):
                    arena.human_move(bad)
        self.assertEqual(arena.moves, [])
        self.assertEqual(arena.board.fen(), chess.STARTING_FEN)

    def test_move_rejected_on_llm_turn(self):
        arena = self.make_arena(ScriptedProvider(['e2e4'], delay=0.5))
        arena.start(HUMAN_BLACK)
        with self.assertRaisesRegex(ValueError, 'not your turn'):
            arena.human_move('e2e4')
        self.wait_human_turn(arena, 1)
        arena.human_move('e7e5')
        with self.assertRaisesRegex(ValueError, 'not your turn'):
            arena.human_move('d7d5')
        self.assertEqual(len(arena.moves), 2)

    def test_move_rejected_when_idle(self):
        arena = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'No game is running'):
            arena.human_move('e2e4')

    def test_promotion_requires_piece(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        with arena.lock:
            arena.board = chess.Board('8/4P3/8/8/8/k7/8/K7 w - - 0 1')
        for bad in ('e7e8', 'e8'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, 'promot'):
                    arena.human_move(bad)
        arena.human_move('e8=N')
        self.assertEqual(arena.moves[-1]['uci'], 'e7e8n')

    def test_resign_single_human_on_llm_turn(self):
        arena = self.make_arena(ScriptedProvider(['e2e4'], delay=2))
        arena.start(HUMAN_BLACK)
        self.assertEqual(arena.snapshot()['resign_side'], 'Black')
        arena.resign()
        self.wait_finished(arena)
        self.assertEqual((arena.status, arena.result, arena.reason), ('finished', '1-0', 'Black resigned'))
        self.assertEqual(self.saved_record(arena)['result'], '1-0')

    def test_resign_hot_seat_side_to_move(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 1)
        self.assertEqual(arena.snapshot()['resign_side'], 'Black')
        arena.resign()
        self.wait_finished(arena)
        self.assertEqual((arena.result, arena.reason), ('1-0', 'Black resigned'))

    def test_resign_without_human_rejected(self):
        arena = self.make_arena(ScriptedProvider(['e2e4'], delay=2))
        arena.start({'white': 'test/w', 'black': 'test/b'})
        self.assertIsNone(arena.snapshot()['resign_side'])
        with self.assertRaisesRegex(ValueError, 'human'):
            arena.resign()
        self.assertEqual(arena.status, 'running')

    def test_human_timeout_forfeits(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HUMAN_WHITE, human_seconds=1))
        self.wait_human_turn(arena, 0)
        # The worker arms the human clock just after the turn passes to the human.
        wait_for(lambda: arena.snapshot()['turn_limit'] == 1, message='human clock never armed')
        self.assertGreater(arena.snapshot()['remaining'], 0)
        self.wait_finished(arena, timeout=3)
        self.assertEqual((arena.result, arena.reason), ('0-1', 'White lost on time'))

    def test_untimed_human_has_no_deadline(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        state = arena.snapshot()
        self.assertIsNone(state['remaining'])
        self.assertIsNone(state['turn_limit'])

    def test_move_after_game_over_rejected(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HUMAN_WHITE, human_seconds=1))
        self.wait_finished(arena, timeout=3)
        with self.assertRaisesRegex(ValueError, 'No game is running'):
            arena.human_move('e2e4')
        self.assertEqual(arena.moves, [])

    def test_stop_during_human_wait(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.stop()
        arena.worker.join(1)
        self.assertFalse(arena.worker.is_alive())
        self.assertEqual((arena.status, arena.result), ('stopped', '*'))
        self.assertEqual(self.saved_record(arena)['status'], 'stopped')

    def test_no_key_needed_for_two_humans(self):
        arena = self.make_arena(llm_chess.openrouter)
        arena.start(HOT_SEAT)
        self.assertEqual(arena.config['white'], 'Human')
        self.assertEqual(arena.config['black'], 'Human')

    def test_key_needed_when_llm_side(self):
        arena = self.make_arena(llm_chess.openrouter)
        with self.assertRaisesRegex(ValueError, 'API key'):
            arena.start(HUMAN_WHITE)

    def test_start_validates_player_and_human_seconds(self):
        arena = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'player'):
            arena.start(dict(HOT_SEAT, white_player='robot'))
        for bad in (-1, 3601, 1.5, 'abc'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, 'human_seconds'):
                    arena.start(dict(HOT_SEAT, human_seconds=bad))
        self.assertIsNone(arena.worker)

    def test_records_mark_human_player(self):
        arena = self.make_arena(ScriptedProvider(['e7e5']))
        arena.start(dict(HUMAN_WHITE, black_reasoning='low', human_seconds=30))
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        record = self.saved_record(arena)
        self.assertEqual(record['config']['white_player'], 'human')
        self.assertEqual(record['moves'][0]['player'], 'human')
        self.assertEqual(record['moves'][0]['model'], 'Human')
        self.assertEqual(record['moves'][1]['player'], 'llm')
        pgn = self.saved_pgn(arena)
        for header in ('[White "Human"]', '[Black "test/b"]', '[WhitePlayer "human"]',
                       '[BlackPlayer "llm"]', '[BlackReasoningEffort "low"]', '[HumanTimeControl "1/30"]'):
            self.assertIn(header, pgn)
        self.assertNotIn('WhiteReasoningEffort', pgn)

    def test_snapshot_orientation_and_legal_moves(self):
        arena = self.make_arena(ScriptedProvider(['e2e4'], delay=0.3))
        arena.start(HUMAN_BLACK)
        state = arena.snapshot()
        self.assertEqual(state['orientation'], 'black')
        self.assertFalse(state['human_to_move'])
        self.assertEqual(state['legal_moves'], [])
        self.wait_human_turn(arena, 1)
        state = arena.snapshot()
        self.assertEqual(len(state['legal_moves']), 20)
        self.assertIn('e7e5', state['legal_moves'])
        self.assertEqual(state['player_types'], {'white': 'llm', 'black': 'human'})

    def test_svg_has_clickable_square_classes(self):
        # The browser maps clicks via the last class token of each square rect.
        for players, orientation in [(HUMAN_WHITE, 'white'), (HUMAN_BLACK, 'black'), (HOT_SEAT, 'white')]:
            with self.subTest(orientation=orientation):
                arena = self.make_arena(ScriptedProvider([], delay=2))
                arena.start(players)
                state = arena.snapshot()
                self.assertEqual(state['orientation'], orientation)
                names = re.findall(r'<rect[^>]*class="square [^"]*?([a-h][1-8])"', state['svg'])
                self.assertEqual(sorted(names), sorted(chess.SQUARE_NAMES))
                arena.stop()


class HttpTests(ArenaTestCase):
    def setUp(self):
        super().setUp()
        self.arena = self.make_arena(ScriptedProvider(['e7e5'] * 3))
        self.token = 'test-token'
        self.server = llm_chess.ThreadingHTTPServer(
            ('127.0.0.1', 0), llm_chess.make_handler(self.arena, self.token))
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .05}, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_port

    def call(self, method, path, body=None, token=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        headers = {'Host': f'127.0.0.1:{self.port}', 'Content-Type': 'application/json',
                   'X-Arena-Token': self.token if token is None else token}
        connection.request(method, path, None if body is None else json.dumps(body), headers)
        response = connection.getresponse()
        data = response.read().decode('utf-8')
        connection.close()
        return response.status, data

    def test_http_requires_token(self):
        status, _ = self.call('POST', '/api/move', {'move': 'e4'}, token='wrong')
        self.assertEqual(status, 403)
        status, _ = self.call('POST', '/api/resign', {}, token='')
        self.assertEqual(status, 403)
        status, page = self.call('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn("const token='test-token'", page)

    def test_http_move_and_resign_endpoints(self):
        status, _ = self.call('POST', '/api/start', HUMAN_WHITE)
        self.assertEqual(status, 200)
        wait_for(lambda: self.arena.snapshot()['human_to_move'])
        status, data = self.call('POST', '/api/move', {'move': 'e2e5'})
        self.assertEqual(status, 400)
        self.assertIn('illegal', json.loads(data)['error'])
        status, _ = self.call('POST', '/api/move', {'move': 'e4'})
        self.assertEqual(status, 200)
        wait_for(lambda: len(self.arena.moves) == 2)
        state = json.loads(self.call('GET', '/api/state')[1])
        self.assertEqual([m['san'] for m in state['moves']], ['e4', 'e5'])
        self.assertTrue(state['human_to_move'])
        status, _ = self.call('POST', '/api/resign', {})
        self.assertEqual(status, 200)
        state = json.loads(self.call('GET', '/api/state')[1])
        self.assertEqual((state['status'], state['result'], state['reason']), ('finished', '0-1', 'White resigned'))
        status, data = self.call('POST', '/api/resign', {})
        self.assertEqual(status, 400)


if __name__ == '__main__':
    unittest.main()
