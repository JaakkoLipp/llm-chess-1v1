"""Tests for llm_chess.py. Stdlib only, no network.

Run:  python -m unittest -v test_llm_chess
"""

import http.client
import json
import re
import sys
import os
import tempfile
import threading
import time
import unittest
import unittest.mock

import chess
import chess.engine

import llm_chess
from llm_chess import Arena, build_prompt, parse_move, response_reply


class ScriptedProvider:
    """Provider that replies in order, one reply per request.

    A str reply is a UCI move ({"move": ...}); a dict reply is sent as its JSON
    (optional '__usage' / '__reasoning' become the response usage / reasoning); an exception is raised.
    Records the situation and feedback each request saw.
    """

    def __init__(self, replies, delay=0.0):
        self.replies = list(replies)
        self.delay = delay
        self.calls = 0
        self.situations = []
        self.feedback = []
        self.lock = threading.Lock()

    def __call__(self, config, board, history, feedback, remaining, control, situation):
        if self.delay and control.event.wait(self.delay):
            raise llm_chess.Cancelled()
        with self.lock:
            self.calls += 1
            self.situations.append(dict(situation))
            self.feedback.append(feedback)
            reply = self.replies.pop(0) if self.replies else 'a1a1'
        if isinstance(reply, Exception):
            raise reply
        payload = dict(reply) if isinstance(reply, dict) else {'move': reply}
        usage = payload.pop('__usage', {})
        reasoning = payload.pop('__reasoning', None)
        result = {'content': json.dumps(payload), 'usage': usage, 'model': 'test/scripted'}
        if reasoning:
            control.progress(reasoning, '')
            result['reasoning'] = reasoning
        return result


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
        runner = arena.tournament.runner  # it may still save the tournament file after the game ends
        if runner:
            runner.join(3)

    def wait_finished(self, arena, timeout=5.0):
        wait_for(lambda: arena.status != 'running' and not arena.worker.is_alive(), timeout,
                 f'game did not finish (status={arena.status}, reason={arena.reason})')

    def wait_human_turn(self, arena, ply):
        wait_for(lambda: len(arena.moves) == ply and arena.snapshot()['human_to_move'],
                 message=f'human turn at ply {ply} never arrived ({arena.reason})')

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


V12_PROMPT = (
    'You are playing White. Choose the strongest legal chess move.\n'
    'FEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n'
    'Moves played (SAN): None\n'
    'Legal moves (UCI): ' + ', '.join(m.uci() for m in chess.Board().legal_moves) + '\n'
    'Reply only with a JSON object such as {"move":"e2e4"}. '
    'Use a legal UCI move, including a promotion suffix when required.'
    '\nPrevious attempt failed: bad move')


class PromptAndReplyTests(unittest.TestCase):
    def test_prompt_unchanged_for_llm_vs_llm(self):
        situation = {'opponent_human': False, 'draw_offered': False}
        self.assertEqual(build_prompt(chess.Board(), [], 'bad move', situation), V12_PROMPT)

    def test_prompt_mentions_offers_vs_human(self):
        prompt = build_prompt(chess.Board(), [], '', {'opponent_human': True, 'draw_offered': False})
        self.assertIn('"offer_draw": true', prompt)
        self.assertNotIn('{"draw":"accept"}', prompt)
        prompt = build_prompt(chess.Board(), [], '', {'opponent_human': True, 'draw_offered': True})
        self.assertIn('{"draw":"accept"}', prompt)

    def test_reply_draw_parsing(self):
        board = chess.Board()
        vs_human = {'opponent_human': True, 'draw_offered': False}
        offered = {'opponent_human': True, 'draw_offered': True}
        e4 = chess.Move.from_uci('e2e4')
        self.assertEqual(response_reply({'content': '{"draw":"accept"}'}, board, offered), (None, True, False))
        self.assertEqual(response_reply({'content': 'Fine. {"draw": "Accept"}'}, board, offered), (None, True, False))
        self.assertEqual(response_reply({'content': '{"move":"e2e4"}'}, board, offered), (e4, False, False))
        self.assertEqual(response_reply({'content': '{"move":"e2e4","offer_draw":true}'}, board, vs_human),
                         (e4, False, True))
        self.assertEqual(response_reply({'content': '{"move":"e2e4","offer_draw":true}'}, board,
                                        {'opponent_human': False, 'draw_offered': False}), (e4, False, False))
        self.assertEqual(response_reply({'content': '{"move":"e2e4","draw":"accept"}'}, board, vs_human),
                         (e4, False, False))
        with self.assertRaisesRegex(ValueError, 'no draw offer'):
            response_reply({'content': '{"draw":"accept"}'}, board, vs_human)


class TakebackAndDrawTests(ArenaTestCase):
    def test_takeback_pops_two_on_human_turn(self):
        provider = ScriptedProvider(['e7e5', 'd7d5'])
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        self.assertTrue(arena.snapshot()['can_takeback'])
        arena.takeback()
        self.assertEqual(arena.moves, [])
        self.assertEqual(arena.board.fen(), chess.STARTING_FEN)
        self.assertEqual(arena.takebacks[0]['by'], 'White')
        self.assertEqual([m['san'] for m in arena.takebacks[0]['undone']], ['e4', 'e5'])
        self.wait_human_turn(arena, 0)
        arena.human_move('d4')
        self.wait_human_turn(arena, 2)
        self.assertEqual([m['san'] for m in arena.moves], ['d4', 'd5'])

    def test_takeback_while_llm_thinking_discards_reply(self):
        provider = ScriptedProvider(['e7e5'], delay=0.6)
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        wait_for(lambda: arena.reason == 'Black is thinking')
        self.assertTrue(arena.snapshot()['can_takeback'])
        arena.takeback()
        self.assertEqual(arena.board.fen(), chess.STARTING_FEN)
        wait_for(lambda: any('takeback' in (a['error'] or '') for a in arena.attempts),
                 message='discarded attempt was not logged')
        self.wait_human_turn(arena, 0)
        arena.human_move('d4')
        self.wait_human_turn(arena, 2)
        self.assertEqual([m['san'] for m in arena.moves], ['d4', 'e5'])
        self.assertEqual(provider.calls, 1)

    def test_takeback_nothing_to_undo(self):
        arena = self.make_arena(ScriptedProvider(['e2e4']))
        arena.start(HUMAN_BLACK)
        self.wait_human_turn(arena, 1)
        self.assertFalse(arena.snapshot()['can_takeback'])
        with self.assertRaisesRegex(ValueError, 'Nothing to take back'):
            arena.takeback()
        self.assertEqual(len(arena.moves), 1)

    def test_takeback_disabled(self):
        arena = self.make_arena(ScriptedProvider(['e7e5']))
        arena.start(dict(HUMAN_WHITE, takebacks=False))
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        state = arena.snapshot()
        self.assertFalse(state['takebacks_allowed'])
        self.assertFalse(state['can_takeback'])
        with self.assertRaisesRegex(ValueError, 'off'):
            arena.takeback()

    def test_takeback_llm_vs_llm_rejected(self):
        arena = self.make_arena(ScriptedProvider(['e2e4'], delay=2))
        arena.start({'white': 'test/w', 'black': 'test/b'})
        with self.assertRaisesRegex(ValueError, 'human'):
            arena.takeback()

    def test_hot_seat_takeback_pops_one(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 1)
        arena.human_move('e5')
        self.wait_human_turn(arena, 2)
        arena.takeback()
        self.assertEqual([m['san'] for m in arena.moves], ['e4'])
        self.wait_human_turn(arena, 1)
        self.assertEqual(arena.snapshot()['active'], 'Black')

    def test_hot_seat_takeback_then_move_resets_clock(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HOT_SEAT, human_seconds=3))
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 1)
        time.sleep(1.2)
        arena.takeback()
        arena.human_move('e4')  # same ply count as before the takeback
        wait_for(lambda: (arena.snapshot()['remaining'] or 0) > 2.2, timeout=1,
                 message='Black kept the stale deadline after takeback + re-move')

    def test_human_offer_accepted_by_llm(self):
        provider = ScriptedProvider([{'draw': 'accept'}])
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4', offer_draw=True)
        self.wait_finished(arena)
        self.assertEqual((arena.status, arena.result), ('finished', '1/2-1/2'))
        self.assertIn('Draw by agreement', arena.reason)
        self.assertEqual(provider.situations[0], {'opponent_human': True, 'draw_offered': True})
        self.assertTrue(arena.moves[0]['offer_draw'])
        pgn = self.saved_pgn(arena)
        self.assertIn('[Result "1/2-1/2"]', pgn)
        self.assertIn('Draw offered.', pgn)

    def test_human_offer_declined_by_llm_move(self):
        provider = ScriptedProvider(['e7e5'])
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4', offer_draw=True)
        self.assertEqual(arena.snapshot()['draw_offer'], 'White')
        self.wait_human_turn(arena, 2)
        self.assertIsNone(arena.snapshot()['draw_offer'])
        self.assertEqual(arena.status, 'running')
        self.assertTrue(provider.situations[0]['draw_offered'])

    def test_llm_offer_accepted_by_human(self):
        arena = self.make_arena(ScriptedProvider([{'move': 'e7e5', 'offer_draw': True}]))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        state = arena.snapshot()
        self.assertEqual(state['draw_offer'], 'Black')
        self.assertTrue(state['can_answer_draw'])
        self.assertTrue(arena.moves[1]['offer_draw'])
        arena.answer_draw('accept')
        self.wait_finished(arena)
        self.assertEqual(arena.result, '1/2-1/2')
        self.assertIn('Draw by agreement', arena.reason)

    def test_llm_offer_voided_by_human_move(self):
        arena = self.make_arena(ScriptedProvider([{'move': 'e7e5', 'offer_draw': True}, 'b8c6']))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        arena.human_move('Nf3')
        self.assertIsNone(arena.snapshot()['draw_offer'])
        self.wait_human_turn(arena, 4)
        with self.assertRaisesRegex(ValueError, 'no draw offer'):
            arena.answer_draw('accept')

    def test_answer_draw_validation(self):
        arena = self.make_arena(ScriptedProvider(['e7e5'], delay=0.5))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        with self.assertRaisesRegex(ValueError, 'no draw offer'):
            arena.answer_draw('accept')
        arena.human_move('e4', offer_draw=True)
        with self.assertRaisesRegex(ValueError, 'not your turn'):
            arena.answer_draw('accept')
        self.wait_human_turn(arena, 2)
        with self.assertRaisesRegex(ValueError, 'Invalid draw action'):
            arena.answer_draw('maybe')
        self.assertEqual(arena.status, 'running')

    def test_hot_seat_draw_offer_accept_and_decline(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4', offer_draw=True)
        self.wait_human_turn(arena, 1)
        self.assertTrue(arena.snapshot()['can_answer_draw'])
        arena.answer_draw('decline')
        self.assertIsNone(arena.snapshot()['draw_offer'])
        self.assertIn('declined', arena.reason)
        arena.human_move('e5', offer_draw=True)
        self.wait_human_turn(arena, 2)
        arena.answer_draw('accept')
        self.wait_finished(arena)
        self.assertEqual((arena.result, arena.reason), ('1/2-1/2', 'Draw by agreement (White accepted)'))

    def test_llm_accept_without_offer_is_invalid(self):
        provider = ScriptedProvider([{'draw': 'accept'}, 'e7e5'])
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        self.assertEqual(arena.status, 'running')
        self.assertIn('no draw offer', arena.attempts[0]['error'])
        self.assertIn('no draw offer', provider.feedback[1])

    def test_llm_vs_llm_ignores_offer_flag(self):
        provider = ScriptedProvider([{'move': 'f2f3', 'offer_draw': True}, 'e7e5', 'g2g4', 'd8h4'])
        arena = self.make_arena(provider)
        arena.start({'white': 'test/w', 'black': 'test/b'})
        self.wait_finished(arena)
        self.assertEqual(arena.result, '0-1')
        self.assertFalse(arena.moves[0].get('offer_draw'))
        self.assertEqual(provider.situations, [{'opponent_human': False, 'draw_offered': False}] * 4)

    def test_records_takebacks_and_offers(self):
        arena = self.make_arena(ScriptedProvider(['e7e5', 'e7e5']))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        arena.takeback()
        self.wait_human_turn(arena, 0)
        arena.human_move('e4', offer_draw=True)
        self.wait_human_turn(arena, 2)
        record = self.saved_record(arena)
        self.assertEqual(len(record['takebacks']), 1)
        self.assertTrue(record['config']['takebacks'])
        self.assertTrue(record['moves'][0]['offer_draw'])
        pgn = self.saved_pgn(arena)
        self.assertIn('[Takebacks "1"]', pgn)
        self.assertIn('Draw offered.', pgn)

    def test_input_validation(self):
        arena = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'takebacks'):
            arena.start(dict(HOT_SEAT, takebacks='no'))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        with self.assertRaisesRegex(ValueError, 'offer_draw'):
            arena.human_move('e4', offer_draw='yes')
        self.assertEqual(arena.moves, [])
        self.assertTrue(arena.snapshot()['can_offer_draw'])


CATALOG = {'data': [
    {'id': 'openai/gpt-x', 'name': 'GPT X', 'context_length': 128000,
     'pricing': {'prompt': '0.000003', 'completion': '0.000015'},
     'supported_parameters': ['max_tokens', 'reasoning'],
     'reasoning': {'supported_efforts': ['low', 'medium', 'high']}},
    {'id': 'meta/llama:free', 'name': 'Llama (free)', 'pricing': {'prompt': '0', 'completion': '0'},
     'supported_parameters': ['max_tokens']},
    {'name': 'entry without an id'},
    'not a dict',
]}
SCHOLAR_FEN = 'r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4'


class CatalogTests(ArenaTestCase):
    def catalog(self, fetch=lambda: CATALOG):
        calls = []

        def counted():
            calls.append(1)
            return fetch()
        catalog = llm_chess.ModelCatalog(fetch=counted)
        catalog.calls = calls
        return catalog

    def test_catalog_parse_and_cache(self):
        catalog = self.catalog()
        models, error = catalog.get()
        self.assertIsNone(error)
        self.assertEqual([m['id'] for m in models], ['meta/llama:free', 'openai/gpt-x'])
        gpt = models[1]
        self.assertEqual((gpt['prompt_per_m'], gpt['completion_per_m'], gpt['context']), (3.0, 15.0, 128000))
        self.assertEqual(gpt['efforts'], ['low', 'medium', 'high'])
        self.assertIsNone(models[0]['efforts'])
        catalog.get()
        self.assertEqual(len(catalog.calls), 1)

    def test_catalog_validation_suffixes(self):
        arena = self.make_arena(ScriptedProvider([], delay=2))
        arena.catalog = self.catalog()
        arena.catalog.get()
        arena.start({'white': 'openai/gpt-x:nitro', 'black': 'meta/llama:free'})
        arena.stop()
        arena.worker.join(2)
        with self.assertRaisesRegex(llm_chess.UnknownModel, 'Did you mean: openai/gpt-x'):
            arena.start({'white': 'openai/gpt-y', 'black': 'meta/llama:free'})
        arena.start({'white': 'openai/gpt-y', 'black': 'meta/llama:free', 'skip_model_check': True})
        self.assertEqual(arena.config['white'], 'openai/gpt-y')

    def test_catalog_failure_does_not_block_start(self):
        def broken():
            raise OSError('offline')
        arena = self.make_arena(ScriptedProvider([], delay=2))
        arena.catalog = self.catalog(broken)
        models, error = arena.catalog.get()
        self.assertIsNone(models)
        self.assertIn('OSError', error)
        arena.start({'white': 'anything/goes', 'black': 'test/b'})
        self.assertEqual(arena.status, 'running')
        arena.catalog.get()
        self.assertEqual(len(arena.catalog.calls), 1, 'a failed fetch is not retried immediately')


class OpenRouterContractTests(ArenaTestCase):
    def test_http_error_mapping(self):
        body = json.dumps({'error': {'code': 0, 'message': 'details here'}}).encode()
        for status, pattern, retryable in [(401, 'API key', False), (402, 'credits', False),
                                           (403, 'blocked', False), (404, 'Model not found', False),
                                           (400, 'HTTP 400', False), (408, 'HTTP 408', True),
                                           (429, 'HTTP 429', True), (502, 'HTTP 502', True),
                                           (503, 'HTTP 503', True)]:
            with self.subTest(status=status):
                with self.assertRaisesRegex(llm_chess.ApiError, pattern) as caught:
                    llm_chess.openrouter_result(status, body, None, 'm')
                self.assertEqual(caught.exception.retryable, retryable)
                self.assertIn('details here', str(caught.exception))

    def test_error_inside_200_is_retryable(self):
        raw = json.dumps({'choices': [{'error': {'message': 'provider crashed'}, 'finish_reason': 'error',
                                       'message': {'content': ''}}]}).encode()
        with self.assertRaisesRegex(llm_chess.ApiError, 'provider crashed') as caught:
            llm_chess.openrouter_result(200, raw, None, 'm')
        self.assertTrue(caught.exception.retryable)
        ok = json.dumps({'id': 'gen-1', 'model': 'm', 'choices': [{'message': {'content': '{"move":"e2e4"}'},
                         'finish_reason': 'stop'}], 'usage': {'cost': 0.001}}).encode()
        result = llm_chess.openrouter_result(200, ok, None, 'm')
        self.assertEqual((result['content'], result['usage']['cost']), ('{"move":"e2e4"}', 0.001))

    def test_parse_retry_after(self):
        self.assertEqual(llm_chess.parse_retry_after('7'), 7.0)
        self.assertEqual(llm_chess.parse_retry_after('1000'), 60.0)
        self.assertIsNone(llm_chess.parse_retry_after('Wed, 21 Oct 2026 07:28:00 GMT'))
        self.assertIsNone(llm_chess.parse_retry_after(None))
        with self.assertRaises(llm_chess.ApiError) as caught:
            llm_chess.openrouter_result(429, b'{}', 7.0, 'm')
        self.assertEqual(caught.exception.retry_after, 7.0)

    def test_retry_after_capped_by_deadline(self):
        limited = llm_chess.ApiError('OpenRouter HTTP 429', True, retry_after=30)
        arena = self.make_arena(ScriptedProvider([limited] * 3))
        started = time.monotonic()
        arena.start({'white': 'test/w', 'black': 'test/b', 'turn_seconds': 1})
        self.wait_finished(arena, timeout=4)
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(arena.reason, 'White lost on time')

    def test_truncation_reports_reasoning_tokens(self):
        response = {'content': '', 'finish_reason': 'length',
                    'usage': {'completion_tokens': 100, 'completion_tokens_details': {'reasoning_tokens': 95}}}
        with self.assertRaisesRegex(llm_chess.ApiError, '95 of 100'):
            llm_chess.response_move(response, chess.Board())

    def test_usage_totals_sum_all_attempts(self):
        usage1 = {'prompt_tokens': 100, 'completion_tokens': 20, 'cost': 0.001,
                  'completion_tokens_details': {'reasoning_tokens': 5}}
        usage2 = {'prompt_tokens': 110, 'completion_tokens': 30, 'cost': 0.002}
        arena = self.make_arena(ScriptedProvider([{'move': 'e2e5', '__usage': usage1},
                                                  {'move': 'e2e4', '__usage': usage2}]))
        arena.start(HUMAN_BLACK)
        self.wait_human_turn(arena, 1)
        totals = arena.snapshot()['usage_totals']
        self.assertEqual(totals['White'], {'requests': 2, 'prompt_tokens': 210, 'completion_tokens': 50,
                                           'reasoning_tokens': 5, 'cost': 0.003})
        self.assertEqual(totals['Black']['requests'], 0)
        self.assertEqual(self.saved_record(arena)['usage_totals']['White']['cost'], 0.003)


class PromptStyleTests(ArenaTestCase):
    def test_rich_prompt_contents(self):
        board = chess.Board()
        for san in ('e4', 'e5', 'Qh5'):
            board.push_san(san)
        prompt = build_prompt(board, ['e4', 'e5', 'Qh5'], 'bad', {'opponent_human': True, 'draw_offered': False},
                              'rich')
        self.assertIn('You are playing chess as Black against a human player', prompt)
        self.assertIn('8 | r n b q k b n r', prompt)
        self.assertIn('    a b c d e f g h', prompt)
        self.assertIn('Game so far (PGN): 1. e4 e5 2. Qh5', prompt)
        self.assertIn('Last move: White played Qh5.', prompt)
        self.assertIn('"offer_draw": true', prompt)
        self.assertTrue(prompt.endswith('\nPrevious attempt failed: bad'))
        self.assertNotIn('You are in check', prompt)

    def test_rich_prompt_from_fen_and_check(self):
        board = chess.Board(SCHOLAR_FEN)
        board.push_san('Bxf7+')
        prompt = build_prompt(board, ['Bxf7+'], '', {}, 'rich')
        self.assertIn('Game so far (PGN): 4. Bxf7+', prompt)
        self.assertIn('You are in check.', prompt)
        self.assertIn('another AI model', prompt)
        fresh = build_prompt(chess.Board(), [], '', {}, 'rich')
        self.assertIn('Game so far (PGN): none yet', fresh)
        self.assertNotIn('Last move', fresh)

    def test_prompt_style_config(self):
        provider = ScriptedProvider([], delay=2)
        arena = self.make_arena(provider)
        arena.start({'white': 'test/w', 'black': 'test/b'})
        self.assertEqual(arena.config['prompt_style'], 'classic')
        arena.stop()
        arena.worker.join(2)
        arena.start({'white': 'test/w', 'black': 'test/b', 'prompt_style': 'rich'})
        self.assertEqual(self.saved_record(arena)['config']['prompt_style'], 'rich')
        arena.stop()
        arena.worker.join(2)
        with self.assertRaisesRegex(ValueError, 'prompt style'):
            arena.start({'white': 'test/w', 'black': 'test/b', 'prompt_style': 'fancy'})


class StartFenTests(ArenaTestCase):
    def test_start_fen_game_and_pgn(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HOT_SEAT, start_fen='  ' + SCHOLAR_FEN + ' '))
        self.wait_human_turn(arena, 0)
        self.assertEqual(arena.board.fen(), SCHOLAR_FEN)
        arena.human_move('Qxf7#')
        self.wait_finished(arena)
        self.assertEqual((arena.result, arena.reason), ('1-0', 'Checkmate'))
        pgn = self.saved_pgn(arena)
        self.assertIn(f'[FEN "{SCHOLAR_FEN}"]', pgn)
        self.assertIn('[SetUp "1"]', pgn)
        self.assertIn('4. Qxf7#', pgn)
        self.assertEqual(self.saved_record(arena)['config']['start_fen'], SCHOLAR_FEN)

    def test_start_fen_validation(self):
        arena = self.make_arena(ScriptedProvider([]))
        fools_mate = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'
        for fen, pattern in [('garbage', 'not a valid FEN'),
                             ('8/8/8/8/8/8/8/8 w - - 0 1', 'not a legal'),
                             (fools_mate, 'already over'),
                             ('x' * 200, 'not a valid FEN')]:
            with self.subTest(fen=fen[:20]):
                with self.assertRaisesRegex(ValueError, pattern):
                    arena.start(dict(HOT_SEAT, start_fen=fen))
        self.assertIsNone(arena.worker)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_takeback_from_fen(self):
        arena = self.make_arena(ScriptedProvider(['g8f6']))
        arena.start(dict(HUMAN_WHITE, start_fen=chess.Board().fen().replace(' 0 1', ' 0 1')))
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        arena.takeback()
        self.assertEqual(arena.board.fen(), chess.STARTING_FEN)


def key_error():
    return llm_chess.ApiError('OpenRouter rejected the API key (401). Enter a valid key.', False)


class ReopenTests(ArenaTestCase):
    def test_end_kind_recorded(self):
        cases = [(['f2f3', 'e7e5', 'g2g4', 'd8h4'], None, 'board'),
                 (['e2e5'] * 3, None, 'invalid'),
                 ([key_error()], None, 'error')]
        for replies, extra, kind in cases:
            with self.subTest(kind=kind):
                arena = self.make_arena(ScriptedProvider(replies))
                arena.start({'white': 'test/w', 'black': 'test/b'})
                self.wait_finished(arena)
                self.assertEqual(self.saved_record(arena)['end_kind'], kind)
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.resign()
        self.assertEqual(arena.end_kind, 'resign')
        arena.worker.join(2)
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.stop()
        self.assertEqual(arena.end_kind, 'stopped')

    def test_takeback_after_mate_reopens(self):
        arena = self.make_arena(ScriptedProvider(['e7e5', 'd8h4', 'd7d5']))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('f3')
        self.wait_human_turn(arena, 2)
        arena.human_move('g4')
        self.wait_finished(arena)
        self.assertEqual((arena.result, arena.end_kind), ('0-1', 'board'))
        self.assertTrue(arena.snapshot()['can_takeback'])
        arena.takeback()
        self.assertEqual((arena.status, arena.result, len(arena.moves)), ('running', '*', 2))
        self.assertTrue(arena.worker.is_alive())
        self.wait_human_turn(arena, 2)
        arena.human_move('d4')
        self.wait_human_turn(arena, 4)
        self.assertEqual([m['san'] for m in arena.moves], ['f3', 'e5', 'd4', 'd5'])
        self.assertEqual(self.saved_record(arena)['status'], 'running')

    def test_takeback_after_end_only_for_board_endings(self):
        arena = self.make_arena(ScriptedProvider(['e7e5']))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        arena.resign()
        self.assertFalse(arena.snapshot()['can_takeback'])
        with self.assertRaisesRegex(ValueError, 'No game is running'):
            arena.takeback()
        self.assertEqual(arena.status, 'finished')

    def test_resume_current_interrupted_game(self):
        provider = ScriptedProvider([key_error(), 'e7e5'])
        arena = self.make_arena(provider)
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_finished(arena)
        self.assertEqual((arena.status, arena.end_kind), ('interrupted', 'error'))
        game_id = arena.game_id
        arena.resume()
        self.assertEqual((arena.status, arena.game_id, arena.reason), ('running', game_id, 'Resumed'))
        self.wait_human_turn(arena, 2)
        self.assertEqual([m['san'] for m in arena.moves], ['e4', 'e5'])
        self.assertEqual([a['kind'] for a in arena.attempts], ['api', 'ok'])

    def test_resume_saved_game_by_id(self):
        arena = self.make_arena(ScriptedProvider(['e7e5']))
        arena.start(HUMAN_WHITE)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        self.wait_human_turn(arena, 2)
        arena.stop()
        game_id = arena.game_id
        restarted = self.make_arena(ScriptedProvider(['b8c6']))
        restarted.resume(game_id)
        self.assertEqual(restarted.game_id, game_id)
        self.wait_human_turn(restarted, 2)
        restarted.human_move('Nf3')
        self.wait_human_turn(restarted, 4)
        self.assertEqual([m['san'] for m in self.saved_record(restarted)['moves']], ['e4', 'e5', 'Nf3', 'Nc6'])

    def test_resume_validation(self):
        arena = self.make_arena(ScriptedProvider([], delay=2))
        with self.assertRaisesRegex(ValueError, 'no game to resume'):
            arena.resume()
        arena.start(HUMAN_WHITE)
        with self.assertRaisesRegex(ValueError, 'Stop the current game'):
            arena.resume()
        arena.resign()
        arena.worker.join(2)
        with self.assertRaisesRegex(ValueError, 'Only stopped or interrupted'):
            arena.resume()
        with self.assertRaisesRegex(ValueError, 'Invalid game ID'):
            arena.resume('../../etc/passwd')
        with self.assertRaisesRegex(llm_chess.GameNotFound, 'not found'):
            arena.resume('20260101T000000Z-abcdef')
        demo = Arena(self.tmp.name, ScriptedProvider([]), demo=True)
        arena.start(HOT_SEAT)
        arena.stop()
        arena.worker.join(2)
        with self.assertRaisesRegex(ValueError, 'played in OpenRouter mode'):
            demo.resume(arena.game_id)

    def test_resume_rejects_tampered_moves(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(HOT_SEAT)
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        arena.stop()
        path = os.path.join(self.tmp.name, arena.game_id + '.json')
        record = self.saved_record(arena)
        record['moves'][0]['uci'] = 'e2e5'
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(record, handle)
        restarted = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            restarted.resume(arena.game_id)
        self.assertIsNone(restarted.worker)

    def test_attempt_kinds(self):
        arena = self.make_arena(ScriptedProvider(['e2e5', llm_chess.ApiError('OpenRouter HTTP 503', True), 'e2e4']))
        arena.start(HUMAN_BLACK)
        self.wait_human_turn(arena, 1)
        self.assertEqual([a['kind'] for a in arena.attempts], ['invalid', 'api', 'ok'])


def write_record(directory, game_id, white, black, result, status='finished', demo=False,
                 white_player='llm', black_player='llm', attempts=(), moves=(), white_reasoning='default'):
    config = {'white': white, 'black': black, 'white_player': white_player, 'black_player': black_player,
              'white_reasoning': white_reasoning, 'black_reasoning': 'default'}
    record = {'app_version': '1.5.0', 'id': game_id, 'demo': demo, 'config': config, 'status': status,
              'result': result, 'reason': 'test', 'fen': chess.STARTING_FEN, 'moves': list(moves),
              'attempts': list(attempts), 'takebacks': []}
    path = os.path.join(directory, game_id + '.json')
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(record, handle)
    return path


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.library = llm_chess.GameLibrary(self.dir)

    def test_library_lists_newest_first(self):
        for stamp in ('20261101T100000Z-000001', '20261103T100000Z-000003', '20261102T100000Z-000002'):
            write_record(self.dir, stamp, 'a/x', 'b/y', '1-0')
        with open(os.path.join(self.dir, 'notes.json'), 'w') as handle:
            handle.write('{}')
        games = self.library.summaries()
        self.assertEqual([g['id'] for g in games],
                         ['20261103T100000Z-000003', '20261102T100000Z-000002', '20261101T100000Z-000001'])
        self.assertEqual(games[0]['date'], '2026-11-03 10:00')
        self.assertEqual(games[0]['sides']['White']['key'], 'a/x')

    def test_library_skips_corrupt(self):
        write_record(self.dir, '20261101T100000Z-000001', 'a/x', 'b/y', '1-0')
        with open(os.path.join(self.dir, '20261102T100000Z-000002.json'), 'w') as handle:
            handle.write('not json')
        with open(os.path.join(self.dir, '20261103T100000Z-000003.json'), 'w') as handle:
            json.dump({'id': '20261103T100000Z-000003', 'config': {}, 'moves': 'oops'}, handle)
        with open(os.path.join(self.dir, '20261104T100000Z-000004.json'), 'w') as handle:
            json.dump({'id': '20261101T100000Z-000001', 'config': {}, 'moves': []}, handle)
        self.assertEqual([g['id'] for g in self.library.summaries()], ['20261101T100000Z-000001'])

    def test_library_rejects_bad_ids(self):
        for bad in ('../secret', '20261101T100000Z-00000g', '', None, '20261101T100000Z-000001/../x'):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, 'Invalid game ID'):
                    self.library.load(bad)

    def test_library_cache_invalidates_on_change(self):
        path = write_record(self.dir, '20261101T100000Z-000001', 'a/x', 'b/y', '1-0')
        self.assertEqual(self.library.summaries()[0]['result'], '1-0')
        write_record(self.dir, '20261101T100000Z-000001', 'a/x', 'b/y', '0-1')
        stat = os.stat(path)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        self.assertEqual(self.library.summaries()[0]['result'], '0-1')

    def test_leaderboard_elo_and_metrics(self):
        ok = {'side': 'White', 'error': None, 'kind': 'ok', 'response': {'usage': {'cost': 0.01}}}
        bad = {'side': 'White', 'error': 'e2e5 is illegal', 'kind': 'invalid', 'response': {'usage': {'cost': 0.01}}}
        moves = [{'side': 'White', 'seconds': 2.0}, {'side': 'Black', 'seconds': 4.0}]
        write_record(self.dir, '20261101T100000Z-000001', 'a/x', 'b/y', '1-0', attempts=[ok, bad], moves=moves)
        write_record(self.dir, '20261102T100000Z-000002', 'a/x', 'b/y', '1-0', attempts=[ok], moves=moves)
        write_record(self.dir, '20261103T100000Z-000003', 'b/y', 'a/x', '1/2-1/2')
        write_record(self.dir, '20261104T100000Z-000004', 'a/x', 'b/y', '0-1', demo=True)
        write_record(self.dir, '20261105T100000Z-000005', 'Human', 'Human', '1-0',
                     white_player='human', black_player='human')
        write_record(self.dir, '20261106T100000Z-000006', 'Human', 'a/x', '*', status='interrupted',
                     white_player='human')
        write_record(self.dir, '20261107T100000Z-000007', 'a/x', 'c/z', '1-0', white_reasoning='high')
        board = {p['key']: p for p in llm_chess.leaderboard(self.library.summaries())}
        self.assertEqual(set(board), {'a/x', 'b/y', 'Human', 'a/x (high)', 'c/z'})
        a, b = board['a/x'], board['b/y']
        self.assertEqual((a['rated'], a['wins'], a['draws'], a['losses']), (3, 2, 1, 0))
        self.assertAlmostEqual(a['elo'], 1528, delta=1)
        self.assertAlmostEqual(b['elo'], 1472, delta=1)
        self.assertEqual(a['score'], 83.3)
        self.assertEqual(a['invalid_rate'], 33.3)
        self.assertEqual(a['games'], 4)
        self.assertEqual(a['avg_cost'], 0.0075)
        self.assertEqual(a['avg_move_seconds'], 2.0)
        self.assertIsNone(board['Human']['elo'])
        self.assertEqual(board['Human']['games'], 1)
        self.assertEqual(list(board)[:2], ['a/x', 'a/x (high)'])

    def test_leaderboard_classifies_legacy_attempts(self):
        attempts = [{'side': 'White', 'error': None}, {'side': 'White', 'error': 'e2e5 is illegal in this position'},
                    {'side': 'White', 'error': 'OpenRouter HTTP 429'}, {'side': 'White', 'error': 'Turn deadline exceeded'},
                    {'side': 'White', 'error': 'Discarded: position changed by a takeback'}]
        write_record(self.dir, '20261101T100000Z-000001', 'a/x', 'b/y', '1-0', attempts=attempts)
        side = self.library.summaries()[0]['sides']['White']
        self.assertEqual((side['ok'], side['invalid'], side['api'], side['timeout'], side['discarded']), (1, 1, 1, 1, 1))
        self.assertEqual(llm_chess.leaderboard(self.library.summaries())[0]['invalid_rate'], 50.0)


class FakeOpenRouter:
    """Local stand-in for openrouter.ai: replies to one POST with a status and body chunks."""

    def __init__(self, test, status=200, chunks=(), headers=None):
        self.status, self.chunks, self.headers, self.requests = status, list(chunks), headers or {}, []
        outer = self

        class Handler(llm_chess.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                self.send_response(outer.status)
                self.send_header('Content-Type', 'text/event-stream' if outer.status == 200 else 'application/json')
                for key, value in outer.headers.items():
                    self.send_header(key, value)
                self.end_headers()
                for chunk in outer.chunks:
                    self.wfile.write(chunk.encode())
                    self.wfile.flush()

        self.server = llm_chess.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .05}, daemon=True).start()
        test.addCleanup(self.server.server_close)
        test.addCleanup(self.server.shutdown)
        port = self.server.server_port
        original = llm_chess.openrouter_connection
        llm_chess.openrouter_connection = lambda timeout: http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
        test.addCleanup(setattr, llm_chess, 'openrouter_connection', original)
        os.environ['OPENROUTER_API_KEY'] = 'sk-or-test'


def sse(*events):
    return [': OPENROUTER PROCESSING\n\n'] + [f'data: {json.dumps(e) if not isinstance(e, str) else e}\n\n' for e in events]


class ReasoningTests(ArenaTestCase):
    CONFIG = {'white': 'm/x', 'black': 'm/y', 'max_tokens': 100, 'stream_reasoning': True}

    def call_openrouter(self, config=None):
        control = llm_chess.RequestControl()
        seen = []
        control.on_progress = lambda reasoning, content: seen.append(reasoning)
        result = llm_chess.openrouter(config or self.CONFIG, chess.Board(), [], '', 5, control, {})
        return result, seen

    def test_reasoning_from_message(self):
        raw = json.dumps({'choices': [{'message': {'content': '{"move":"e2e4"}', 'reasoning': 'Center first.'},
                                       'finish_reason': 'stop'}]}).encode()
        self.assertEqual(llm_chess.openrouter_result(200, raw, None, 'm')['reasoning'], 'Center first.')
        details = [{'type': 'reasoning.summary', 'summary': 'Summary.'}, {'type': 'reasoning.encrypted', 'data': 'xx'},
                   {'type': 'reasoning.text', 'text': 'Detail.'}]
        raw = json.dumps({'choices': [{'message': {'content': 'x', 'reasoning_details': details}}]}).encode()
        self.assertEqual(llm_chess.openrouter_result(200, raw, None, 'm')['reasoning'], 'Summary.\n\nDetail.')
        raw = json.dumps({'choices': [{'message': {'content': 'x'}}]}).encode()
        self.assertEqual(llm_chess.openrouter_result(200, raw, None, 'm')['reasoning'], '')
        long = 'a' * 30000 + 'END'
        raw = json.dumps({'choices': [{'message': {'content': 'x', 'reasoning': long}}]}).encode()
        kept = llm_chess.openrouter_result(200, raw, None, 'm')['reasoning']
        self.assertTrue(kept.endswith('END') and len(kept) <= 20002)

    def test_stream_collects_content_reasoning_and_usage(self):
        server = FakeOpenRouter(self, chunks=sse(
            {'id': 'gen-1', 'model': 'm/x', 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': '', 'reasoning': 'Think '}}]},
            {'choices': [{'delta': {'reasoning': 'hard.'}}]},
            {'choices': [{'delta': {'content': '{"move":'}}]},
            {'choices': [{'delta': {'content': '"e2e4"}'}, 'finish_reason': 'stop'}]},
            {'choices': [{'delta': {'content': ''}, 'finish_reason': 'stop'}],
             'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'cost': 0.001}},
            '[DONE]'))
        result, seen = self.call_openrouter()
        self.assertEqual((result['content'], result['reasoning']), ('{"move":"e2e4"}', 'Think hard.'))
        self.assertEqual((result['usage']['cost'], result['finish_reason'], result['id']), (0.001, 'stop', 'gen-1'))
        self.assertEqual(seen[-1], 'Think hard.')
        self.assertIs(server.requests[0]['stream'], True)

    def test_stream_reasoning_details_and_missing_done(self):
        FakeOpenRouter(self, chunks=sse(
            {'choices': [{'delta': {'reasoning_details': [{'type': 'reasoning.text', 'text': 'A'}]}}]},
            {'choices': [{'delta': {'reasoning_details': [{'type': 'reasoning.text', 'text': 'B'}]}}]},
            {'choices': [{'delta': {'content': '{"move":"d2d4"}'}, 'finish_reason': 'stop'}]}))
        result, _ = self.call_openrouter()
        self.assertEqual((result['content'], result['reasoning']), ('{"move":"d2d4"}', 'AB'))

    def test_stream_mid_error_is_retryable(self):
        FakeOpenRouter(self, chunks=sse(
            {'choices': [{'delta': {'reasoning': 'hmm'}}]},
            {'error': {'code': 502, 'message': 'Provider disconnected unexpectedly'},
             'choices': [{'index': 0, 'delta': {'content': ''}, 'finish_reason': 'error'}]}))
        with self.assertRaisesRegex(llm_chess.ApiError, 'Provider disconnected') as caught:
            self.call_openrouter()
        self.assertTrue(caught.exception.retryable)

    def test_stream_http_error_uses_error_contract(self):
        FakeOpenRouter(self, status=402, chunks=[json.dumps({'error': {'code': 402, 'message': 'no credits'}})])
        with self.assertRaisesRegex(llm_chess.ApiError, 'credits') as caught:
            self.call_openrouter()
        self.assertFalse(caught.exception.retryable)

    def test_non_stream_request_flag(self):
        server = FakeOpenRouter(self, chunks=[json.dumps({'choices': [{'message': {'content': '{"move":"e2e4"}',
                                                                                 'reasoning': 'R'}}]})])
        result, _ = self.call_openrouter(dict(self.CONFIG, stream_reasoning=False))
        self.assertEqual(result['reasoning'], 'R')
        self.assertIs(server.requests[0]['stream'], False)

    def test_moves_keep_reasoning_but_snapshot_strips_it(self):
        arena = self.make_arena(ScriptedProvider([{'move': 'e2e4', '__reasoning': 'Open the center.'}]))
        arena.start(HUMAN_BLACK)
        self.wait_human_turn(arena, 1)
        self.assertEqual(arena.moves[0]['reasoning'], 'Open the center.')
        state = arena.snapshot()
        self.assertNotIn('reasoning', state['moves'][0])
        self.assertTrue(state['moves'][0]['has_reasoning'])
        self.assertNotIn('reasoning', state['attempts'][0]['response'])
        self.assertIsNone(state['thinking'])
        self.assertEqual(arena.move_reasoning(1)['reasoning'], 'Open the center.')
        self.assertEqual(self.saved_record(arena)['moves'][0]['reasoning'], 'Open the center.')
        with self.assertRaisesRegex(ValueError, 'No move'):
            arena.move_reasoning(5)

    def test_thinking_is_live_during_the_turn(self):
        release = threading.Event()

        def slow(config, board, history, feedback, remaining, control, situation):
            control.progress('Considering e4 and d4', '')
            release.wait(3)
            return {'content': '{"move":"e2e4"}', 'usage': {}, 'reasoning': 'Considering e4 and d4. e4.'}
        arena = self.make_arena(slow)
        arena.start(HUMAN_BLACK)
        wait_for(lambda: arena.snapshot()['thinking'] is not None)
        self.assertEqual(arena.snapshot()['thinking'], {'side': 'White', 'model': 'test/w', 'ply': 1,
                                                        'text': 'Considering e4 and d4'})
        release.set()
        self.wait_human_turn(arena, 1)
        self.assertIsNone(arena.snapshot()['thinking'])

    def test_demo_provider_streams_reasoning(self):
        control = llm_chess.RequestControl()
        seen = []
        control.on_progress = lambda reasoning, content: seen.append(reasoning)
        result = llm_chess.demo_provider({}, chess.Board(), [], '', 5, control, {})
        self.assertTrue(result['reasoning'])
        self.assertGreaterEqual(len(seen), 2)

    def test_stream_setting_validated(self):
        arena = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'stream_reasoning'):
            arena.start(dict(HOT_SEAT, stream_reasoning='yes'))
        arena.start(dict(HOT_SEAT, stream_reasoning=True))
        self.assertTrue(arena.config['stream_reasoning'])


class FakeEngine:
    def __init__(self, score=None, fail=0, calls=None):
        self.score = score or chess.engine.PovScore(chess.engine.Cp(120), chess.WHITE)
        self.fail, self.calls = fail, calls if calls is not None else []
        self.id = {'name': 'FakeFish 1'}

    def analyse(self, board, limit):
        self.calls.append(board.fen())
        if self.fail:
            self.fail -= 1
            raise chess.engine.EngineTerminatedError('crashed')
        return {'score': self.score}

    def quit(self):
        pass


FOOLS_MATE = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'


class EvalTests(ArenaTestCase):
    def test_eval_from_score(self):
        Pov = chess.engine.PovScore
        result = llm_chess.eval_from_score(Pov(chess.engine.Cp(120), chess.WHITE).white())
        self.assertEqual((result['cp'], result['label'], result['white_win']), (120, '+1.2', 60.9))
        self.assertEqual(llm_chess.eval_from_score(Pov(chess.engine.Cp(-250), chess.WHITE).white())['label'], '-2.5')
        self.assertEqual(llm_chess.eval_from_score(Pov(chess.engine.Cp(0), chess.WHITE).white())['label'], '0.0')
        self.assertEqual(llm_chess.eval_from_score(Pov(chess.engine.Cp(-4), chess.WHITE).white())['label'], '0.0')
        mate = llm_chess.eval_from_score(Pov(chess.engine.Mate(3), chess.WHITE).white())
        self.assertEqual((mate['mate'], mate['label'], mate['white_win']), (3, 'M3', 100.0))
        mated = llm_chess.eval_from_score(Pov(chess.engine.Mate(2), chess.BLACK).white())
        self.assertEqual((mated['label'], mated['white_win']), ('-M2', 0.0))

    def test_finished_positions_need_no_engine(self):
        calls = []
        service = llm_chess.EvalService(factory=lambda: FakeEngine(calls=calls))
        self.assertEqual(service.evaluate(FOOLS_MATE)['label'], '0-1')
        self.assertEqual(service.evaluate('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')['white_win'], 50.0)
        self.assertEqual(calls, [])

    def test_background_eval_and_cache(self):
        calls = []
        service = llm_chess.EvalService(factory=lambda: FakeEngine(calls=calls))
        service.request(chess.STARTING_FEN)
        wait_for(lambda: service.cached(chess.STARTING_FEN) is not None)
        service.request(chess.STARTING_FEN)
        self.assertEqual(service.evaluate(chess.STARTING_FEN)['label'], '+1.2')
        self.assertEqual(len(calls), 1)
        self.assertEqual(service.info(), {'available': True, 'name': 'FakeFish 1', 'error': None})

    def test_engine_missing_or_crashing(self):
        def missing():
            raise FileNotFoundError('stockfish')
        service = llm_chess.EvalService(factory=missing)
        self.assertIsNone(service.evaluate(chess.STARTING_FEN))
        self.assertFalse(service.info()['available'])
        self.assertIn('FileNotFoundError', service.info()['error'])
        engines = iter([FakeEngine(fail=1), FakeEngine()])
        flaky = llm_chess.EvalService(factory=lambda: next(engines))
        self.assertEqual(flaky.evaluate(chess.STARTING_FEN)['label'], '+1.2')
        self.assertTrue(flaky.info()['available'])

    def test_arena_records_move_evals(self):
        service = llm_chess.EvalService(factory=lambda: FakeEngine())
        arena = Arena(self.tmp.name, ScriptedProvider([]), evaluator=service)
        self.addCleanup(self._shutdown, arena)
        arena.start(HOT_SEAT)
        wait_for(lambda: arena.snapshot()['eval'] is not None, message='start position never evaluated')
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        wait_for(lambda: 'eval' in arena.moves[0], message='move eval never stored')
        self.assertEqual(arena.moves[0]['eval'], {'cp': 120, 'mate': None, 'white_win': 60.9})
        wait_for(lambda: self.saved_record(arena)['moves'][0].get('eval') is not None)
        state = arena.snapshot()
        self.assertEqual((state['eval']['label'], state['engine']['available']), ('+1.2', True))
        arena.takeback()
        self.assertEqual(arena.snapshot()['eval']['label'], '+1.2', 'cached start position shown after takeback')

    def test_no_engine_snapshot(self):
        arena = self.make_arena(ScriptedProvider([]))
        state = arena.snapshot()
        self.assertIsNone(state['eval'])
        self.assertFalse(state['engine']['available'])

    def test_find_stockfish(self):
        tool = os.path.join(self.tmp.name, 'fish')
        with open(tool, 'w') as handle:
            handle.write('#!/bin/sh\n')
        os.chmod(tool, 0o755)
        self.assertEqual(llm_chess.find_stockfish(tool), tool)
        os.environ['STOCKFISH_PATH'] = tool
        self.addCleanup(os.environ.pop, 'STOCKFISH_PATH', None)
        self.assertEqual(llm_chess.find_stockfish(), tool)
        self.assertIsNone(llm_chess.find_stockfish(os.path.join(self.tmp.name, 'missing'), candidates=()))

    @unittest.skipUnless(llm_chess.find_stockfish(), 'Stockfish is not installed')
    def test_eval_real_stockfish(self):
        service = llm_chess.EvalService(llm_chess.find_stockfish())
        self.addCleanup(service.close)
        start = service.evaluate(chess.STARTING_FEN)
        self.assertIsNotNone(start['cp'])
        self.assertLess(abs(start['cp']), 150)
        mate = service.evaluate('r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4')
        self.assertEqual((mate['mate'], mate['label']), (1, 'M1'))
        self.assertTrue(service.info()['name'].startswith('Stockfish'))


class BracketProvider:
    """Model-driven play: 'win/*' mates 'lose/*' with either colour; two 'lose/*' shuffle to a repetition draw."""
    SCRIPTS = {(True, 'win'): ['e2e4', 'f1c4', 'd1h5', 'h5f7'], (False, 'win'): ['e7e5', 'd8h4'],
               (True, 'lose'): ['f2f3', 'g2g4'], (False, 'lose'): ['a7a6', 'a6a5', 'a5a4']}
    SHUFFLE = {True: ('b1c3', 'c3b1'), False: ('b8c6', 'c6b8')}

    def __init__(self, broken=()):
        self.broken, self.lock, self.calls = set(broken), threading.Lock(), 0

    def __call__(self, config, board, history, feedback, remaining, control, situation):
        model = config['white'] if board.turn else config['black']
        with self.lock:
            self.calls += 1
            if model in self.broken:
                self.broken.discard(model)
                raise llm_chess.ApiError('Not enough OpenRouter credits (402). Add credits, then start a new game.', False)
        script, n = self.SCRIPTS[(board.turn, model.split('/')[0])], len(board.move_stack) // 2
        options = ([script[n]] if n < len(script) else []) + list(self.SHUFFLE[board.turn])
        uci = next((u for u in options if chess.Move.from_uci(u) in board.legal_moves), None)
        uci = uci or next(iter(board.legal_moves)).uci()
        return {'content': json.dumps({'move': uci}), 'usage': {}, 'model': model}


def entrants(*models):
    return [{'model': model, 'effort': 'default'} for model in models]


class TournamentTests(ArenaTestCase):
    def make(self, provider=None):
        return self.make_arena(provider or BracketProvider())

    def wait_tournament(self, arena, statuses=('finished',), timeout=20):
        wait_for(lambda: arena.tournament.view()['status'] in statuses, timeout,
                 f'tournament stuck: {arena.tournament.view() and arena.tournament.view()["message"]}')
        return arena.tournament.view()

    def test_bracket_positions(self):
        self.assertEqual(llm_chess.bracket_positions(2), [1, 2])
        self.assertEqual(llm_chess.bracket_positions(4), [1, 4, 2, 3])
        self.assertEqual(llm_chess.bracket_positions(8), [1, 8, 4, 5, 2, 7, 3, 6])

    def test_knockout_with_armageddon_tiebreak(self):
        arena = self.make()
        arena.tournament.start({'participants': entrants('win/a', 'lose/b', 'lose/c', 'lose/d'), 'max_moves': 30})
        state = self.wait_tournament(arena)
        keys = {p['seed']: p['key'] for p in state['participants']}
        self.assertEqual(keys[state['champion']], 'win/a')
        semi1, semi2 = state['rounds'][0]
        self.assertEqual((semi1['a'], semi1['b'], semi1['winner']), (1, 4, 1))
        self.assertEqual([(g['white'], g['black'], g['result']) for g in semi2['games']],
                         [(2, 3, '1/2-1/2'), (2, 3, '1/2-1/2')])
        self.assertTrue(semi2['games'][1]['armageddon'])
        self.assertEqual(semi2['winner'], 3, 'Armageddon draw goes to Black, the lower seed')
        final = state['rounds'][1][0]
        self.assertEqual((final['a'], final['b'], final['winner']), (1, 3, 1))
        record = arena.library.load(final['games'][0]['game_id'])
        self.assertEqual(record['config']['event'], 'Knockout of 4 · Final · Game 1')
        self.assertFalse(record['config']['takebacks'])
        self.assertIn('[Event "Knockout of 4', arena.pgn())

    def test_two_game_matches_swap_colours(self):
        arena = self.make()
        arena.tournament.start({'participants': entrants('lose/x', 'win/y'), 'games_per_match': 2, 'max_moves': 30})
        state = self.wait_tournament(arena)
        final = state['rounds'][0][0]
        self.assertEqual([(g['white'], g['black'], g['result']) for g in final['games']], [(1, 2, '0-1'), (2, 1, '1-0')])
        self.assertEqual((final['score'], state['champion']), ([0.0, 2.0], 2))

    def test_byes_for_top_seeds(self):
        arena = self.make()
        arena.tournament.start({'participants': entrants('win/a', 'lose/b', 'lose/c'), 'max_moves': 30})
        state = self.wait_tournament(arena)
        bye = state['rounds'][0][0]
        self.assertEqual((bye['a'], bye['b'], bye['winner'], bye['games']), (1, None, 1, []))
        self.assertEqual(state['champion'], 1)

    def test_error_pauses_and_continue_resumes_the_same_game(self):
        arena = self.make(BracketProvider(broken={'win/a'}))
        arena.tournament.start({'participants': entrants('win/a', 'lose/b'), 'max_moves': 30})
        state = self.wait_tournament(arena, ('paused',))
        self.assertIn('credits', state['message'])
        game_id = state['rounds'][0][0]['games'][0]['game_id']
        arena.tournament.resume()
        state = self.wait_tournament(arena)
        games = state['rounds'][0][0]['games']
        self.assertEqual((len(games), games[0]['game_id'], games[0]['result']), (1, game_id, '1-0'))

    def test_pause_waits_for_game_and_restart_comes_back_paused(self):
        arena = self.make(BracketProvider(broken={'win/a'}))
        arena.tournament.start({'participants': entrants('win/a', 'lose/b', 'lose/c', 'lose/d'), 'max_moves': 30})
        self.wait_tournament(arena, ('paused',))
        path = os.path.join(self.tmp.name, 'tournaments', arena.tournament.view()['id'] + '.json')
        with open(path, encoding='utf-8') as handle:
            saved = json.load(handle)
        saved['status'] = 'running'
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(saved, handle)
        restarted = self.make_arena(BracketProvider())
        state = restarted.tournament.view()
        self.assertEqual((state['id'], state['status']), (saved['id'], 'paused'))
        self.assertIn('restarted', state['message'])
        restarted.tournament.resume()
        final = self.wait_tournament(restarted)
        self.assertEqual({p['seed']: p['key'] for p in final['participants']}[final['champion']], 'win/a')

    def test_abandon_stops_the_game(self):
        arena = self.make(ScriptedProvider([], delay=2))
        arena.tournament.start({'participants': entrants('m/a', 'm/b')})
        wait_for(lambda: arena.status == 'running')
        arena.tournament.abandon()
        self.assertEqual(arena.tournament.view()['status'], 'abandoned')
        arena.worker.join(3)
        self.assertEqual(arena.status, 'stopped')
        self.assertEqual(arena.tournament.view()['status'], 'abandoned')

    def test_tournament_validation(self):
        arena = self.make()
        for values, pattern in [({'participants': entrants('a/x')}, 'between 2 and 16'),
                                ({'participants': entrants(*[f'a/{i}' for i in range(17)])}, 'between 2 and 16'),
                                ({'participants': entrants('a/x', 'a/x')}, 'listed twice'),
                                ({'participants': entrants('a/x', '')}, 'needs a model'),
                                ({'participants': [{'model': 'a/x', 'effort': 'huge'}, {'model': 'a/y'}]}, 'effort'),
                                ({'participants': entrants('a/x', 'a/y'), 'games_per_match': 3}, 'games_per_match'),
                                ({'participants': entrants('a/x', 'a/y'), 'turn_seconds': 0}, 'turn_seconds')]:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    arena.tournament.start(values)
        self.assertIsNone(arena.tournament.view())
        keyless = self.make_arena(llm_chess.openrouter)
        with self.assertRaisesRegex(ValueError, 'API key'):
            keyless.tournament.start({'participants': entrants('a/x', 'a/y')})
        arena.start(HOT_SEAT)
        with self.assertRaisesRegex(ValueError, 'Stop the current game'):
            arena.tournament.start({'participants': entrants('a/x', 'a/y')})

    def test_snapshot_brief(self):
        arena = self.make(ScriptedProvider([], delay=2))
        self.assertIsNone(arena.snapshot()['tournament'])
        arena.tournament.start({'participants': entrants('m/a', 'm/b'), 'name': 'Cup'})
        wait_for(lambda: arena.snapshot()['tournament']['current'] is not None)
        brief = arena.snapshot()['tournament']
        self.assertEqual((brief['name'], brief['status'], brief['current']), ('Cup', 'running', 'Final · Game 1'))
        arena.tournament.abandon()


def fake_cli(directory, name, lines, exit_code=0, sleep=0.0, stderr=''):
    """Executable stand-in for a CLI: records argv/stdin, prints JSON lines, exits."""
    path = os.path.join(directory, name)
    script = (f'#!{sys.executable}\n'
              'import json, os, sys, time\n'
              f'log = {os.path.join(directory, name + ".log")!r}\n'
              'prompt = sys.stdin.read()\n'
              'json.dump({"argv": sys.argv[1:], "stdin": prompt, "cwd": os.getcwd(), "pid": os.getpid(), '
              '"key": os.environ.get("OPENROUTER_API_KEY")}, open(log, "w"))\n'
              f'for line in {lines!r}:\n'
              '    print(json.dumps(line) if not isinstance(line, str) else line, flush=True)\n'
              f'    time.sleep({sleep!r})\n'
              f'sys.stderr.write({stderr!r})\n'
              f'sys.exit({exit_code})\n')
    with open(path, 'w') as handle:
        handle.write(script)
    os.chmod(path, 0o755)
    return path


def cli_log(directory, name):
    with open(os.path.join(directory, name + '.log')) as handle:
        return json.load(handle)


CLAUDE_STREAM = [
    {'type': 'system', 'subtype': 'init', 'model': 'claude-sonnet'},
    {'type': 'stream_event', 'event': {'type': 'content_block_delta', 'index': 0,
                                       'delta': {'type': 'thinking_delta', 'thinking': 'The center '}}},
    {'type': 'stream_event', 'event': {'type': 'content_block_delta', 'index': 0,
                                       'delta': {'type': 'thinking_delta', 'thinking': 'matters.'}}},
    {'type': 'assistant', 'message': {'model': 'claude-sonnet', 'content': [
        {'type': 'thinking', 'thinking': 'The center matters.', 'signature': 'x'},
        {'type': 'text', 'text': '{"move":"e2e4"}'}]}},
    {'type': 'result', 'subtype': 'success', 'is_error': False, 'result': '{"move":"e2e4"}',
     'total_cost_usd': 0.02, 'usage': {'input_tokens': 900, 'cache_read_input_tokens': 100, 'output_tokens': 40}},
]


class CliProviderTests(ArenaTestCase):
    def router(self, **paths):
        return llm_chess.CliRouter({'claude': paths.get('claude'), 'codex': paths.get('codex')})

    def call(self, router, model, effort='default', remaining=10, control=None):
        config = {'white': model, 'black': 'm/b', 'white_reasoning': effort, 'max_tokens': 100,
                  'prompt_style': 'rich', 'stream_reasoning': True}
        control = control or llm_chess.RequestControl()
        seen = []
        control.on_progress = lambda reasoning, content: seen.append(reasoning)
        return router(config, chess.Board(), [], '', remaining, control, {}), seen

    def test_cli_kind(self):
        self.assertEqual(llm_chess.cli_kind('claude-cli/sonnet'), 'claude')
        self.assertEqual(llm_chess.cli_kind('codex-cli/default'), 'codex')
        self.assertIsNone(llm_chess.cli_kind('anthropic/claude-sonnet-4.6'))

    def test_claude_cli_stream(self):
        os.environ['OPENROUTER_API_KEY'] = 'sk-or-secret'
        tool = fake_cli(self.tmp.name, 'claude', CLAUDE_STREAM)
        result, seen = self.call(self.router(claude=tool), 'claude-cli/sonnet', 'high')
        self.assertEqual((result['content'], result['reasoning']), ('{"move":"e2e4"}', 'The center matters.'))
        self.assertEqual(result['usage'], {'prompt_tokens': 1000, 'completion_tokens': 40})
        self.assertNotIn('cost', result['usage'])
        self.assertIn('The center matters.', seen)
        log = cli_log(self.tmp.name, 'claude')
        argv = log['argv']
        self.assertEqual(argv[argv.index('--model') + 1], 'sonnet')
        self.assertEqual(argv[argv.index('--effort') + 1], 'high')
        self.assertEqual(argv[argv.index('--tools') + 1], '')
        self.assertIn('-p', argv)
        self.assertIn('--no-session-persistence', argv)
        self.assertIn('Legal moves (UCI)', log['stdin'])
        self.assertNotEqual(os.path.realpath(log['cwd']), os.path.realpath(os.getcwd()))
        self.assertIsNone(log['key'], 'the OpenRouter key is not passed to CLIs')

    def test_claude_cli_default_model_and_no_effort(self):
        tool = fake_cli(self.tmp.name, 'claude', CLAUDE_STREAM)
        self.call(self.router(claude=tool), 'claude-cli/default')
        argv = cli_log(self.tmp.name, 'claude')['argv']
        self.assertNotIn('--model', argv)
        self.assertNotIn('--effort', argv)

    def test_claude_cli_error_result(self):
        tool = fake_cli(self.tmp.name, 'claude', [
            {'type': 'result', 'subtype': 'success', 'is_error': True, 'result': 'Invalid API key · Please run /login'}],
            exit_code=1)
        with self.assertRaisesRegex(llm_chess.ApiError, 'login') as caught:
            self.call(self.router(claude=tool), 'claude-cli/sonnet')
        self.assertFalse(caught.exception.retryable)

    def test_cli_crash_reports_exit_and_stderr(self):
        tool = fake_cli(self.tmp.name, 'claude', [], exit_code=3, stderr='boom: not logged in')
        with self.assertRaisesRegex(llm_chess.ApiError, 'exit code 3.*not logged in'):
            self.call(self.router(claude=tool), 'claude-cli/sonnet')

    def test_cli_cancel_kills_the_process(self):
        tool = fake_cli(self.tmp.name, 'claude', ['{"type":"system"}'] * 50, sleep=1)
        control = llm_chess.RequestControl()
        outcome = []
        thread = threading.Thread(target=lambda: outcome.append(self._catch(self.router(claude=tool), control)))
        thread.start()
        wait_for(lambda: os.path.exists(os.path.join(self.tmp.name, 'claude.log')))
        pid = cli_log(self.tmp.name, 'claude')['pid']
        control.cancel()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        wait_for(lambda: not self._alive(pid), 3, 'CLI process was not killed')

    def _catch(self, router, control):
        try:
            return self.call(router, 'claude-cli/sonnet', control=control)
        except (llm_chess.ApiError, llm_chess.Cancelled) as exc:
            return exc

    @staticmethod
    def _alive(pid):
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        try:  # a zombie still answers kill(0); check its state
            with open(f'/proc/{pid}/stat') as handle:
                return handle.read().split()[2] != 'Z'
        except OSError:
            return True

    def test_router_key_and_cli_rules(self):
        tool = fake_cli(self.tmp.name, 'claude', CLAUDE_STREAM)
        arena = self.make_arena(self.router(claude=tool))
        arena.start({'white': 'claude-cli/sonnet', 'black_player': 'human'})  # no OpenRouter key needed
        self.wait_human_turn(arena, 1)
        self.assertEqual(arena.moves[0]['reasoning'], 'The center matters.')
        arena.stop()
        arena.worker.join(2)
        with self.assertRaisesRegex(ValueError, 'Codex CLI'):
            arena.start({'white': 'codex-cli/default', 'black_player': 'human'})
        with self.assertRaisesRegex(ValueError, 'API key'):
            arena.start({'white': 'openai/gpt-x', 'black_player': 'human'})

    def test_codex_cli_json_events(self):
        tool = fake_cli(self.tmp.name, 'codex', [
            'Reading prompt from stdin...',
            {'type': 'thread.started', 'thread_id': 't-1'}, {'type': 'turn.started'},
            {'type': 'item.started', 'item': {'id': 'r1', 'type': 'reasoning', 'text': 'Weighing e4'}},
            {'type': 'item.completed', 'item': {'id': 'r1', 'type': 'reasoning', 'text': 'Weighing e4 against d4.'}},
            {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{"move":"d2d4"}'}},
            {'type': 'turn.completed', 'usage': {'input_tokens': 800, 'cached_input_tokens': 200,
                                                 'output_tokens': 30, 'reasoning_output_tokens': 20}}])
        result, seen = self.call(self.router(codex=tool), 'codex-cli/gpt-5-codex', 'high')
        self.assertEqual((result['content'], result['reasoning']), ('{"move":"d2d4"}', 'Weighing e4 against d4.'))
        self.assertEqual(result['usage'], {'prompt_tokens': 800, 'completion_tokens': 30,
                                           'completion_tokens_details': {'reasoning_tokens': 20}})
        self.assertIn('Weighing e4', seen)
        argv = cli_log(self.tmp.name, 'codex')['argv']
        self.assertEqual(argv[:1], ['exec'])
        self.assertEqual(argv[argv.index('-m') + 1], 'gpt-5-codex')
        self.assertIn('model_reasoning_effort="high"', argv)
        for flag in ('--json', '--ephemeral', '--skip-git-repo-check', '-'):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index('-s') + 1], 'read-only')
        self.assertIn('Do not run any commands', cli_log(self.tmp.name, 'codex')['stdin'])

    def test_codex_cli_failure_event(self):
        tool = fake_cli(self.tmp.name, 'codex', [
            {'type': 'turn.failed', 'error': {'message': "You've hit your usage limit."}}], exit_code=1)
        with self.assertRaisesRegex(llm_chess.ApiError, 'usage limit') as caught:
            self.call(self.router(codex=tool), 'codex-cli/default')
        self.assertFalse(caught.exception.retryable)
        self.assertNotIn('-m', cli_log(self.tmp.name, 'codex')['argv'])

    def test_cli_models_listed_in_catalog(self):
        router = self.router(claude='/bin/true')
        ids = [m['id'] for m in router.models()]
        self.assertIn('claude-cli/default', ids)
        self.assertIn('claude-cli/opus', ids)
        self.assertFalse(any(i.startswith('codex-cli/') for i in ids))
        self.assertTrue(all(m['subscription'] for m in router.models()))


def reviewed_record(evals, start_eval=None, sans=('e4', 'e5', 'Qh5', 'Nc6', 'Bc4', 'Nf6', 'Qxf7#'), start_fen=None):
    board = chess.Board(start_fen) if start_fen else chess.Board()
    moves = []
    for i, san in enumerate(sans):
        side = 'White' if board.turn else 'Black'
        move = board.parse_san(san)
        board.push(move)
        entry = {'ply': i + 1, 'side': side, 'player': 'llm', 'model': 'm/' + side.lower(), 'san': san,
                 'uci': move.uci(), 'seconds': 1.0, 'fen': board.fen()}
        if i < len(evals) and evals[i] is not None:
            entry['eval'] = {'cp': evals[i], 'mate': None}
        moves.append(entry)
    record = {'id': '20261129T100000Z-00abcd', 'config': {'start_fen': start_fen, 'white_player': 'llm',
                                                         'black_player': 'llm'}, 'moves': moves, 'attempts': []}
    if start_eval is not None:
        record['start_eval'] = {'cp': start_eval, 'mate': None}
    return record


class ReviewTests(ArenaTestCase):
    def test_classification_and_accuracy(self):
        record = reviewed_record([30, 400, -700, -700, -700, -700], start_eval=20)
        calls = []
        review = llm_chess.review_game(record, lambda fen: calls.append(fen))
        marks = [m['mark'] for m in review['moves']]
        self.assertEqual(marks[:3], ['', '?', '??'], 'equal, mistake (Black lets White win), blunder (White collapses)')
        self.assertEqual(marks[-1], '', 'the mating move is never a mistake')
        self.assertEqual(calls, [], 'stored evaluations and the finished position need no engine')
        self.assertTrue(review['complete'])
        white, black = review['sides']['White'], review['sides']['Black']
        self.assertEqual((white['blunders'], black['mistakes']), (1, 1))
        self.assertLess(white['accuracy'], 80)
        self.assertGreater(white['acpl'], 100)
        self.assertEqual(len(review['white_win']), 8)
        self.assertEqual(review['white_win'][-1], 100.0)

    def test_missing_evaluations_are_computed(self):
        record = reviewed_record([30, None, 25], sans=('e4', 'e5', 'Nf3'))
        asked = []

        def evaluate(fen):
            asked.append(fen)
            return {'cp': 15, 'mate': None, 'white_win': 51.4, 'label': '+0.1'}
        review = llm_chess.review_game(record, evaluate)
        self.assertEqual(len(asked), 2, 'start position and the move without a stored evaluation')
        self.assertTrue(review['complete'])
        partial = llm_chess.review_game(reviewed_record([30, None, 25], sans=('e4', 'e5', 'Nf3')), lambda fen: None)
        self.assertFalse(partial['complete'])
        self.assertIsNone(partial['moves'][0]['mark'])

    def test_review_endpoint_and_start_eval(self):
        service = llm_chess.EvalService(factory=lambda: FakeEngine())
        arena = Arena(self.tmp.name, ScriptedProvider([]), evaluator=service)
        self.addCleanup(self._shutdown, arena)
        arena.start(HOT_SEAT)
        wait_for(lambda: arena.record().get('start_eval') is not None, message='start position evaluation not stored')
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        wait_for(lambda: arena.moves[0].get('eval', {}).get('white_win') is not None)
        review = arena.review()
        self.assertTrue(review['complete'])
        self.assertEqual(review['moves'][0]['mark'], '')
        self.assertEqual(self.saved_record(arena)['start_eval']['cp'], 120)
        arena.stop()
        arena.worker.join(2)
        self.assertTrue(arena.review(arena.game_id)['complete'])
        bare = self.make_arena(ScriptedProvider([]))
        with self.assertRaisesRegex(ValueError, 'Stockfish'):
            bare.review(arena.game_id)


class FakeChatServer:
    """OpenAI-compatible stand-in (local model server): records requests, serves /models and one reply."""

    def __init__(self, test, reply=None, models=('llama3.2',), stream_chunks=None):
        self.requests, outer = [], self

        class Handler(llm_chess.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, body, kind='application/json'):
                data = body.encode()
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.respond(json.dumps({'object': 'list', 'data': [{'id': m, 'object': 'model'} for m in models]}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                outer.requests.append({'path': self.path, 'auth': self.headers.get('Authorization'), 'body': body})
                if body.get('stream') and stream_chunks:
                    self.respond(''.join(stream_chunks), 'text/event-stream')
                else:
                    self.respond(json.dumps({'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
                                             'usage': {'prompt_tokens': 50, 'completion_tokens': 9}}))

        self.server = llm_chess.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .05}, daemon=True).start()
        test.addCleanup(self.server.server_close)
        test.addCleanup(self.server.shutdown)
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1'


class StructuredAndLocalTests(ArenaTestCase):
    def structured_catalog(self):
        data = {'data': [dict(CATALOG['data'][0], supported_parameters=['max_tokens', 'structured_outputs']),
                         CATALOG['data'][1]]}
        catalog = llm_chess.ModelCatalog(fetch=lambda: data)
        catalog.get()
        return catalog

    def test_move_schema(self):
        board = chess.Board()
        schema = llm_chess.move_schema(board, {})
        self.assertEqual(schema['properties']['move']['enum'], sorted(m.uci() for m in board.legal_moves))
        self.assertEqual((schema['required'], schema['additionalProperties']), (['move'], False))
        both = llm_chess.move_schema(board, {'opponent_human': True, 'draw_offered': True})
        self.assertEqual(both['required'], ['move', 'offer_draw', 'draw'])
        self.assertEqual(both['properties']['draw']['enum'], ['accept', 'decline'])
        promo = llm_chess.move_schema(chess.Board('8/4P3/8/8/8/k7/8/K7 w - - 0 1'), {})
        self.assertIn('e7e8q', promo['properties']['move']['enum'])

    def test_structured_payload_only_for_supporting_models(self):
        server = FakeOpenRouter(self, chunks=[json.dumps({'choices': [{'message': {
            'content': '{"move":"e2e4","offer_draw":false}'}}]})])
        arena = self.make_arena(llm_chess.openrouter)
        arena.catalog = self.structured_catalog()
        arena.start({'white': 'openai/gpt-x', 'black_player': 'human', 'constrain_moves': True})
        self.wait_human_turn(arena, 1)
        self.assertTrue(arena.config['white_structured'])
        body = server.requests[0]
        schema = body['response_format']['json_schema']
        self.assertEqual((body['response_format']['type'], schema['strict']), ('json_schema', True))
        self.assertEqual(len(schema['schema']['properties']['move']['enum']), 20)
        self.assertIn('offer_draw', schema['schema']['properties'])
        self.assertEqual(body['provider'], {'require_parameters': True})
        arena.stop()
        arena.worker.join(2)
        server.requests.clear()
        arena.start({'white': 'meta/llama:free', 'black_player': 'human', 'constrain_moves': True})
        self.wait_human_turn(arena, 1)
        self.assertFalse(arena.config['white_structured'])
        self.assertNotIn('response_format', server.requests[0])
        arena.stop()
        arena.worker.join(2)
        with self.assertRaisesRegex(ValueError, 'constrain_moves'):
            arena.start(dict(HOT_SEAT, constrain_moves='yes'))

    def test_legal_only_games_have_their_own_leaderboard_key(self):
        record = {'id': '20261129T100000Z-0000aa', 'config': {'white': 'a/x', 'black': 'b/y', 'white_structured': True},
                  'moves': [], 'attempts': []}
        sides = llm_chess.summarize(record)['sides']
        self.assertEqual((sides['White']['key'], sides['Black']['key']), ('a/x · legal-only', 'b/y'))

    def test_local_model_routing_and_think_tags(self):
        local = FakeChatServer(self, reply='<think>Center control matters.</think>{"move":"d2d4"}')
        router = llm_chess.CliRouter({}, local_url=local.url)
        arena = self.make_arena(router)
        arena.start({'white': 'local/llama3.2', 'black_player': 'human', 'white_reasoning': 'low'})  # no key needed
        self.wait_human_turn(arena, 1)
        request = local.requests[0]
        self.assertEqual((request['path'], request['auth'], request['body']['model']), ('/v1/chat/completions', None, 'llama3.2'))
        self.assertEqual(request['body']['reasoning_effort'], 'low')
        self.assertEqual(arena.moves[0]['san'], 'd4')
        self.assertEqual(arena.moves[0]['reasoning'], 'Center control matters.')
        self.assertIn('local/llama3.2', [m['id'] for m in router.models()])

    def test_local_stream_think_tags_live(self):
        chunks = sse({'choices': [{'delta': {'content': '<think>Weighing '}}]},
                     {'choices': [{'delta': {'content': 'e4.</think>{"move":"e2e4"}'}, 'finish_reason': 'stop'}]}, '[DONE]')
        local = FakeChatServer(self, stream_chunks=chunks)
        control, seen = llm_chess.RequestControl(), []
        control.on_progress = lambda reasoning, content: seen.append(reasoning)
        router = llm_chess.CliRouter({}, local_url=local.url)
        result = router({'white': 'local/qwen', 'black': 'x', 'max_tokens': 50, 'stream_reasoning': True},
                        chess.Board(), [], '', 5, control, {})
        self.assertEqual((result['content'], result['reasoning']), ('{"move":"e2e4"}', 'Weighing e4.'))
        self.assertIn('Weighing', seen)

    def test_local_models_listed_right_after_boot(self):
        # Regression: a 0.0 'never fetched' stamp looked fresh while time.monotonic() < 60 (fresh CI runners).
        local = FakeChatServer(self, reply='{"move":"e2e4"}')
        router = llm_chess.CliRouter({}, local_url=local.url)
        with unittest.mock.patch.object(llm_chess.time, 'monotonic', return_value=5.0):
            self.assertEqual([m['id'] for m in router.models()], ['local/llama3.2'])

    def test_local_server_down(self):
        router = llm_chess.CliRouter({}, local_url='http://127.0.0.1:9/v1')
        self.assertEqual(router.models(), [])
        with self.assertRaisesRegex(llm_chess.ApiError, 'Local model server') as caught:
            router({'white': 'local/x', 'black': 'y', 'max_tokens': 50}, chess.Board(), [], '', 2,
                   llm_chess.RequestControl(), {})
        self.assertTrue(caught.exception.retryable)


CLOCK = {'time_control': 'clock', 'clock_seconds': 60, 'clock_increment': 2}


class ClockTests(ArenaTestCase):
    def test_clock_counts_down_and_adds_increment(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HOT_SEAT, **CLOCK))
        self.wait_human_turn(arena, 0)
        self.assertEqual(arena.snapshot()['clocks'], {'White': 60, 'Black': 60})
        time.sleep(.3)
        arena.human_move('e4')
        white = arena.snapshot()['clocks']['White']
        self.assertTrue(61 < white < 61.9, white)
        self.wait_human_turn(arena, 1)
        wait_for(lambda: (arena.snapshot()['remaining'] or 0) > 59, message='Black clock not armed')
        self.assertIn('[TimeControl "60+2"]', self.saved_pgn(arena))
        self.assertNotIn('HumanTimeControl', self.saved_pgn(arena))

    def test_human_runs_out_of_game_time(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HUMAN_WHITE, time_control='clock', clock_seconds=1, clock_increment=0))
        self.wait_finished(arena, timeout=4)
        self.assertEqual((arena.result, arena.reason, arena.end_kind), ('0-1', 'White lost on time', 'time'))
        self.assertEqual(arena.clocks['White'], 0)

    def test_llm_deadline_is_its_clock(self):
        arena = self.make_arena(ScriptedProvider(['e2e4'], delay=3))
        started = time.monotonic()
        arena.start({'white': 'test/w', 'black_player': 'human', 'turn_seconds': 120,
                     'time_control': 'clock', 'clock_seconds': 1})
        self.wait_finished(arena, timeout=4)
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(arena.reason, 'White lost on time')

    def test_resume_restores_clocks(self):
        arena = self.make_arena(ScriptedProvider([]))
        arena.start(dict(HOT_SEAT, **CLOCK))
        self.wait_human_turn(arena, 0)
        arena.human_move('e4')
        arena.stop()
        arena.worker.join(2)
        saved = self.saved_record(arena)['clocks']
        restarted = self.make_arena(ScriptedProvider([]))
        restarted.resume(arena.game_id)
        self.assertEqual(restarted.snapshot()['clocks'], saved)

    def test_clock_settings_validated(self):
        arena = self.make_arena(ScriptedProvider([]))
        for values, pattern in [(dict(HOT_SEAT, time_control='blitz'), 'time control'),
                                (dict(HOT_SEAT, time_control='clock', clock_seconds=0), 'clock_seconds'),
                                (dict(HOT_SEAT, time_control='clock', clock_increment=61), 'clock_increment')]:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    arena.start(values)
        arena.start(HOT_SEAT)
        self.assertIsNone(arena.snapshot()['clocks'], 'per-move mode has no game clocks')


class LeaderboardFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.library = llm_chess.GameLibrary(self.tmp.name)

    def game(self, stamp, white, black, result, **config):
        path = write_record(self.tmp.name, stamp, white, black, result)
        with open(path, encoding='utf-8') as handle:
            record = json.load(handle)
        record['config'].update(config)
        if config.pop('reviewed', False):
            record.update(reviewed_record([30, 400, -700, -700, -700, -700], start_eval=20))
            record['id'] = stamp
            record['config'].update({'white': white, 'black': black, 'white_player': 'llm', 'black_player': 'llm'})
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(record, handle)

    def test_filters_and_options(self):
        self.game('20261101T100000Z-000001', 'a/x', 'b/y', '1-0', prompt_style='rich')
        self.game('20261102T100000Z-000002', 'claude-cli/sonnet', 'a/x', '0-1', prompt_style='classic', event='Cup · Final · Game 1')
        self.game('20261103T100000Z-000003', 'local/llama3.2', 'b/y', '1/2-1/2', prompt_style='rich')
        summaries = self.library.summaries()
        self.assertEqual(summaries[0]['sides']['White']['backend'], 'local')
        rich = {p['key'] for p in llm_chess.leaderboard(summaries, style='rich')}
        self.assertEqual(rich, {'a/x', 'b/y', 'local/llama3.2'})
        cli = {p['key'] for p in llm_chess.leaderboard(summaries, backend='claude-cli')}
        self.assertEqual(cli, {'claude-cli/sonnet', 'a/x'})
        cup = {p['key'] for p in llm_chess.leaderboard(summaries, event='Cup')}
        self.assertEqual(cup, {'claude-cli/sonnet', 'a/x'})
        options = llm_chess.leaderboard_options(summaries)
        self.assertEqual(options, {'styles': ['classic', 'rich'], 'backends': ['claude-cli', 'local', 'openrouter'],
                                   'events': ['Cup']})

    def test_accuracy_columns(self):
        self.game('20261101T100000Z-000001', 'm/white', 'm/black', '1-0', reviewed=True)
        board = {p['key']: p for p in llm_chess.leaderboard(self.library.summaries())}
        self.assertLess(board['m/white']['accuracy'], 80)
        self.assertEqual(board['m/white']['blunders_per_game'], 1.0)
        self.assertEqual(board['m/black']['blunders_per_game'], 0.0)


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

    def test_http_takeback_and_draw_endpoints(self):
        self.call('POST', '/api/start', HOT_SEAT)
        wait_for(lambda: self.arena.snapshot()['human_to_move'])
        self.assertEqual(self.call('POST', '/api/move', {'move': 'e4', 'offer_draw': True})[0], 200)
        state = json.loads(self.call('GET', '/api/state')[1])
        self.assertEqual((state['draw_offer'], state['can_answer_draw']), ('White', True))
        self.assertEqual(self.call('POST', '/api/takeback', {})[0], 200)
        state = json.loads(self.call('GET', '/api/state')[1])
        self.assertEqual((state['moves'], state['draw_offer']), ([], None))
        status, data = self.call('POST', '/api/draw', {'action': 'accept'})
        self.assertEqual(status, 400)
        self.assertIn('no draw offer', json.loads(data)['error'])
        self.call('POST', '/api/move', {'move': 'd4', 'offer_draw': True})
        wait_for(lambda: self.arena.snapshot()['can_answer_draw'])
        self.assertEqual(self.call('POST', '/api/draw', {'action': 'accept'})[0], 200)
        state = json.loads(self.call('GET', '/api/state')[1])
        self.assertEqual(state['result'], '1/2-1/2')

    def test_http_models_and_unknown_model(self):
        self.arena.catalog = llm_chess.ModelCatalog(fetch=lambda: CATALOG)
        status, data = self.call('GET', '/api/models')
        self.assertEqual(status, 200)
        payload = json.loads(data)
        self.assertIsNone(payload['error'])
        self.assertEqual(len(payload['models']), 2)
        status, data = self.call('POST', '/api/start', {'white': 'openai/gpt-y', 'black': 'openai/gpt-x'})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(data)['code'], 'unknown_model')

    def test_http_library_endpoints(self):
        self.call('POST', '/api/start', HOT_SEAT)
        wait_for(lambda: self.arena.snapshot()['human_to_move'])
        self.call('POST', '/api/move', {'move': 'e4'})
        self.call('POST', '/api/resign', {})
        game_id = self.arena.game_id
        games = json.loads(self.call('GET', '/api/games')[1])['games']
        self.assertEqual([g['id'] for g in games], [game_id])
        status, data = self.call('GET', '/api/games/' + game_id)
        self.assertEqual((status, json.loads(data)['moves'][0]['san']), (200, 'e4'))
        self.assertEqual(self.call('GET', '/api/games/..%2Fsecret')[0], 400)
        self.assertEqual(self.call('GET', '/api/games/20260101T000000Z-abcdef')[0], 404)
        status, data = self.call('GET', '/api/board?fen=' + chess.STARTING_FEN.replace(' ', '%20')
                                 + '&last=e2e4&orientation=black')
        self.assertEqual(status, 200)
        self.assertIn('<svg', json.loads(data)['svg'])
        self.assertEqual(self.call('GET', '/api/board?fen=garbage')[0], 400)
        self.assertEqual(self.call('GET', '/api/board?fen=' + chess.STARTING_FEN.replace(' ', '%20') + '&last=zz')[0], 400)
        self.assertEqual(json.loads(self.call('GET', '/api/leaderboard')[1])['players'], [])
        status, data = self.call('POST', '/api/resume', {'id': game_id})
        self.assertEqual(status, 400)
        self.assertIn('Only stopped or interrupted', json.loads(data)['error'])

    def test_http_reasoning_and_eval_endpoints(self):
        self.arena.provider = ScriptedProvider([{'move': 'e7e5', '__reasoning': 'Mirror.'}])
        self.call('POST', '/api/start', HUMAN_WHITE)
        wait_for(lambda: self.arena.snapshot()['human_to_move'])
        self.call('POST', '/api/move', {'move': 'e4'})
        wait_for(lambda: len(self.arena.moves) == 2)
        status, data = self.call('GET', '/api/reasoning?ply=2')
        self.assertEqual((status, json.loads(data)['reasoning']), (200, 'Mirror.'))
        self.assertEqual(json.loads(self.call('GET', '/api/reasoning?ply=1')[1])['reasoning'], '')
        self.assertEqual(self.call('GET', '/api/reasoning?ply=9')[0], 400)
        fen = chess.STARTING_FEN.replace(' ', '%20')
        payload = json.loads(self.call('GET', '/api/eval?fen=' + fen)[1])
        self.assertEqual((payload['eval'], payload['engine']['available']), (None, False))
        self.arena.evaluator = llm_chess.EvalService(factory=lambda: FakeEngine())
        payload = json.loads(self.call('GET', '/api/eval?fen=' + fen)[1])
        self.assertEqual(payload['eval']['label'], '+1.2')
        self.assertEqual(self.call('GET', '/api/eval?fen=nonsense')[0], 400)

    def test_http_tournament_endpoints(self):
        self.arena.provider = BracketProvider()
        self.assertIsNone(json.loads(self.call('GET', '/api/tournament')[1])['tournament'])
        status, data = self.call('POST', '/api/tournament/start', {'participants': entrants('a/x'), 'max_moves': 30})
        self.assertEqual(status, 400)
        status, _ = self.call('POST', '/api/tournament/start',
                              {'participants': entrants('win/a', 'lose/b'), 'max_moves': 30})
        self.assertEqual(status, 200)
        wait_for(lambda: json.loads(self.call('GET', '/api/tournament')[1])['tournament']['status'] == 'finished', 20)
        state = json.loads(self.call('GET', '/api/state')[1])
        self.assertEqual(state['tournament']['champion'], 'win/a')
        self.assertEqual(self.call('POST', '/api/tournament/continue', {})[0], 400)

    def test_http_models_demo(self):
        self.arena.demo = True
        payload = json.loads(self.call('GET', '/api/models')[1])
        self.assertEqual([m['id'] for m in payload['models']], ['demo/random-legal'])


class PageTests(unittest.TestCase):
    """Static checks on the embedded page: the script and the markup must agree."""

    def setUp(self):
        self.markup, _, self.script = llm_chess.HTML.rpartition('<script>')

    def test_script_ids_exist_exactly_once(self):
        ids = re.findall(r'\bid="([^"]+)"', self.markup)
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        self.assertEqual(duplicates, [], 'duplicate element IDs')
        used = set(re.findall(r"\$\('([A-Za-z0-9_]+)'\)", self.script))
        # IDs the script builds from a side, a card position or an export format.
        for side in ('white', 'black'):
            used |= {side, side + 'Hint', side + 'ModelRow', side + 'ReasoningRow', side + 'HumanNote', side + '_reasoning'}
        used |= {'topCard', 'bottomCard', 'pgn', 'json'}
        self.assertEqual(sorted(used - set(ids)), [], 'IDs used by the script but missing from the page')

    def test_icons_used_are_defined(self):
        defined = set(re.findall(r'<symbol id="(i-[a-z0-9-]+)"', self.markup))
        used = set(re.findall(r"#(i-[a-z0-9-]+)", llm_chess.HTML))
        self.assertTrue(defined)
        self.assertEqual(sorted(used - defined), [])

    def test_theme_choice_overrides_system_theme(self):
        self.assertIn('id="themeBtn"', self.markup)
        self.assertIn(':root[data-theme="light"]', self.markup)
        self.assertIn(':root:not([data-theme="dark"])', self.markup)
        self.assertIn("const token='__TOKEN__'", self.script)

    def test_board_is_drawn_without_margin(self):
        # Coordinates are drawn inside the edge squares by the page, so the board uses its full size.
        svg = llm_chess.render_board(chess.Board(), None, 'black')
        self.assertIn('viewBox="0 0 360 360"', svg)
        self.assertEqual(len(re.findall(r'<rect[^>]*class="square [^"]*"', svg)), 64)


if __name__ == '__main__':
    unittest.main()
