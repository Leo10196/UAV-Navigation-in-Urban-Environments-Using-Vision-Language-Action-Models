"""Torch-free training helpers: how often each row is seen, and the evaluation summary."""
import random
import unittest

from uav_nav.training import STOP, epoch_order, sample_repeats, summarize, transition


def rows(counts):
    return [{'action_id': action} for action, count in counts.items() for _ in range(count)]


class Sampling(unittest.TestCase):
    def test_stop_is_boosted_rare_actions_doubled_common_actions_kept(self):
        train = rows({STOP: 10, 9: 500, 2: 300, 3: 170, 1: 20})
        by_action = dict(zip((r['action_id'] for r in train), sample_repeats(train)))
        self.assertEqual(by_action, {STOP: 4, 9: 1, 2: 1, 3: 1, 1: 2})

    def test_a_decision_is_named_by_what_it_asks_after_the_action_in_flight(self):
        def kind(flying, label):
            return transition({'in_flight_action_id': flying, 'action_id': label})
        self.assertEqual([kind(2, 2), kind(9, 9)], ['continue', 'continue'])
        self.assertEqual([kind(2, 9), kind(3, 1)], ['turn_to_forward', 'turn_to_forward'])
        self.assertEqual([kind(2, 3), kind(9, 3), kind(9, 8)], ['turn_reversal', 'forward_to_turn', 'forward_length'])
        self.assertEqual([kind(None, 9), kind(9, STOP)], ['from_rest', 'stop'])
        self.assertIsNone(transition({'action_id': 9}))   # A model that is not told the action in flight.

    def test_ending_a_run_of_turns_and_a_shorter_forward_are_repeated(self):
        train = ([{'action_id': 9, 'in_flight_action_id': 9}] * 500 + [{'action_id': 2, 'in_flight_action_id': 2}] * 300
                 + [{'action_id': 9, 'in_flight_action_id': 2}, {'action_id': 8, 'in_flight_action_id': 9},
                    {'action_id': 8, 'in_flight_action_id': 3}, {'action_id': 2, 'in_flight_action_id': 9},
                    {'action_id': STOP, 'in_flight_action_id': 9}])
        self.assertEqual(sample_repeats(train)[-5:], [3, 2, 3, 1, 4])
        self.assertEqual(set(sample_repeats(train)[:800]), {1})

    def test_a_training_may_also_repeat_forward_to_turn_rows_without_changing_the_default(self):
        from uav_nav.training import TRANSITION_REPEAT
        train = ([{'action_id': 9, 'in_flight_action_id': 9}] * 500 + [{'action_id': 2, 'in_flight_action_id': 2}] * 300
                 + [{'action_id': 2, 'in_flight_action_id': 9}, {'action_id': 9, 'in_flight_action_id': 2},
                    {'action_id': STOP, 'in_flight_action_id': 9}])
        self.assertEqual(sample_repeats(train, transition_repeat=TRANSITION_REPEAT), sample_repeats(train))
        turns = sample_repeats(train, transition_repeat={**TRANSITION_REPEAT, 'forward_to_turn': 3})
        self.assertEqual(turns[-3:], [3, 3, 4])
        self.assertEqual(set(turns[:800]), {1})

    def test_an_epoch_visits_every_row_its_repeat_count_and_is_seeded(self):
        repeats = [1, 4, 2]
        order = epoch_order(repeats, random.Random(3))
        self.assertEqual(sorted(order), [0, 1, 1, 1, 1, 2, 2])
        self.assertEqual(order, epoch_order(repeats, random.Random(3)))


class Metadata(unittest.TestCase):
    def test_metrics(self):
        report = summarize([
            {'action_id': STOP, 'predicted': STOP, 'fallback': False},
            {'action_id': 9, 'predicted': STOP, 'fallback': True},
            {'action_id': 9, 'predicted': 9, 'fallback': False},
            {'action_id': 2, 'predicted': 2, 'fallback': False}])
        self.assertEqual(report['accuracy'], .75)
        self.assertEqual(report['recall']['9']['recall'], .5)
        self.assertEqual(report['min_recall'], .5)
        self.assertAlmostEqual(report['false_stop_rate'], 1 / 3)
        self.assertEqual(report['fallback_stops'], 1)
        self.assertNotIn('transitions', report)

    def test_results_that_name_the_action_in_flight_are_counted_per_kind_of_decision(self):
        def result(flying, label, predicted, own=True):
            return {'action_id': label, 'predicted': predicted, 'fallback': False,
                    'in_flight_action_id': flying, 'own_task': own}
        report = summarize([result(2, 9, 3), result(2, 9, 9), result(2, 3, 3, own=False), result(None, 9, 9)])
        self.assertEqual(report['transitions'], {
            'from_rest/own': {'rows': 1, 'correct': 1}, 'turn_reversal/relabelled': {'rows': 1, 'correct': 1},
            'turn_to_forward/own': {'rows': 2, 'correct': 1}})


if __name__ == '__main__':
    unittest.main()
