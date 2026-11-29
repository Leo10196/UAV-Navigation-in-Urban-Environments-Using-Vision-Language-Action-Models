"""Torch-free parts of LoRA training: how often each row is seen, and the offline evaluation summary.

scripts/scenario_train.py owns the model; everything here is plain data so it can be
tested without loading the 7B weights.
"""
from collections import Counter


STOP = 0
TURNS = (2, 3)
BASE_REVISION = '21dcce235f1f2d40fc23c76998051abc5434cc99'


def transition(row):
    """What a decision asks of a model that is told the action in flight, or None if it is not told.

    Rows flown under action_start_v1 carry 'in_flight_action_id' (None at rest).
    """
    if 'in_flight_action_id' not in row:
        return None
    flying, label = row['in_flight_action_id'], row['action_id']
    if label == STOP:
        return 'stop'
    if flying is None:
        return 'from_rest'
    if label == flying:
        return 'continue'
    if flying in TURNS:
        return 'turn_reversal' if label in TURNS else 'turn_to_forward'
    return 'forward_to_turn' if label in TURNS else 'forward_length'


# Ending a run of turns on the right heading and choosing a shorter forward step depend on
# a few degrees or decimetres in the image. After two epochs without these repeats the
# first adapter still gave 60 % and 36 % of such training rows less than even odds, against
# 4-6 % for the other moving decisions, and its failed flights began at exactly these rows.
TRANSITION_REPEAT = {'turn_to_forward': 3, 'forward_length': 2}


def sample_repeats(rows, *, stop_repeat=4, rare_share=.05, rare_repeat=2, transition_repeat=TRANSITION_REPEAT):
    """Integer repeats per training row: STOP, rare actions and fine decisions are seen more often.

    A false STOP ends a flight while a missed STOP costs one more step, so STOP
    is boosted but classes are not fully balanced.
    """
    counts = Counter(row['action_id'] for row in rows)
    def repeat(row):
        if row['action_id'] == STOP:
            return stop_repeat
        rare = rare_repeat if counts[row['action_id']] < rare_share * len(rows) else 1
        return max(rare, transition_repeat.get(transition(row), 1))
    return [repeat(row) for row in rows]


def epoch_order(repeats, rng):
    """Row indices for one epoch, each repeated as configured, in shuffled order."""
    order = [index for index, count in enumerate(repeats) for _ in range(count)]
    rng.shuffle(order)
    return order


def summarize(results):
    """Offline metrics from [{'action_id': label, 'predicted': id, 'fallback': bool}, ...].

    Results that also carry 'in_flight_action_id' and 'own_task' are counted per kind of
    decision as well: overall accuracy hides the few kinds a flight depends on.
    """
    by_action = {}
    for action in sorted({r['action_id'] for r in results}):
        rows = [r for r in results if r['action_id'] == action]
        by_action[str(action)] = {'rows': len(rows),
                                  'recall': sum(r['predicted'] == action for r in rows) / len(rows)}
    moving = [r for r in results if r['action_id'] != STOP]
    report = {
        'rows': len(results),
        'accuracy': sum(r['predicted'] == r['action_id'] for r in results) / max(1, len(results)),
        'recall': by_action,
        'min_recall': min((v['recall'] for v in by_action.values()), default=0.),
        'false_stop_rate': sum(r['predicted'] == STOP for r in moving) / max(1, len(moving)),
        'fallback_stops': sum(r['fallback'] for r in results),
    }
    kinds = {}
    for result in results:
        kind = transition(result)
        if kind is not None:
            cell = kinds.setdefault(f"{kind}/{'own' if result['own_task'] else 'relabelled'}",
                                    {'rows': 0, 'correct': 0})
            cell['rows'] += 1
            cell['correct'] += result['predicted'] == result['action_id']
    if kinds:
        report['transitions'] = dict(sorted(kinds.items()))
    return report
