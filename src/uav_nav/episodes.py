"""Official-style short episodes on Town10HD, from a table of landmarks and the legs between them.

An episode flies one leg, or two joined legs, from a start on its first leg and ends near the last
leg's landmark, like the OpenFly test episodes (a dozen actions, one turn at most). Each becomes an
ordinary scenario folder (task.json + teacher.json) under the official episode protocol. Starts lie
every 5 m along the first leg: those a multiple of 10 m before its end are training starts, the
others test starts, so no test episode starts where a training one does.

Headings are CARLA yaw: atan2(dy, dx) in degrees, growing clockwise seen from above, so a positive
change is a right turn.
"""
import hashlib
import json
import math
from pathlib import Path
import random

SCHEMA = 'landmark_legs_v1'
PROTOCOL = 'official_episode_v1'
GO = ('Fly straight', 'Move forward', 'Proceed')
HEIGHTS = (45., 48., 52.)
CLEARANCE_M, ROOF_MARGIN_M, SAMPLE_M = 5., 8., 3.
MIN_LENGTH_M, MAX_LENGTH_M, MIN_STRAIGHT_M = 30., 170., 30.
FIRST_START_M = {1: 30, 2: 20}
MAX_TURN_DEG = 135.
SAME_START_M, SAME_HEADING_DEG = 3., 45.
BUDGET = {'max_actions': 100, 'max_decisions': 101, 'max_commanded_distance_m': 900.0, 'navigation_timeout_s': 1800.0}
JITTER = {'along_m': 2.0, 'across_m': 1.5, 'yaw_deg': 15.0}
# What scripts/survey.py column checks round a start: where the jittered take-off can be, and a metre more
# (the set-up climb is vertical, at most 0.25 m of drift).
TAKEOFF = {'half_along': JITTER['along_m']+1., 'half_across': JITTER['across_m']+1., 'ceiling': 60.}
TEACHER = {'schema': 'waypoint_route_teacher_v1', 'reach_radius_m': 10, 'stop_radius_m': 12, 'corridor_m': 25,
           'roof_clearance_m': 5, 'roof_margin_m': 8, 'roofs': 'configs/maps/Town10HD/roofs.json',
           'scope': 'Collection and labelling only. Never model input, never an online trigger in a model flight.'}


def wrap(degrees):
    return (degrees+180.) % 360.-180.


def bearing(a, b):
    return math.degrees(math.atan2(b[1]-a[1], b[0]-a[0]))


def load_legs(path):
    """The table, each leg given its end points, length and whether it may end an episode."""
    content = json.loads(Path(path).read_text())
    if content.get('schema') != SCHEMA:
        raise ValueError(f'{path} is not a {SCHEMA} table')
    anchors, legs = content['anchors'], {}
    for leg in content['legs']:
        if leg['id'] in legs:
            raise ValueError(f'Leg {leg["id"]} appears twice')
        if leg['from'] not in anchors or leg['to'] not in anchors:
            raise ValueError(f'Leg {leg["id"]} joins an anchor the table does not name')
        a, b = anchors[leg['from']]['xy'], anchors[leg['to']]['xy']
        legs[leg['id']] = {**leg, 'from_xy': list(a), 'to_xy': list(b), 'length_m': math.dist(a, b),
                           'bearing_deg': bearing(a, b), 'ends': leg.get('ends', True)}
    return {**content, 'legs': legs}


def turn_words(bearing_before_deg, bearing_after_deg):
    change = wrap(bearing_after_deg-bearing_before_deg)
    if abs(change) <= 15.:
        return None
    side = 'right' if change > 0 else 'left'
    return f'slightly turn {side}' if abs(change) <= 50. else f'turn {side}'


def instruction(legs, variant):
    first = f'{GO[variant]} {legs[0]["phrase"]}'
    if len(legs) == 1:
        return first + '.'
    turn = turn_words(legs[0]['bearing_deg'], legs[1]['bearing_deg'])
    then = 'continue straight' if turn is None else f'{turn} and go straight'
    return f'{first}, then {then} {legs[1]["phrase"]}.'


def clear_height(points, roofs, ground_z_m=0.):
    """The lowest of HEIGHTS at which every point of the polyline, every 3 m, clears the roofs within 8 m by 5 m."""
    samples = []
    for a, b in zip(points, points[1:]):
        n = max(1, math.ceil(math.dist(a, b)/SAMPLE_M))
        samples += [(a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n) for k in range(n+1)]
    top = max(roofs.max_within(x, y, ROOF_MARGIN_M) for x, y in samples)
    return next((h for h in HEIGHTS if top <= ground_z_m+h-CLEARANCE_M), None)


def new_legs(legs, roofs):
    """The reverses of the table's legs, where the reversed leg ends at a landmark and clears the roofs at one
    of HEIGHTS; ids x01, x02, ... in table order. Each still needs a look from the air before use."""
    anchors, have, found = legs['anchors'], {(leg['from'], leg['to']) for leg in legs['legs'].values()}, []
    for leg in legs['legs'].values():
        place = anchors[leg['from']]
        if place.get('phrase') and (leg['to'], leg['from']) not in have \
                and clear_height([leg['to_xy'], leg['from_xy']], roofs) is not None:
            found.append({'from': leg['to'], 'to': leg['from'], 'phrase': 'to '+place['phrase'], 'source': 'exp04 candidate'})
    return [{'id': f'x{k:02d}', **leg} for k, leg in enumerate(found, 1)]


def start_ok(column):
    """A take-off rectangle (scripts/survey.py column) at least TAKEOFF in size, on open ground: nothing over 1 m
    above the ground at its centre, no hole over 0.5 m, the ground within 3 m of the street level the heights
    assume."""
    ground = column['ground_z_m']
    return (column['half_along'] >= TAKEOFF['half_along'] and column['half_across'] >= TAKEOFF['half_across']
            and ground is not None and column['max_z_m']-ground <= 1. and ground-column['min_z_m'] <= .5
            and abs(ground) <= 3.)


def novel_pairs(candidates, every=4):
    """Pairs of legs kept for the test only: of the pairs in id order, the first of every four whose legs a
    training-grid episode of another pair or of one leg also flies."""
    pairs = sorted({tuple(c['legs']) for c in candidates if len(c['legs']) == 2})
    chosen = []
    for k in range(0, len(pairs), every):
        for pair in pairs[k:k+every]:
            others = {leg for c in candidates if c['grid'] == 'train' and tuple(c['legs']) not in (pair, *chosen)
                      for leg in c['legs']}
            if set(pair) <= others:
                chosen.append(pair)
                break
    return ['+'.join(pair) for pair in chosen]

def _variant(episode_id):
    return hashlib.sha256(episode_id.encode()).digest()[0] % len(GO)


def _episode(legs, d, roofs):
    first = legs[0]
    a, b = first['from_xy'], first['to_xy']
    start = [round(b[0]-(b[0]-a[0])*d/first['length_m'], 2), round(b[1]-(b[1]-a[1])*d/first['length_m'], 2)]
    points = [start, *(leg['to_xy'] for leg in legs)]
    length = d+sum(leg['length_m'] for leg in legs[1:])
    if not MIN_LENGTH_M <= length <= MAX_LENGTH_M or math.dist(start, points[-1]) < MIN_STRAIGHT_M:
        return None
    height = clear_height(points, roofs)
    if height is None:
        return None
    episode_id = ''.join(leg['id'] for leg in legs)+f'-{d:03d}'
    turn = None if len(legs) == 1 else turn_words(legs[0]['bearing_deg'], legs[1]['bearing_deg'])
    kind = 'none' if turn is None else 'slight' if turn.startswith('slightly') else 'corner'
    return {'id': episode_id, 'legs': [leg['id'] for leg in legs], 'grid': 'train' if d % 10 == 0 else 'test',
            'start_xy': start, 'yaw_deg': round(first['bearing_deg'], 3), 'height_m': height, 'points': points,
            'length_m': round(length, 3), 'groups': {'legs': str(len(legs)), 'turn': kind},
            'instruction': instruction(legs, _variant(episode_id))}


def candidates(legs, roofs):
    """Every one-leg and joined two-leg episode the table allows, in id order."""
    table, sequences = legs['legs'], []
    for leg in table.values():
        if leg['ends']:
            sequences.append([leg])
        for after in table.values():
            if (after['from'] == leg['to'] and after['to'] != leg['from'] and after['ends']
                    and abs(wrap(after['bearing_deg']-leg['bearing_deg'])) <= MAX_TURN_DEG):
                sequences.append([leg, after])
    found = []
    for sequence in sequences:
        for d in range(FIRST_START_M[len(sequence)], int(sequence[0]['length_m'])+1, 5):
            episode = _episode(sequence, d, roofs)
            if episode:
                found.append(episode)
    return sorted(found, key=lambda e: e['id'])


def _same_start(a, b):
    return (math.dist(a['start_xy'], b['start_xy']) <= SAME_START_M
            and abs(wrap(a['yaw_deg']-b['yaw_deg'])) <= SAME_HEADING_DEG)


def assign(candidates, *, novel_pairs, test=100, one_leg=40, validation=12, train=150, seed=4):
    """Split the candidates. Training episodes (train + validation of them, held out) are drawn from the
    training grid, leg sequence by leg sequence in turn, leaving out novel pairs; test episodes come from the
    test grid, all novel ones and a draw of the rest, never starting where a training episode does.
    Returns only the chosen episodes."""
    novel = {tuple(pair.split('+')) for pair in novel_pairs}
    rng = random.Random(seed)
    pool = sorted(candidates, key=lambda e: e['id'])
    is_novel = lambda e: tuple(e['legs']) in novel
    by_sequence = {}
    for e in pool:
        if e['grid'] == 'train' and not is_novel(e):
            by_sequence.setdefault(tuple(e['legs']), []).append(e)
    for group in by_sequence.values():
        rng.shuffle(group)
    turns = [e for k in range(max(map(len, by_sequence.values()), default=0))
             for _, group in sorted(by_sequence.items()) if k < len(group) for e in [group[k]]]
    trained = turns[:train+validation]
    open_tests = [e for e in pool if e['grid'] == 'test' and not any(_same_start(e, t) for t in trained)]
    chosen_novel = [e for e in open_tests if is_novel(e)]
    singles = [e for e in open_tests if e['groups']['legs'] == '1']
    pairs = [e for e in open_tests if e['groups']['legs'] == '2' and not is_novel(e)]
    wanted_pairs = test-one_leg-len(chosen_novel)
    if one_leg > len(singles) or wanted_pairs < 0 or wanted_pairs > len(pairs):
        raise ValueError(f'Cannot draw {test} test episodes ({one_leg} of one leg): {len(singles)} one-leg, '
                         f'{len(pairs)} two-leg and {len(chosen_novel)} novel candidates')
    tests = rng.sample(singles, one_leg)+rng.sample(pairs, wanted_pairs)+chosen_novel
    held = {e['id'] for e in rng.sample(trained, validation)}
    flown = {leg for e in trained if e['id'] not in held for leg in e['legs']}
    missing = sorted({leg for e in tests for leg in e['legs']}-flown)
    if missing:
        raise ValueError('Test episodes fly legs no training episode flies: ' + ', '.join(missing))
    split = lambda e, name: {**e, 'split': name, 'groups': {**e['groups'], 'novel': 'yes' if is_novel(e) else 'no'}}
    return sorted([split(e, 'validation' if e['id'] in held else 'train') for e in trained]
                  + [split(e, 'test') for e in tests], key=lambda e: e['id'])


def task(episode, *, origin_carla_m, ground_z_m):
    """The episode's task.json content (scenario_task_v1, official episode protocol)."""
    x, y = episode['start_xy']
    height, z = float(episode['height_m']), ground_z_m+.6   # The spawn sits 0.6 m above the ground.
    return {'schema': 'scenario_task_v1', 'scenario_id': f'town10hd-ep-{episode["id"]}',
            'name_zh': f'官方式短题 {episode["id"]}', 'map': 'Town10HD', 'instruction': episode['instruction'],
            'airsim_vehicle_spawn': {'X': x-origin_carla_m[0], 'Y': y-origin_carla_m[1], 'Z': origin_carla_m[2]-z,
                                     'Yaw': episode['yaw_deg'], 'Pitch': 0.0, 'Roll': 0.0},
            'origin_carla_m': list(origin_carla_m), 'start_carla_m': [x, y, z], 'initial_yaw_deg': episode['yaw_deg'],
            'setup_height_m': height, 'altitude_floor_m': height-3.5, 'altitude_ceiling_m': height+9.5,
            'budget': dict(BUDGET), 'evaluation_protocol': PROTOCOL,
            'route': {'waypoints_carla_xy_m': [list(p) for p in episode['points'][1:]], 'goal_radius_m': 20.0,
                      'waypoint_radius_m': 25.0},
            'finish': 'hover', 'setup_climb_speed_m_s': 1.0, 'start_jitter_range': dict(JITTER),
            'reference_path': {'carla_m': [[*p, height] for p in episode['points']], 'length_m': episode['length_m'],
                               'source': 'episode polyline, experiments/exp04-official-episodes/episodes-v1.json'},
            'provenance': {'episode': episode['id'], 'legs': episode['legs'],
                           'legs_table': 'configs/maps/Town10HD/landmarks.json'}}


def scenario_files(episode, origin_carla_m):
    """The text of an episode's task.json and teacher.json, as written into its scenario folder."""
    content = task(episode, origin_carla_m=origin_carla_m, ground_z_m=episode['ground_z_m'])
    return {'task.json': json.dumps(content, indent=1, ensure_ascii=False)+'\n',
            'teacher.json': json.dumps(TEACHER, indent=1)+'\n'}


def split_scenarios(pool):
    """Scenario names of an episodes file's train, validation and test episodes."""
    names = {'train': [], 'validation': [], 'test': []}
    for episode in pool['episodes']:
        names[episode['split']].append(f'town10hd-ep-{episode["id"]}')
    return names
