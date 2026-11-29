#!/usr/bin/env python3
"""Official-style episodes for Exp04: propose legs, list candidates, look at them, freeze the set.

    episodes.py legs                          append the reverse legs to configs/maps/Town10HD/landmarks.json
    episodes.py candidates --output DIR       candidates.json, starts.json (take-off rectangles), views.json
    episodes.py sheet --views DIR --requests views.json --output DIR    labelled contact sheets, 12 views each
    episodes.py freeze --columns F --review F --output experiments/exp04-official-episodes
    episodes.py write --episodes F            rewrite the scenario folders from an episodes file

starts.json and views.json are for scripts/survey.sh column and views. freeze keeps candidates whose take-off
rectangle is open ground and whose legs passed the look (review.json: {leg id: "ok" or why not}), splits
them (uav_nav.episodes.assign) and writes episodes-v1.json, eval-test-v1.json and configs/scenarios/town10hd-ep-*.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from uav_nav import episodes as P  # noqa: E402
from uav_nav.teacher import RoofGrid  # noqa: E402

LEGS = ROOT/'configs/maps/Town10HD/landmarks.json'
ROOFS = ROOT/'configs/maps/Town10HD/roofs.json'
SCENARIOS = ROOT/'configs/scenarios'
NEW = ('exp04 candidate', 'exp04 survey')


def ref(path):
    path = Path(path).resolve()
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return {'path': str(shown), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False)+'\n')


def legs_command(args):
    content = json.loads(LEGS.read_text())
    if any(leg.get('source') in NEW for leg in content['legs']):
        raise SystemExit('The table already has Exp04 legs')
    found = P.new_legs(P.load_legs(LEGS), RoofGrid.load(ROOFS))
    content['legs'] += found
    dump(LEGS, content)
    print(f'{len(found)} legs:', ', '.join(f"{leg['id']} {leg['from']}->{leg['to']}" for leg in found))
    return 0


def candidates_command(args):
    legs, out = P.load_legs(LEGS), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    found = P.candidates(legs, RoofGrid.load(ROOFS))
    dump(out/'candidates.json', {'legs_table': ref(LEGS), 'roofs': ref(ROOFS), 'candidates': found})
    dump(out/'starts.json', {c['id']: {'x': c['start_xy'][0], 'y': c['start_xy'][1], 'yaw': c['yaw_deg'],
                                       **P.TAKEOFF} for c in found})
    views = {}
    for leg in legs['legs'].values():   # From where the leg starts and from half way, along it, at 45 m.
        for name, k in (('a', 0.), ('b', .5)):
            x, y = (leg['from_xy'][i]+(leg['to_xy'][i]-leg['from_xy'][i])*k for i in (0, 1))
            views[f"{leg['id']}-{name}"] = {'x': x, 'y': y, 'z': 45.0, 'yaw': leg['bearing_deg'], 'pitch': 0.0}
    dump(out/'views.json', views)
    print(f"{len(found)} candidates from {len(legs['legs'])} legs; {len(views)} views")
    return 0


def sheet_command(args):
    import cv2
    import numpy as np
    views, legs = json.loads(Path(args.requests).read_text()), P.load_legs(LEGS)['legs']
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(views, key=lambda n: (legs[n.rsplit('-', 1)[0]]['source'] not in NEW, n))
    for k in range(0, len(names), 12):
        tiles = []
        for name in names[k:k+12]:
            image = cv2.resize(cv2.imread(str(Path(args.views)/f'{name}.png')), (640, 480))
            leg = legs[name.rsplit('-', 1)[0]]
            for text, y in ((f"{name} {leg['from']}->{leg['to']}", 30), (leg['phrase'][:70], 60)):
                cv2.putText(image, text, (10, y), 0, .7, (0, 0, 0), 5)
                cv2.putText(image, text, (10, y), 0, .7, (255, 255, 255), 2)
            tiles.append(image)
        tiles += [np.zeros_like(tiles[0])]*(-len(tiles) % 3)
        rows = [np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)]
        cv2.imwrite(str(out/f'sheet-{k//12+1:02d}.jpg'), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'{-(-len(names)//12)} sheets in {out}')
    return 0


def freeze_command(args):
    out = Path(args.output)
    targets = [out/'episodes-v1.json', out/'eval-test-v1.json']
    if any(p.exists() for p in targets) or list(SCENARIOS.glob('town10hd-ep-*')):
        raise SystemExit('An episode set is already frozen')
    legs, roofs = P.load_legs(LEGS), RoofGrid.load(ROOFS)
    columns, review = json.loads(Path(args.columns).read_text()), json.loads(Path(args.review).read_text())
    unchecked = [i for i, leg in legs['legs'].items() if leg['source'] in NEW and review.get(i) != 'ok']
    if unchecked:
        raise SystemExit('Legs in the table without an "ok" look: ' + ', '.join(unchecked))
    kept, refused = [], {}
    for c in P.candidates(legs, roofs):
        column = columns.get(c['id'])
        if column is None:
            raise SystemExit(f"No take-off survey for {c['id']}")
        height = P.clear_height(c['points'], roofs, column['ground_z_m'] or 0.)
        if not P.start_ok(column) or height is None:
            refused[c['id']] = 'take-off rectangle' if not P.start_ok(column) else 'roofs at the surveyed ground'
            continue
        kept.append({**c, 'height_m': height, 'ground_z_m': round(column['ground_z_m'], 3)})
    novel = P.novel_pairs(kept)
    chosen = P.assign(kept, novel_pairs=novel, one_leg=args.one_leg)
    for e in chosen:
        e['scenario'] = f"town10hd-ep-{e['id']}"
    tests = [e for e in chosen if e['split'] == 'test']
    order = sorted(tests, key=lambda e: e['id'])
    random.Random(4).shuffle(order)   # Flight order: mixed, so an arm cut short is not one kind of episode.
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    count = lambda split: sum(e['split'] == split for e in chosen)
    dump(targets[0], {'schema': 'exp04_episodes_v1', 'frozen': dt.datetime.now().isoformat(timespec='seconds'),
                      'git_commit': commit, 'legs_table': ref(LEGS), 'roofs': ref(ROOFS), 'columns': ref(args.columns),
                      'review': ref(args.review), 'novel_pairs': novel,
                      'counts': {'candidates': len(kept)+len(refused), 'refused_starts': len(refused), 'kept': len(kept),
                                 'train': count('train'), 'validation': count('validation'), 'test': count('test'),
                                 'test_one_leg': sum(e['groups']['legs'] == '1' for e in tests)},
                      'refused': refused, 'episodes': chosen})
    dump(targets[1], {'schema': 'exp04_eval_set_v1', 'id': 'eval-test-v1', 'episodes_file': ref(targets[0]),
                      'flights_per_model': len(order),
                      'episodes': [{'id': e['id'], 'scenario': e['scenario'], 'groups': e['groups']} for e in order],
                      'groups': {'legs': 'one leg or two joined legs', 'turn': 'none, slight (15-50 deg) or corner',
                                 'novel': 'yes: a pair of legs that no training episode flies together'},
                      'success': 'official_episode_v1: the flight ends (model STOP or 100 actions) with the drone within '
                                 '20 m (horizontal) of the goal, no collision',
                      'rules': ['Every arm flies every episode once, in this order, at one commit.',
                                'No test episode is flown before evaluation, teacher flights included.',
                                'Every started flight counts; a flight without metrics is a failure.']})
    for e in chosen:
        write_scenario(e, legs['origin_carla_m'])
    print(json.dumps({'novel_pairs': novel, **json.loads(targets[0].read_text())['counts']}))
    return 0


def write_scenario(episode, origin):
    folder = SCENARIOS/episode['scenario']
    folder.mkdir(exist_ok=True)
    for name, text in P.scenario_files(episode, origin).items():
        (folder/name).write_text(text)


def write_command(args):
    pool, origin = json.loads(Path(args.episodes).read_text()), P.load_legs(LEGS)['origin_carla_m']
    for e in pool['episodes']:
        write_scenario(e, origin)
    print(f"{len(pool['episodes'])} scenario folders")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('legs')
    commands.add_parser('candidates').add_argument('--output', type=Path, required=True)
    sheet = commands.add_parser('sheet')
    for name in ('--views', '--requests', '--output'):
        sheet.add_argument(name, type=Path, required=True)
    freeze = commands.add_parser('freeze')
    for name in ('--columns', '--review', '--output'):
        freeze.add_argument(name, type=Path, required=True)
    freeze.add_argument('--one-leg', type=int, default=40, help='one-leg test episodes of the 100')
    commands.add_parser('write').add_argument('--episodes', type=Path, required=True)
    args = parser.parse_args(argv)
    return {'legs': legs_command, 'candidates': candidates_command, 'sheet': sheet_command, 'freeze': freeze_command,
            'write': write_command}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
