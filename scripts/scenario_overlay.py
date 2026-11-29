#!/usr/bin/env python3
"""Top-down figure of a test set: one panel per arm, every flown track over the planned routes.

    PYTHONPATH=src python scripts/scenario_overlay.py --eval-set SET --background TOP.png --output OUT.jpg \\
        --arm DIR[,DIR...]=TITLE [DIR[,DIR...]=TITLE ...]

TOP.png is a top-down image of Town10HD (scripts/survey.py takes one), 380 m tall and centred on
CARLA (0, 35). Green: success, yellow: collision, red: any other failure; a cross marks where each
flight ended, a circle the 20 m goal radius.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from uav_nav.scenario_eval import eval_starts, load_eval_set, read_flights  # noqa: E402
from uav_nav.scenario_metrics import NAVIGATION_PHASE, to_carla  # noqa: E402

VIEW_HEIGHT_M, VIEW_CENTRE = 380., (0., 35.)


def panel(background, eval_set, arm_dirs, title):
    img = (background*.55).astype(np.uint8)
    k = img.shape[0]/VIEW_HEIGHT_M
    at = lambda x, y: (int(img.shape[1]/2+(x-VIEW_CENTRE[0])*k), int(img.shape[0]/2+(y-VIEW_CENTRE[1])*k))
    scenarios = {s['label']: s['scenario'] for s in eval_starts(eval_set)}
    tasks = {name: json.loads((ROOT/'configs/scenarios'/name/'task.json').read_text()) for name in set(scenarios.values())}
    for task in tasks.values():
        corners = [task['start_carla_m'][:2], *task['route']['waypoints_carla_xy_m']]
        for a, b in zip(corners, corners[1:]):
            cv2.line(img, at(*a), at(*b), (255, 255, 255), 3)
        cv2.circle(img, at(*corners[-1]), int(task['route']['goal_radius_m']*k), (255, 255, 255), 2)
    flights = [f for arm in arm_dirs for f in read_flights(arm, eval_set)]
    for flight in sorted(flights, key=lambda f: bool(f['success'])):
        run = ROOT/flight['run'] if flight.get('run') else None
        if run is None or not (run/'flight/summary.json').is_file():
            continue
        task = tasks[scenarios[flight['label']]]
        summary = json.loads((run/'flight/summary.json').read_text())
        rows = [json.loads(line) for line in (run/'flight/telemetry.jsonl').read_text().splitlines()
                if f'"{NAVIGATION_PHASE}"' in line]
        if not rows:
            continue
        points = [to_carla([r['vehicle_pose']['position'][a] for a in ('x_val', 'y_val', 'z_val')],
                           summary['global_minus_local_ned_m'], task['origin_carla_m'])[:2] for r in rows]
        color = (0, 220, 0) if flight['success'] else (0, 230, 255) if flight.get('collision') else (40, 40, 255)
        cv2.polylines(img, [np.array([at(*p) for p in points[::5]], np.int32)], False, color, 3)
        cv2.drawMarker(img, at(*points[-1]), color, cv2.MARKER_TILTED_CROSS, 22, 4)
    text = f"{title}: {sum(bool(f['success']) for f in flights)}/{len(flights)}"
    cv2.putText(img, text, (40, 90), 0, 2.4, (0, 0, 0), 12)
    cv2.putText(img, text, (40, 90), 0, 2.4, (255, 255, 255), 4)
    return cv2.resize(img, (1000, 1000))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--eval-set', type=Path, required=True)
    parser.add_argument('--background', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', nargs='+', required=True, help='DIR[,DIR...]=TITLE: the runs of one arm (ASCII; OpenCV draws no other text)')
    args = parser.parse_args(argv)
    eval_set, background = load_eval_set(args.eval_set), cv2.imread(str(args.background))
    if background is None:
        raise SystemExit(f'Cannot read {args.background}')
    panels = [panel(background, eval_set, [Path(d) for d in arm.split('=')[0].split(',')],
                    arm.split('=', 1)[1] if '=' in arm else Path(arm).name) for arm in args.arm]
    cv2.imwrite(str(args.output), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
