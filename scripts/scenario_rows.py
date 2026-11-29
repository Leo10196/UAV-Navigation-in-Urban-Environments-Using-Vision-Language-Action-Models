#!/usr/bin/env python3
"""Training rows from every collection flight of the training and validation episodes, labelled by today's teachers.

    PYTHONPATH=src python scripts/scenario_rows.py --episodes experiments/exp04-official-episodes/episodes-v1.json --output DIR

Reads outputs/scenarios/<episode>/collect-*: teacher and DAgger flights train, the teacher flights
of the validation episodes validate. Test episodes are never read, and a flight of a reserved test
seed (800-899) stops the build. Writes DIR/rows.json and DIR/report.json (counts by episode, action
and transition, the flights, and the SHA256 of each teacher's files).
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from uav_nav.episodes import split_scenarios  # noqa: E402
from uav_nav.training import transition  # noqa: E402
from uav_nav.teacher import load_teacher, teacher_files  # noqa: E402
from uav_nav.scenario_dataset import RESERVED_SEEDS, build_dataset, select_runs  # noqa: E402
from uav_nav.scenario_flight import load_task  # noqa: E402

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--episodes', type=Path, required=True,
                        help='An Exp04 episodes file: its training and validation episodes')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    names = split_scenarios(json.loads(args.episodes.read_text()))
    scenarios, validation = names['train']+names['validation'], set(names['validation'])
    tasks = {name: load_task(name) for name in scenarios}
    folders = {name: ROOT/'configs/scenarios'/name for name in scenarios}
    teachers = {name: load_teacher(folders[name], task) for name, task in tasks.items()}
    found = select_runs([ROOT/'outputs/scenarios'/name for name in scenarios], validation_scenarios=validation)
    rows_path = args.output/'rows.json'
    report = build_dataset(found['runs'], rows_path, tasks, validation_runs=found['validation_runs'],
                           incomplete_runs=found['incomplete_runs'], teacher_now=teachers, reserved_seeds=RESERVED_SEEDS)
    rows = json.loads(rows_path.read_text())
    train = [r for r in rows if r['split'] == 'train']
    dagger = {Path(run).name for run in found['incomplete_runs']}
    report.update(
        by_route={f'{task}/{split}': n for (task, split), n in sorted(collections.Counter(
            (r['task'], r['split']) for r in rows).items())},
        by_action=dict(sorted(collections.Counter(r['action_id'] for r in train).items())),
        by_transition=dict(collections.Counter(transition(r) for r in train).most_common()),
        dagger_rows=sum(r['episode'] in dagger for r in rows), flights=found['flights'],
        teacher_files={name: teacher_files(folder) for name, folder in folders.items()},
        episodes_file={'path': str(args.episodes), 'sha256': hashlib.sha256(args.episodes.read_bytes()).hexdigest()},
        git_commit=subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())
    (args.output/'report.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps({key: report[key] for key in ('rows', 'train', 'validation', 'dagger_rows', 'relabelled_rows',
                                                   'by_action')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
