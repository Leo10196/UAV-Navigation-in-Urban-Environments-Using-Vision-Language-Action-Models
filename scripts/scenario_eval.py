#!/usr/bin/env python3
"""Plan and report the arms of a fixed test set (experiments/exp04-official-episodes/eval-test-v1.json).

    PYTHONPATH=src python scripts/scenario_eval.py plan --eval-set SET --arm NAME --output DIR \\
        --observation-policy POLICY [--adapter DIR] --what TEXT
    PYTHONPATH=src python scripts/scenario_eval.py report --eval-set SET --arm DIR [DIR ...] --output DIR

plan writes DIR/plan.json and DIR/jobs.txt (one drive.sh line per episode) before any flight, and
refuses an existing DIR or a working tree with changes. report reads each episode's batch summary.json,
checks every flight against its arm's plan (and all arms against one commit and the set's SHA256), and
writes each arm's summary.json and, in OUTPUT, compare.json and compare.md.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from uav_nav.scenario_eval import arm_report, check_arm, eval_jobs, failure_class, load_eval_set, read_flights  # noqa: E402
from uav_nav.scenario_flight import OBSERVATION_POLICIES  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def plan(args):
    eval_set = load_eval_set(args.eval_set)
    if args.output.exists():
        raise SystemExit(f'{args.output} exists: an arm is planned once')
    if git('status', '--short').strip():
        raise SystemExit('The working tree has changes: an arm is flown at a committed state')
    adapter = None if args.adapter is None else {
        'path': relative(args.adapter), 'adapter_safetensors_sha256': sha256(args.adapter/'adapter.safetensors'),
        'adapter_json_sha256': sha256(args.adapter/'adapter.json')}
    jobs = eval_jobs(eval_set, output=relative(args.output), policy=args.observation_policy,
                     adapter=None if args.adapter is None else relative(args.adapter), note=f'{eval_set["id"]} {args.arm}')
    args.output.mkdir(parents=True)
    (args.output/'plan.json').write_text(json.dumps({
        'schema': 'exp04_eval_plan_v1', 'written': datetime.now().strftime('%Y-%m-%d %H:%M')+' before any flight of this arm',
        'git_commit': git('rev-parse', 'HEAD').strip(), 'eval_set': {'path': relative(args.eval_set), 'sha256': sha256(args.eval_set)},
        'arm': args.arm, 'what': args.what, 'model': adapter or 'public OpenFly weights, no adapter',
        'observation_policy': args.observation_policy, 'flights': len(jobs), 'success': eval_set['success'],
        'rules': eval_set['rules']}, indent=1)+'\n')
    (args.output/'jobs.txt').write_text(''.join(f'{label}|{command}\n' for label, command in jobs))
    print(args.output/'plan.json', len(jobs), 'flights')
    return 0


def _rate(group, key):
    if not group.get('flights') or not group[key].get('of', group['flights']):
        return '–'
    entry = group[key]
    low, high = entry['wilson95']
    return f"{entry['count']}/{entry.get('of', group['flights'])}（{100*entry['rate']:.0f}%，{100*low:.0f}–{100*high:.0f}%）"


def _row(name, group):
    error = group.get('navigation_error_m') or {}
    fmt = lambda v, digits=1: '–' if v is None else f'{v:.{digits}f}'
    return (f"| {name} | {_rate(group, 'success')} | {_rate(group, 'oracle_success')} | {fmt(error.get('mean'))}／"
            f"{fmt(error.get('median'))} | {fmt(group.get('spl_mean'), 2)} | {_rate(group, 'collision')} | "
            f"{_rate(group, 'route_followed')} | {_rate(group, 'model_explicit_stop')} |")


def report(args):
    eval_set = load_eval_set(args.eval_set)
    set_sha = sha256(args.eval_set)
    arms, checks = {}, []
    for folder in args.arm:
        planned = json.loads((folder/'plan.json').read_text())
        flights = read_flights(folder, eval_set)
        result = arm_report(eval_set, flights)
        problems = check_arm(planned, eval_set, flights, ROOT)
        if planned['eval_set']['sha256'] != set_sha:
            problems.append(f"planned on eval set {planned['eval_set']['sha256'][:12]}, reported on {set_sha[:12]}")
        checks += [f"{planned['arm']}: {problem}" for problem in problems]
        (folder/'summary.json').write_text(json.dumps({'plan': 'plan.json', 'arm': planned['arm'], 'report': result, 'checks': problems,
                                                       'flights': [{key: f.get(key) for key in (
            'label', 'run', 'success', 'model_explicit_stop', 'collision', 'navigation_error_m', 'spl', 'navigation_time_s',
            'actions_executed', 'failure_reason', 'route')} | {'class': failure_class(f)} for f in flights]}, indent=1)+'\n')
        arms[planned['arm']] = {'folder': relative(folder), 'plan': planned, 'report': result, 'checks': problems}
    if len({arm['plan']['git_commit'] for arm in arms.values()}) > 1:
        checks.append('arms flown at different commits: ' + ', '.join(f"{name} {arm['plan']['git_commit'][:7]}" for name, arm in arms.items()))
    name = lambda n: n if arms[n]['report']['complete'] else f"{n}（未完成，已飞 {arms[n]['report']['flown']}/{arms[n]['report']['planned']} 架）"
    head = ('| 组 | 成功率（95%区间） | 到过终点20米内 | 导航误差 均值／中位（米） | SPL | 碰撞 | 走对路线 | 模型明确STOP |\n'
            '|---|---|---|---|---|---|---|---|')
    lines = [f"# {eval_set['id']}：各组对比", '', eval_set.get('group', ''), '']
    lines += ['**检查未通过：**', *[f'- {c}' for c in checks], ''] if checks else ['每一架都与所属组的方案一致（路线、起点、模型、取图方式、提交、工作区干净）。', '']
    lines += [head] + [_row(name(n), arm['report']['all']) for n, arm in arms.items()]
    first = next(iter(arms.values()))['report']['groups'] if arms else {}
    for group, values in first.items():   # Success per value of each group the set declares.
        lines += ['', f'## 按 {group} 分组的成功数', '', '| 组 | '+' | '.join(values)+' |', '|---|'+'---|'*len(values)]
        for n, arm in arms.items():
            lines.append(f'| {name(n)} | '+' | '.join(f"{g['success']['count']}/{g['flights']}" if g.get('flights') else '–'
                                                      for g in arm['report']['groups'][group].values())+' |')
    fmt = lambda v, digits=1: '–' if v is None else f'{v:.{digits}f}'
    lines += ['', '## 飞行方式与速度', '', '至少5个动作的架次取中位数；交接数为全部架次之和。', '',
              '| 组 | 模型 | 取图方式 | 推理中位数（秒） | 导航时间中位数（秒） | 每个动作用时（秒） | 路径速度（米/秒） | 同向动作运动中交接 | 前进动作运动中交接 |',
              '|---|---|---|---|---|---|---|---|---|']
    for n, arm in arms.items():
        result, model = arm['report'], arm['plan']['model']
        speed = result['speed']
        lines.append(f"| {name(n)} | {model if isinstance(model, str) else model['path']} | {arm['plan']['observation_policy']} | "
                     f"{fmt(result['batch_summary']['model_inference_s'].get('median'), 2)} | {fmt(result['all'].get('navigation_time_s_median'), 0)} | "
                     f"{fmt(speed['s_per_action_median'])} | {fmt(speed['path_speed_m_s_median'], 2)} | "
                     f"{'/'.join(map(str, speed['same_direction_boundaries_in_motion']))} | {'/'.join(map(str, speed['forward_boundaries_in_motion']))} |")
    classes = sorted({c for arm in arms.values() for c in arm['report']['failure_classes']})
    lines += ['', '## 每架的结局', '', '| 组 | '+' | '.join(classes)+' |', '|---|'+'---|'*len(classes)]
    for n, arm in arms.items():
        lines.append(f'| {name(n)} | '+' | '.join(str(arm['report']['failure_classes'].get(c, 0)) for c in classes)+' |')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'compare.json').write_text(json.dumps({'eval_set': {'path': relative(args.eval_set), 'sha256': set_sha},
                                                        'checks': checks, 'arms': arms}, indent=1)+'\n')
    (args.output/'compare.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return 0


def parser():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('plan')
    p.add_argument('--eval-set', type=Path, required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--observation-policy', required=True, choices=OBSERVATION_POLICIES)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--what', required=True)
    r = commands.add_parser('report')
    r.add_argument('--eval-set', type=Path, required=True)
    r.add_argument('--arm', type=Path, nargs='+', required=True)
    r.add_argument('--output', type=Path, required=True)
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    return plan(args) if args.command == 'plan' else report(args)


if __name__ == '__main__':
    sys.exit(main())
