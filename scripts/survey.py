#!/usr/bin/env python3
"""Aerial survey of a map through CARLA: views, a roof-height grid, and clearance at start spots.

    survey.sh views  --requests VIEWS.json --output DIR
    survey.sh roofs  --bounds X0 X1 Y0 Y1 --step 3 --output roofs.json
    survey.sh column --starts STARTS.json --output columns.json

VIEWS.json is {name: {x, y, z, yaw, pitch}} in CARLA world metres and degrees; each
view is a 1280x960, 90 deg frame like the onboard camera's. STARTS.json is {name: {x,
y, yaw, half_along, half_across, ceiling}}; each start gets the ground height range and
the highest hit in that rectangle. One simulator runs per command; no AirSim client,
no flight. Results are for choosing routes, never model input.
"""
import argparse
import json
import math
from pathlib import Path
import queue
import sys

import numpy as np

from uav_nav.sim import PROJECT_ROOT as ROOT, dump_json
from uav_nav import sim  # noqa: E402



def sessions_dir(output):
    """Simulator session records go beside the command's output."""
    return Path(output).resolve().parent/'sessions'


def replace_json(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value)+'\n')
    temporary.replace(path)


def roof_requests(bounds, step):
    """Grid x and y values from the lower corner, every step metres, inside the bounds."""
    x0, x1, y0, y1 = bounds
    return [float(v) for v in np.arange(x0, x1+1e-6, step)], [float(v) for v in np.arange(y0, y1+1e-6, step)]


def column_points(x, y, yaw_deg, half_along, half_across, spacing=.5):
    """World points of a rectangle centred on (x, y), its long side along yaw_deg."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    along = np.linspace(-half_along, half_along, int(round(2*half_along/spacing))+1)
    across = np.linspace(-half_across, half_across, int(round(2*half_across/spacing))+1)
    return [(x+a*c-b*s, y+a*s+b*c) for a in along for b in across]


def highest_hit(world, carla, x, y, top=400., bottom=-30.):
    hits = world.cast_ray(carla.Location(x=float(x), y=float(y), z=top), carla.Location(x=float(x), y=float(y), z=bottom))
    return max((hit.location.z for hit in hits), default=None)


def survey_columns(world, carla, starts, report=lambda line: print(line, flush=True)):
    """Highest and lowest ray hits over each start's rectangle and the ground at its centre; a line every ten."""
    result = {}
    for i, (name, start) in enumerate(starts.items(), 1):
        points = column_points(start['x'], start['y'], start['yaw'], start['half_along'], start['half_across'])
        hits = [(highest_hit(world, carla, x, y, top=start['ceiling']), (x, y)) for x, y in points]
        hits = [(h, xy) for h, xy in hits if h is not None]
        ground = highest_hit(world, carla, start['x'], start['y'], top=start['ceiling'])
        top = max(hits)
        result[name] = {**start, 'ground_z_m': ground, 'min_z_m': min(hits)[0], 'max_z_m': top[0],
                        'max_at_xy_m': [round(v, 2) for v in top[1]], 'points': len(hits)}
        if i % 10 == 0 or i == len(starts):
            report(f'COLUMN {i}/{len(starts)}')
    return result


def capture(world, carla, view, path):
    blueprint = world.get_blueprint_library().find('sensor.camera.rgb')
    for key, value in (('image_size_x', 1280), ('image_size_y', 960), ('fov', 90)):
        blueprint.set_attribute(key, str(value))
    camera = world.spawn_actor(blueprint, carla.Transform(
        carla.Location(x=view['x'], y=view['y'], z=view['z']),
        carla.Rotation(pitch=view.get('pitch', 0.), yaw=view['yaw'], roll=0.)))
    frames = queue.Queue()
    camera.listen(frames.put)
    try:
        for _ in range(20):   # Let exposure settle.
            image = frames.get(timeout=30)
        image.save_to_disk(str(path))
    finally:
        camera.stop()
        camera.destroy()


def run(args):
    def setup(out):
        import carla
        client = carla.Client('127.0.0.1', 2000)
        client.set_timeout(120.)
        world = client.get_world()
        output = Path(args.output)
        if args.command == 'views':
            output.mkdir(parents=True, exist_ok=True)
            views = json.loads(Path(args.requests).read_text())
            for name, view in views.items():
                capture(world, carla, view, output/f'{name}.png')
            return {'views': sorted(views)}
        if args.command == 'roofs':
            xs, ys = roof_requests(args.bounds, args.step)
            grid = {'schema': 'roof_grid_v1', 'map': args.map, 'x0': xs[0], 'y0': ys[0], 'step_m': args.step,
                    'method': 'highest CARLA ray hit from z=400 m at each grid point', 'top_m': [], 'partial': True}
            if output.is_file():   # Resume a scan the simulator crashed in, if it is the same grid.
                done = json.loads(output.read_text())
                if done.get('partial') and all(done[k] == grid[k] for k in ('map', 'x0', 'y0', 'step_m')):
                    grid['top_m'] = done['top_m']
            for x in xs[len(grid['top_m']):]:   # A column at a time, kept on disk.
                grid['top_m'].append([round(highest_hit(world, carla, x, y) or 0., 1) for y in ys])
                replace_json(output, grid)
                print(f'ROOFS x={x:g} done', flush=True)
            grid.pop('partial')
            replace_json(output, grid)
            return {'grid': [len(xs), len(ys)]}
        result = survey_columns(world, carla, json.loads(Path(args.starts).read_text()))
        dump_json(output, result)
        return {'starts': sorted(result)}
    sessions = sessions_dir(args.output)
    sessions.mkdir(parents=True, exist_ok=True)
    return sim.run_session(sim.simulator_binary(), argparse.Namespace(map=args.map, quality='High',
                               resolution=(1280, 720)), setup=setup, output_parent=sessions,
                               purpose='aerial_survey_'+args.command, stop_after_s=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('views', 'roofs', 'column'):
        command = commands.add_parser(name)
        command.add_argument('--map', default='Town10HD')
        command.add_argument('--output', type=Path, required=True)
    commands.choices['views'].add_argument('--requests', type=Path, required=True)
    commands.choices['roofs'].add_argument('--bounds', type=float, nargs=4, required=True, metavar=('X0', 'X1', 'Y0', 'Y1'))
    commands.choices['roofs'].add_argument('--step', type=float, default=3.)
    commands.choices['column'].add_argument('--starts', type=Path, required=True)
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
