"""The scenario entry script's pure parts: start jitter and the teacher it loads. No simulator."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
SPEC = importlib.util.spec_from_file_location('scenario_entry', ROOT/'scripts/scenario.py')
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)

from uav_nav.scenario_flight import load_task  # noqa: E402


class ModelWorkerTests(unittest.TestCase):
    def test_the_model_worker_is_told_the_statistics_of_the_weights_it_runs(self):
        public = S.model_command(Path('/out'), None, None)
        self.assertEqual(public[public.index('--unnorm-key')+1], 'vlnv1')
        self.assertNotIn('--adapter', public)
        tuned = S.model_command(Path('/out'), Path('/lora'), {'unnorm_key': 'vlnv11'})
        self.assertEqual(tuned[tuned.index('--unnorm-key')+1], 'vlnv11')
        self.assertEqual(tuned[tuned.index('--adapter')+1], '/lora')
        self.assertEqual(public[public.index('--output')+1], str(Path('/out')/'model'))


class StartJitterTests(unittest.TestCase):

    def test_a_task_jitters_along_and_across_its_first_heading(self):
        task = {**load_task('town10hd-ep-e1e2-045'), 'initial_yaw_deg': 30.,
                'start_jitter_range': {'along_m': 6., 'across_m': 1.5, 'yaw_deg': 15.}}
        c, s = math.cos(math.radians(30.)), math.sin(math.radians(30.))
        x0, y0 = task['start_carla_m'][:2]
        spread = [0., 0.]
        for seed in range(1000):
            moved = S.jittered(task, seed)
            dx, dy = moved['start_carla_m'][0]-x0, moved['start_carla_m'][1]-y0
            along, across = dx*c+dy*s, -dx*s+dy*c
            self.assertLessEqual(abs(along), 6.+1e-9)
            self.assertLessEqual(abs(across), 1.5+1e-9)
            self.assertLessEqual(abs(moved['initial_yaw_deg']-30.), 15.+1e-9)
            self.assertAlmostEqual(moved['airsim_vehicle_spawn']['X']-task['airsim_vehicle_spawn']['X'], dx)
            spread = [max(spread[0], abs(along)), max(spread[1], abs(across))]
        self.assertGreater(spread[0], 5.5)   # It uses the whole range.

    def test_every_jittered_start_of_an_episode_stays_inside_its_checked_take_off_rectangle(self):
        from uav_nav.episodes import TAKEOFF
        root = Path(__file__).resolve().parents[1]
        for folder in sorted((root/'configs/scenarios').glob('town10hd-ep-*'))[::5]:
            task = load_task(folder.name)
            heading = math.radians(task['initial_yaw_deg'])
            c, s = math.cos(heading), math.sin(heading)
            x0, y0 = task['start_carla_m'][:2]
            worst = [0., 0.]
            for seed in range(300):
                moved = S.jittered(task, seed)
                dx, dy = moved['start_carla_m'][0]-x0, moved['start_carla_m'][1]-y0
                worst = [max(worst[0], abs(dx*c+dy*s)), max(worst[1], abs(-dx*s+dy*c))]
            with self.subTest(episode=folder.name):
                # The survey checked the ground within 1 m beyond the jitter.
                self.assertLessEqual(worst[0], TAKEOFF['half_along']-1.)
                self.assertLessEqual(worst[1], TAKEOFF['half_across']-1.)


if __name__ == '__main__':
    unittest.main()
