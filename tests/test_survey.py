"""Pure parts of the aerial survey tool; no simulator."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
SPEC = importlib.util.spec_from_file_location('survey', ROOT/'scripts/survey.py')
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


class SurveyGeometryTests(unittest.TestCase):
    def test_a_start_column_covers_its_rectangle_along_the_heading(self):
        points = S.column_points(0., 0., 90., 6., 1.5)
        self.assertTrue(all(abs(y) <= 6.+1e-9 and abs(x) <= 1.5+1e-9 for x, y in points))
        for corner in ((1.5, 6.), (-1.5, 6.), (1.5, -6.), (-1.5, -6.)):
            self.assertTrue(any(abs(x-corner[0]) < 1e-9 and abs(y-corner[1]) < 1e-9 for x, y in points), corner)

    def test_the_roof_grid_starts_at_its_corner_and_steps_inside_the_bounds(self):
        xs, ys = S.roof_requests((-150., 200., -110., 180.), 3.)
        self.assertEqual((len(xs), len(ys)), (117, 97))
        self.assertEqual((xs[0], ys[0]), (-150., -110.))
        self.assertLessEqual(xs[-1], 200.)
        self.assertLessEqual(ys[-1], 180.)


    def test_a_column_survey_reports_every_tenth_start_and_the_last(self):
        class Hit:
            def __init__(self, z): self.location = type('L', (), {'z': z})()
        class World:
            def cast_ray(self, top, bottom):
                return [Hit(2. if top.x > 100.5 and top.y < -.25 else .1)]
        carla = type('C', (), {'Location': staticmethod(lambda **k: type('L', (), k)())})
        starts = {f's{i:02d}': {'x': 100., 'y': 0., 'yaw': 0., 'half_along': 1., 'half_across': .5, 'ceiling': 60.}
                  for i in range(12)}
        said = []
        found = S.survey_columns(World(), carla, starts, report=said.append)
        self.assertEqual(said, ['COLUMN 10/12', 'COLUMN 12/12'])
        self.assertEqual(found['s03']['ground_z_m'], .1)
        self.assertEqual(found['s03']['max_z_m'], 2.)
        self.assertEqual(found['s03']['max_at_xy_m'], [101., -.5])
        self.assertEqual(found['s03']['points'], 15)

    def test_sessions_go_beside_the_output(self):
        self.assertEqual(S.sessions_dir(Path('/a/b/views')), Path('/a/b/sessions'))
        self.assertEqual(S.sessions_dir('/a/b/columns.json'), Path('/a/b/sessions'))


if __name__ == '__main__':
    unittest.main()
