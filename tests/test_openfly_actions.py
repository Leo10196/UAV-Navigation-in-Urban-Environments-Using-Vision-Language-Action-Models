import ast
import math
from pathlib import Path
import unittest
import numpy as np
from uav_nav.openfly_actions import decode_details, VECTORS, REFERENCE_COMMIT

class ActionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).resolve().parents[1]/'third_party/openfly_reference'/REFERENCE_COMMIT/'train/eval.py'
        tree=ast.parse(path.read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('getPoseAfterMakeAction','convert_to_action_id')]
        cls.ref={'math':math,'np':np}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),cls.ref)
    def test_details_match_original_dictionary_for_both_protocols(self):
        for protocol in ('strict_v1', 'official_eval_v1'):
            for expected, vector in enumerate(VECTORS):
                with self.subTest(protocol=protocol, action=expected):
                    result = decode_details(vector, protocol=protocol)
                    self.assertEqual(result, {
                        'protocol': protocol, 'reference_commit': REFERENCE_COMMIT,
                        'action_id': self.ref['convert_to_action_id'](vector),
                        'standard_action_id': expected, 'matched_standard_action': True,
                        'fallback_to_stop': False,
                        'stop_origin': 'explicit' if expected == 0 else None,
                        'rounded_action': vector.tolist(),
                    })
    def test_an_unmatched_vector_decodes_to_the_official_fallback_stop(self):
        for vector in (np.zeros(8), [1,9,0,0,0,0,0,0], [0,4,0,0,0,0,0,0]):
            with self.subTest(vector=vector):
                official = decode_details(vector, protocol='official_eval_v1')
                self.assertEqual(official['action_id'], self.ref['convert_to_action_id'](np.rint(vector).astype(int)))
                self.assertIsNone(official['standard_action_id'])
                self.assertFalse(official['matched_standard_action'])
                self.assertTrue(official['fallback_to_stop'])
                self.assertEqual(official['stop_origin'], 'fallback')
    def test_details_follow_original_rounding_including_even_ties(self):
        # The original caller rounds before dictionary lookup: 0.5->0,
        # 2.5->2 and 3.5->4, rather than rounding every half upward.
        vectors = [
            [.5,0,0,0,0,0,0,0], [.500001,0,0,0,0,0,0,0],
            [1.5,0,0,0,0,0,0,0], [0,2.5,0,0,0,0,0,0],
            [0,3.5,0,0,0,0,0,0], [0,2.500001,0,0,0,0,0,0],
            [0,0,14.5,0,0,0,0,0], [0,0,14.500001,0,0,0,0,0],
            [-.5,3,0,0,0,0,0,0],
        ]
        for vector in vectors:
            rounded = np.asarray(vector).round().astype(int)
            with self.subTest(vector=vector):
                result = decode_details(vector, protocol='official_eval_v1')
                self.assertEqual(result['rounded_action'], rounded.tolist())
                self.assertEqual(result['action_id'], self.ref['convert_to_action_id'](rounded))
    def test_details_reject_malformed_inputs_instead_of_fallback(self):
        malformed = ([], [1,2], np.zeros((1,8)), np.zeros((8,1)),
                     [float('nan')]*8, [float('inf')]*8, [float('-inf')]*8)
        for vector in malformed:
            with self.subTest(vector=vector):
                with self.assertRaisesRegex(ValueError, '^Expected finite 8-vector$'):
                    decode_details(vector, protocol='official_eval_v1')
    def test_details_reject_unknown_protocol(self):
        for protocol in ('official', '', None, True):
            with self.subTest(protocol=protocol):
                with self.assertRaisesRegex(ValueError, '^Unknown action decoding protocol$'):
                    decode_details(VECTORS[0], protocol=protocol)
