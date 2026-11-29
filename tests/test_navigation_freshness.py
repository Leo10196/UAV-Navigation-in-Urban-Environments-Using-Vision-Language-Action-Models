"""Synthetic clock/state checks; no simulator execution."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uav_nav.takeoff import fresh_observation

class FreshnessTests(unittest.TestCase):
    def test_duplicate_waits_for_new_tick(self):
        states = iter([10,10,11])
        def read(): return (SimpleNamespace(timestamp=next(states)),None,None)
        with patch('uav_nav.takeoff.time.sleep') as sleep:
            self.assertEqual(fresh_observation(read,10)[0].timestamp,11)
            self.assertEqual(sleep.call_count,2)

    def test_frozen_timestamp_times_out(self):
        with patch('uav_nav.takeoff.time.monotonic', side_effect=[0,.1,1.01]), patch('uav_nav.takeoff.time.sleep'):
            with self.assertRaises(TimeoutError):
                fresh_observation(lambda:(SimpleNamespace(timestamp=10),None,None),10)

    def test_regression_fails_immediately(self):
        with self.assertRaisesRegex(RuntimeError,'regressed'):
            fresh_observation(lambda:(SimpleNamespace(timestamp=9),None,None),10)

    def test_checks_remain_active_during_wait(self):
        calls = [0]
        def read():
            calls[0] += 1
            if calls[0] == 2: raise RuntimeError('New collision')
            return (SimpleNamespace(timestamp=10),None,None)
        with patch('uav_nav.takeoff.time.sleep'):
            with self.assertRaisesRegex(RuntimeError,'collision'):
                fresh_observation(read,10)

    def test_invalid_stamp_rejected(self):
        for stamp in [None,0,float('nan'),True]:
            with self.assertRaises(RuntimeError):
                fresh_observation(lambda:(SimpleNamespace(timestamp=stamp),None,None),10)

if __name__ == '__main__': unittest.main()
