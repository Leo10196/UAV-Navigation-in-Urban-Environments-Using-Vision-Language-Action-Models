"""Synthetic asynchronous RPC completions; no simulator or flight evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uav_nav.takeoff import _VelocityLeases


class Future:
    """Mirror msgpack: callback precedes ready flag; attachment never replays."""
    def __init__(self):
        self.result = self.error = self.callback = None
        self.ready = False

    def attach_callback(self, callback):
        self.callback = callback

    def finish(self, result=False, error=None):
        self.result, self.error = result, error
        if self.callback:self.callback(self)
        self.ready = True

    def get(self):
        raise AssertionError('Streaming lease confirmation must not call blocking get()')


class VelocityLeaseTests(unittest.TestCase):
    def test_false_already_completed_and_callback_before_ready_are_retained(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'leases.jsonl'
            leases = _VelocityLeases(lambda *a:None, lambda:None, path, 16)
            first, second = Future(), Future()
            first.finish(False)
            leases.replace(first)
            leases.replace(second)
            second.finish(True)
            leases.poll(); leases.cancel_and_drain(None)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row['return_value'] for row in rows], [False, True])
            self.assertEqual([row['event'] for row in rows], ['lease_replaced', 'lease_cancelled'])
            self.assertTrue(all(row['confirmed'] for row in rows))
            self.assertTrue(all('issued_monotonic_s' in row and 'completed_monotonic_s' in row for row in rows))

    def test_rpc_error_remains_failure_and_cleanup_does_not_mask_original_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'leases.jsonl'
            def broken_cancel(*args):raise RuntimeError('cancel failed')
            leases = _VelocityLeases(broken_cancel, lambda:None, path, 16)
            first, second = Future(), Future()
            leases.replace(first); leases.replace(second)
            error = TimeoutError('original request error')
            first.finish(error=error)
            with self.assertRaises(TimeoutError) as caught:leases.poll()
            self.assertIs(caught.exception,error)
            leases.cancel_and_drain(error)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertFalse(rows[0]['confirmed'])
            self.assertIn('original request error',rows[-1]['original_error'])
            self.assertIn('cancel failed',rows[-1]['error'])
            self.assertEqual(rows[-1]['active_lease_index'],1)
            with self.assertRaisesRegex(RuntimeError,'cancel failed'):
                leases.cancel_and_drain(None)

    def test_ack_arriving_after_deadline_before_poll_is_still_late(self):
        clock=[0.]
        with tempfile.TemporaryDirectory() as folder, \
             patch('uav_nav.takeoff.time.monotonic',side_effect=lambda:clock[0]):
            path=Path(folder)/'leases.jsonl'
            leases=_VelocityLeases(lambda *a:None,lambda:None,path,16)
            first,second=Future(),Future()
            leases.replace(first);clock[0]=.2;leases.replace(second)
            clock[0]=3.;first.finish(False)
            with self.assertRaisesRegex(TimeoutError,'arrived after the 2s'):
                leases.poll()
            row=json.loads(path.read_text().splitlines()[0])
            self.assertFalse(row['confirmed'])
            self.assertAlmostEqual(row['completed_monotonic_s']-row['replaced_monotonic_s'],2.8)


if __name__=='__main__':unittest.main()
