"""Owned window close and signal fallback; no actual UI events or processes."""
import subprocess
import unittest
from unittest import mock

from uav_nav.sim import stop_owned_process


class ShutdownPathTests(unittest.TestCase):
    def process(self):
        p = mock.Mock(spec=subprocess.Popen)
        p.pid = 12345
        p.poll.return_value = None
        return p

    def test_clean_window_exit_never_sends_signal(self):
        p = self.process()
        p.wait.return_value = 0
        with mock.patch('uav_nav.sim.request_owned_window_close', return_value={'requested': True}):
            result = stop_owned_process(p, method='window_close_then_sigterm')
        self.assertTrue(result['passed'])
        p.terminate.assert_not_called()
        p.kill.assert_not_called()

    def test_crash_after_window_close_still_fails(self):
        p = self.process()
        p.wait.return_value = -11
        with mock.patch('uav_nav.sim.request_owned_window_close', return_value={'requested': True}):
            result = stop_owned_process(p, method='window_close_then_sigterm')
        self.assertFalse(result['passed'])
        p.terminate.assert_not_called()

    def test_missing_owned_window_falls_back_to_sigterm(self):
        p = self.process()
        p.wait.return_value = -15
        with mock.patch('uav_nav.sim.request_owned_window_close', return_value={'requested': False}):
            result = stop_owned_process(p, method='window_close_then_sigterm')
        self.assertTrue(result['passed'])
        p.terminate.assert_called_once_with()
        p.kill.assert_not_called()

    def test_engine_encoded_sigterm_is_only_accepted_after_our_signal(self):
        p=self.process();p.wait.return_value=143
        result=stop_owned_process(p,method='sigterm')
        self.assertTrue(result['passed']);self.assertEqual(result['returncode'],143)
        self.assertEqual(result['signals'],['SIGTERM'])
        p=self.process();p.wait.return_value=143
        with mock.patch('uav_nav.sim.request_owned_window_close',return_value={'requested':True}):
            result=stop_owned_process(p,method='window_close_then_sigterm')
        self.assertFalse(result['passed']);p.terminate.assert_not_called()
        p=self.process();p.poll.return_value=143;p.returncode=143
        self.assertFalse(stop_owned_process(p)['passed']);p.terminate.assert_not_called()

    def test_sigterm_then_segfault_is_still_failure(self):
        for code in (-11,139):
            with self.subTest(code=code):
                p=self.process();p.wait.return_value=code
                self.assertFalse(stop_owned_process(p,method='sigterm')['passed'])

    def test_window_close_timeout_falls_back_to_sigterm(self):
        p = self.process()
        p.wait.side_effect = [subprocess.TimeoutExpired('owned', 20), 0]
        with mock.patch('uav_nav.sim.request_owned_window_close', return_value={'requested': True}):
            result = stop_owned_process(p, method='window_close_then_sigterm')
        self.assertTrue(result['passed'])
        self.assertTrue(result['window_close']['timeout'])
        self.assertEqual(p.wait.call_args_list, [mock.call(timeout=20), mock.call(timeout=20)])
        p.terminate.assert_called_once_with()
        p.kill.assert_not_called()
