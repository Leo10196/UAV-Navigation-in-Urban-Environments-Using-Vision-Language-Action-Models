"""Lifecycle and preflight tests. All simulator processes in this file are mocks.

Run from the project root with:
    PYTHONPATH=src python -m unittest discover -s tests -v
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from uav_nav import sim


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SimTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="uav-sim-test-")
        self.addCleanup(self.temp.cleanup)
        self.temp_path = Path(self.temp.name)


class RelatedProcessTests(SimTestCase):


    def test_related_process_detection_recognizes_both_runtime_repair_variants(self):
        folder=self.temp_path/'12345';folder.mkdir();(folder/'cmdline').write_bytes(b'CarlaUE4\0')
        for source in sim.SHUTDOWN_REPAIRS:
            for repair in ('-shutdown-fix','-shutdown-fix-camera-detach-fix'):
                for suffix in ('',' (deleted)'):
                    with self.subTest(source=source.name,repair=repair,suffix=suffix), \
                         mock.patch.object(Path,'iterdir',return_value=iter([folder])), \
                         mock.patch.object(sim.os,'readlink',return_value=str(source)+repair+suffix):
                        self.assertEqual(sim.related_processes()[0]['pid'],12345)


    def test_related_process_detection_recognizes_registered_fix_and_deleted_executable(self):
        folder=self.temp_path/'12345';folder.mkdir();(folder/'cmdline').write_bytes(b'CarlaUE4\0')
        for suffix in ('',' (deleted)'):
            with self.subTest(suffix=suffix),mock.patch.object(Path,'iterdir',return_value=iter([folder])), \
                 mock.patch.object(sim.os,'readlink',return_value=str(sim.FIXED_SIMULATOR_BINARY)+suffix):
                found=sim.related_processes()
                self.assertEqual(len(found),1);self.assertEqual(found[0]['pid'],12345)
                self.assertEqual(found[0]['kind'],'simulator')


class OwnedProcessTests(unittest.TestCase):
    def process(self, poll_result):
        process = mock.Mock(spec=subprocess.Popen)
        process.pid = 12345
        process.poll.return_value = poll_result
        process.returncode = poll_result
        return process

    def test_already_exited_process_is_not_signalled(self):
        process = self.process(0)
        result = sim.stop_owned_process(process, timeout_s=20)
        self.assertTrue(result["passed"])
        process.terminate.assert_not_called()
        process.kill.assert_not_called()
        process.send_signal.assert_not_called()

    def test_running_owned_process_is_terminated_and_waited_for(self):
        process = self.process(None)
        process.wait.return_value = -15
        result = sim.stop_owned_process(process, timeout_s=20)
        self.assertTrue(result["passed"])
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=20)
        process.kill.assert_not_called()

    def test_timeout_is_reported_without_escalating_to_kill(self):
        process = self.process(None)
        process.wait.side_effect = subprocess.TimeoutExpired("owned-simulator", 20)
        result = sim.stop_owned_process(process, timeout_s=20)
        self.assertFalse(result["passed"])
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=20)
        process.kill.assert_not_called()


    def test_already_crashed_process_is_not_signalled_and_is_failure(self):
        process = self.process(139)
        result = sim.stop_owned_process(process, timeout_s=20)
        self.assertFalse(result["passed"])
        self.assertEqual(result["returncode"], 139)
        process.terminate.assert_not_called()
        process.kill.assert_not_called()
        process.send_signal.assert_not_called()

    def test_unexpected_exit_after_sigterm_is_failure(self):
        process = self.process(None)
        process.wait.return_value = 139
        result = sim.stop_owned_process(process, timeout_s=20)
        self.assertFalse(result["passed"])
        self.assertEqual(result["returncode"], 139)
        process.terminate.assert_called_once_with()
        process.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
