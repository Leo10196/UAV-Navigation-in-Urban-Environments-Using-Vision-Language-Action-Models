"""Window-close safety tests: all subprocesses and X11 events are mocked."""

import ctypes
import subprocess
import unittest
from unittest import mock

from uav_nav import sim


class OwnedWindowCloseTests(unittest.TestCase):
    def process(self, states=None):
        process = mock.Mock(spec=subprocess.Popen)
        process.pid = 12345
        if states is None:
            process.poll.return_value = None
        else:
            process.poll.side_effect = states
        return process

    def invoke(self, process, outputs):
        completed = [subprocess.CompletedProcess([], 0, stdout=text, stderr="")
                     for text in outputs]
        with (
            mock.patch.object(sim.subprocess, "run", side_effect=completed) as run,
            mock.patch.object(sim, "_send_close", return_value=True) as send,
        ):
            result = sim.request_owned_window_close(process)
        process.terminate.assert_not_called()
        process.kill.assert_not_called()
        process.send_signal.assert_not_called()
        return result, run, send

    def test_unique_owned_window_sends_one_close_after_pid_recheck(self):
        result, run, send = self.invoke(self.process(), [
            "_NET_CLIENT_LIST(WINDOW): window id # 0x100, 0x200",
            "_NET_WM_PID(CARDINAL) = 999",
            "_NET_WM_PID(CARDINAL) = 12345",
            "_NET_WM_PID(CARDINAL) = 12345",
        ])
        self.assertTrue(result["requested"])
        self.assertEqual(result["window_id"], "0x200")
        send.assert_called_once_with(0x200)
        args = [call.args[0] for call in run.call_args_list]
        self.assertEqual(args, [
            ["/usr/bin/xprop", "-root", "_NET_CLIENT_LIST"],
            ["/usr/bin/xprop", "-id", "0x100", "_NET_WM_PID"],
            ["/usr/bin/xprop", "-id", "0x200", "_NET_WM_PID"],
            ["/usr/bin/xprop", "-id", "0x200", "_NET_WM_PID"],
        ])

    def test_no_owned_window_does_not_send(self):
        result, _, send = self.invoke(self.process(), [
            "_NET_CLIENT_LIST(WINDOW): window id # 0x100",
            "_NET_WM_PID(CARDINAL) = 999",
        ])
        self.assertFalse(result["requested"])
        send.assert_not_called()

    def test_multiple_owned_windows_do_not_send(self):
        result, _, send = self.invoke(self.process(), [
            "_NET_CLIENT_LIST(WINDOW): window id # 0x100, 0x200",
            "_NET_WM_PID(CARDINAL) = 12345",
            "_NET_WM_PID(CARDINAL) = 12345",
        ])
        self.assertFalse(result["requested"])
        self.assertIn("found 2", result["reason"])
        send.assert_not_called()

    def test_already_exited_process_does_not_read_windows_or_send(self):
        result, run, send = self.invoke(self.process([0]), [])
        self.assertFalse(result["requested"])
        run.assert_not_called()
        send.assert_not_called()

    def test_pid_change_during_recheck_prevents_close(self):
        result, _, send = self.invoke(self.process(), [
            "_NET_CLIENT_LIST(WINDOW): window id # 0x100",
            "_NET_WM_PID(CARDINAL) = 12345",
            "_NET_WM_PID(CARDINAL) = 54321",
        ])
        self.assertFalse(result["requested"])
        self.assertIn("ownership changed", result["reason"])
        send.assert_not_called()

    def test_process_exit_during_recheck_prevents_close(self):
        result, _, send = self.invoke(self.process([None, None, 0]), [
            "_NET_CLIENT_LIST(WINDOW): window id # 0x100",
            "_NET_WM_PID(CARDINAL) = 12345",
            "_NET_WM_PID(CARDINAL) = 12345",
        ])
        self.assertFalse(result["requested"])
        send.assert_not_called()

    def test_missing_pid_property_never_matches(self):
        result, _, send = self.invoke(self.process(), [
            "_NET_CLIENT_LIST(WINDOW): window id # 0x100",
            "_NET_WM_PID: not found.",
        ])
        self.assertFalse(result["requested"])
        send.assert_not_called()


class X11EventTests(unittest.TestCase):
    def library(self):
        library = mock.Mock()
        library.XOpenDisplay.return_value = 1
        library.XDefaultRootWindow.return_value = 2
        library.XInternAtom.return_value = 3
        library.XSendEvent.return_value = 1
        return library

    def test_event_has_correct_target_payload_and_mask_and_display_is_closed(self):
        library = self.library()
        observed = {}

        def capture(display, root, propagate, mask, event_pointer):
            event = ctypes.cast(event_pointer, ctypes.POINTER(sim._XEvent)).contents
            observed.update(display=display, root=root, propagate=propagate, mask=mask,
                            event_type=event.xclient.type, window=event.xclient.window,
                            atom=event.xclient.message_type, format=event.xclient.format,
                            data=list(event.xclient.data.l))
            return 1

        library.XSendEvent.side_effect = capture
        with mock.patch.object(sim.ctypes, "CDLL", return_value=library):
            self.assertTrue(sim._send_close(0x456))
        self.assertEqual(observed, {
            "display": 1, "root": 2, "propagate": 0, "mask": (1 << 19) | (1 << 20),
            "event_type": 33, "window": 0x456, "atom": 3, "format": 32,
            "data": [0, 1, 0, 0, 0],
        })
        library.XCloseDisplay.assert_called_once_with(1)
        library.XFlush.assert_called_once_with(1)
        self.assertEqual(ctypes.sizeof(sim._XEvent), 24 * ctypes.sizeof(ctypes.c_long))

    def test_missing_atom_closes_display_without_sending(self):
        library = self.library()
        library.XInternAtom.return_value = 0
        with mock.patch.object(sim.ctypes, "CDLL", return_value=library):
            self.assertFalse(sim._send_close(0x456))
        library.XSendEvent.assert_not_called()
        library.XCloseDisplay.assert_called_once_with(1)

    def test_send_exception_still_closes_display(self):
        library = self.library()
        library.XSendEvent.side_effect = RuntimeError("mock send failure")
        with mock.patch.object(sim.ctypes, "CDLL", return_value=library):
            with self.assertRaises(RuntimeError):
                sim._send_close(0x456)
        library.XCloseDisplay.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
