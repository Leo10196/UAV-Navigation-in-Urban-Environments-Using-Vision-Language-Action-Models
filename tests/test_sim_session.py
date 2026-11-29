"""Mock-only simulator session checks; never start a simulator or flight client."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, call, patch


from uav_nav import sim as E


class SimulatorSessionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings = {
            'SettingsVersion': 1.2,
            'Vehicles': {'SimpleFlight': {
                'VehicleType': 'SimpleFlight', 'AutoCreate': True,
                'X': 10, 'Y': 20, 'Z': 30, 'Yaw': 40, 'Pitch': 0, 'Roll': 0,
                'Cameras': {'0': {'CaptureSettings': [
                    {'ImageType': 0, 'Width': 1280, 'Height': 960}]}}
            }}
        }
        self.source = self.root / 'settings.json'
        self.source.write_text(json.dumps(self.settings))
        self.source_bytes = self.source.read_bytes()
        self.icd = self.root / 'nvidia_icd.json'
        self.icd.write_text('{}')
        for name, value in (
            ('PROJECT_ROOT', self.root), ('SETTINGS_SOURCE', self.source),
            ('VULKAN_ICD', self.icd), ('SIMULATOR_ROOT', self.root),
        ):
            patcher = patch.object(E, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.process = Mock(pid=43210, returncode=0)
        patcher = patch.object(E.subprocess, 'Popen', return_value=self.process)
        self.popen = patcher.start()
        self.addCleanup(patcher.stop)
        for name, result in (
            ('related_processes', []), ('port_bindable', True),
            ('port_listening', True), ('clean_env', {'LD_LIBRARY_PATH': '/fixture'}),
        ):
            patcher = patch.object(E, name, return_value=result)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        self.clients = {'airsim': Mock(), 'carla': Mock()}
        self.carla_client = self.clients['carla'].Client.return_value
        self.carla_client.get_world.return_value.get_map.return_value.name = 'Carla/Maps/Town01'
        patcher = patch.dict(sys.modules, self.clients)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.output = io.StringIO()


    def assert_no_rpc_clients(self):
        self.clients['airsim'].MultirotorClient.assert_not_called()
        self.clients['carla'].Client.assert_not_called()

    def test_installed_maps_only_include_top_level_umaps(self):
        maps = self.root / 'Maps'
        maps.mkdir()
        for name in ('Town01.umap', 'Town03_Opt.umap', 'Town06.xodr',
                     'Town07.bin', 'OpenDriveMap.umap'):
            (maps / name).touch()
        nested = maps / 'Sublevels'
        nested.mkdir()
        (nested / 'Town02.umap').touch()
        (maps / 'Town05.umap').mkdir()
        self.assertEqual(E.installed_maps(maps), ['Town01', 'Town03_Opt'])

    def test_session_settings_copy_resets_spawn_and_binds_onboard_rgb(self):
        original = copy.deepcopy(self.settings)
        settings = E.session_settings(self.settings)
        self.assertEqual(self.settings, original)
        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        vehicle = settings['Vehicles']['SimpleFlight']
        self.assertFalse(set(('X', 'Y', 'Z', 'Yaw', 'Pitch', 'Roll')) & vehicle.keys())
        self.assertEqual(vehicle['Cameras'], original['Vehicles']['SimpleFlight']['Cameras'])
        self.assertEqual(settings['ViewMode'], 'SpringArmChase')
        self.assertEqual(settings['SubWindows'][0], {
            'WindowID': 0, 'ImageType': 0, 'Visible': True,
            'CameraName': '0', 'VehicleName': 'SimpleFlight', 'External': False})
        self.assertTrue(all(not window['Visible'] for window in settings['SubWindows'][1:]))


    def test_binary_is_explicit_existing_repair_and_settings_are_last(self):
        with patch.object(E, 'verified_binary') as verify:
            binary = E.simulator_binary()
        self.assertEqual(binary.name,
                         'CarlaUE4-Linux-Shipping-ground-ray-fix-shutdown-fix-camera-detach-fix')
        verify.assert_called_once_with(binary, E.CAMERA_DETACH_REPAIRS[E.FIXED_SIMULATOR_BINARY])
        settings = self.root / 'airsim_settings.json'
        command = E.launch_command(binary, 'High', (1920, 1080), settings)
        self.assertEqual(command[0], str(binary))
        self.assertEqual(command[-2:], ['--settings', str(settings)])
        self.assertIn('-ResX=1920', command)
        self.assertIn('-quality-level=High', command)

    def test_different_map_selected_through_carla_load_world(self):
        self.carla_client.get_world.return_value.get_map.return_value.name = 'Carla/Maps/Town10HD'
        for map_name in ('Town01', 'Town02', 'Town03', 'Town04', 'Town05', 'Town03_Opt'):
            with self.subTest(map=map_name):
                self.clients['carla'].reset_mock()
                with contextlib.redirect_stdout(self.output):
                    selection = E.select_map(self.carla_client, map_name)
                self.assertEqual(selection, {'startup_map': 'Carla/Maps/Town10HD',
                                             'load_world_called': True})
                self.assertEqual(self.clients['carla'].mock_calls, [
                    call.Client().set_timeout(300.),
                    call.Client().get_world(),
                    call.Client().get_world().get_map(),
                    call.Client().load_world(map_name),
                ])
        self.assertEqual(self.clients['airsim'].mock_calls, [])

    def test_same_map_is_not_reloaded(self):
        selection = E.select_map(self.carla_client, 'Town01')
        self.assertEqual(selection, {'startup_map': 'Carla/Maps/Town01',
                                     'load_world_called': False})
        self.assertEqual(self.clients['carla'].mock_calls, [
            call.Client().set_timeout(300.),
            call.Client().get_world(),
            call.Client().get_world().get_map(),
        ])
        self.assertEqual(self.clients['airsim'].mock_calls, [])

    def test_map_verification_uses_only_read_only_carla_calls(self):
        self.carla_client.get_world.return_value.get_map.return_value.name = '/Game/Carla/Maps/Town03'
        result = E.verify_loaded_map(self.carla_client, 'Town03')
        self.assertEqual(result['requested'], 'Town03')
        self.assertEqual(result['actual'], '/Game/Carla/Maps/Town03')
        self.assertTrue(result['passed'])
        self.assertEqual(self.clients['carla'].mock_calls, [
            call.Client().set_timeout(10.),
            call.Client().get_world(),
            call.Client().get_world().get_map(),
        ])
        self.assertEqual(self.clients['airsim'].mock_calls, [])

    def run_mock_session(self, interrupted=False):
        self.process.poll.side_effect = [None, None] if interrupted else [None, 0]
        args = argparse.Namespace(map='Town01', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}) as stop, \
             patch.object(E.time, 'sleep', side_effect=KeyboardInterrupt if interrupted else None), \
             patch.object(E.signal, 'signal', return_value=signal.SIG_DFL) as signals, \
             contextlib.redirect_stdout(self.output):
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 0)
        stop.assert_called_once_with(self.process, 20, 'window_close_then_sigterm')
        self.assertEqual(signals.call_args_list[0].args, (signal.SIGINT, signal.SIG_IGN))
        self.assertEqual(signals.call_args_list[-1].args, (signal.SIGINT, signal.SIG_DFL))
        self.process.terminate.assert_not_called()
        self.process.kill.assert_not_called()
        self.clients['airsim'].MultirotorClient.assert_not_called()
        self.clients['carla'].Client.assert_called_once_with('127.0.0.1', 2000)
        self.assertEqual(self.carla_client.set_timeout.call_args_list, [call(300.), call(10.)])
        self.assertEqual(self.port_listening.call_args_list, [call(2000), call(41451)])
        self.carla_client.load_world.assert_not_called()
        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        runs = list((self.root / 'outputs/exploration').iterdir())
        self.assertEqual(len(runs), 1)
        result = json.loads((runs[0] / 'result.json').read_text())
        self.assertTrue(result['passed'])
        self.assertTrue(result['map_verification']['passed'])
        self.assertIn('SESSION_READY requested=Town01 actual=Carla/Maps/Town01',
                      self.output.getvalue())
        verification = json.loads((runs[0] / 'map_verification.json').read_text())
        self.assertEqual(verification, result['map_verification'])
        self.assertEqual(verification['startup_map'], 'Carla/Maps/Town01')
        self.assertFalse(verification['load_world_called'])
        written_settings = json.loads((runs[0] / 'airsim_settings.json').read_text())
        self.assertEqual(written_settings, E.session_settings(self.settings))
        command = self.popen.call_args.args[0]
        self.assertEqual(command[-2:], ['--settings', str(runs[0] / 'airsim_settings.json')])
        self.assertNotIn('LD_LIBRARY_PATH', self.popen.call_args.kwargs['env'])
        self.assertEqual(self.popen.call_args.kwargs['env']['VK_ICD_FILENAMES'], str(self.icd))

    def test_normal_window_exit_cleans_only_owned_process(self):
        self.run_mock_session()

    def test_ctrl_c_cleans_only_owned_process(self):
        self.run_mock_session(interrupted=True)

    def test_scene_setup_failure_cleans_owned_simulator_before_ready(self):
        self.process.poll.return_value = None
        args = argparse.Namespace(map='Town01', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}) as stop, \
             contextlib.redirect_stdout(self.output):
            setup = Mock(side_effect=RuntimeError('scene material failed'))
            self.assertEqual(E.run_session(Path('/fixture/binary'), args, setup=setup), 1)
        setup.assert_called_once()
        stop.assert_called_once_with(self.process, 20, 'window_close_then_sigterm')
        self.assertNotIn('SESSION_READY', self.output.getvalue())

    def test_map_selection_and_rebuilt_services_precede_verification_and_ready(self):
        self.process.poll.return_value = 0
        args = argparse.Namespace(map='Town03', quality='High', resolution=(1920, 1080))
        selection = {'startup_map': 'Carla/Maps/Town10HD', 'load_world_called': True}
        verification = {'requested': 'Town03', 'actual': 'Carla/Maps/Town03', 'passed': True}
        calls = Mock()
        with patch.object(E, 'wait_for_services') as wait, \
             patch.object(E, 'select_map', return_value=selection) as select, \
             patch.object(E, 'verify_loaded_map', return_value=verification) as verify, \
             patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}), \
             patch.object(E.signal, 'signal', return_value=signal.SIG_DFL), \
             contextlib.redirect_stdout(self.output):
            calls.attach_mock(wait, 'wait')
            calls.attach_mock(select, 'select')
            calls.attach_mock(verify, 'verify')

            def verify_after_rebuild(client, requested):
                self.assertIs(client, self.carla_client)
                self.assertEqual(requested, 'Town03')
                self.assertEqual(wait.call_count, 2)
                self.assertNotIn('SESSION_READY', self.output.getvalue())
                return verification

            verify.side_effect = verify_after_rebuild
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 0)
        self.assertEqual(calls.mock_calls, [call.wait(self.process), call.select(self.carla_client, 'Town03'),
                                           call.wait(self.process), call.verify(self.carla_client, 'Town03')])
        self.clients['carla'].Client.assert_called_once_with('127.0.0.1', 2000)
        self.assertIn('SESSION_READY requested=Town03 actual=Carla/Maps/Town03',
                      self.output.getvalue())
        run = next((self.root / 'outputs/exploration').iterdir())
        self.assertEqual(json.loads((run / 'map_selection.json').read_text()), selection)
        self.assertEqual(json.loads((run / 'map_verification.json').read_text()),
                         {**selection, **verification})
        self.assertEqual(self.clients['airsim'].mock_calls, [])

    def test_same_client_selects_changed_map_and_verifies_the_result(self):
        self.process.poll.return_value = 0
        before = SimpleNamespace(get_map=lambda: SimpleNamespace(name='Carla/Maps/Town10HD'))
        after = SimpleNamespace(get_map=lambda: SimpleNamespace(name='Carla/Maps/Town03'))
        self.carla_client.get_world.side_effect = [before, after]
        args = argparse.Namespace(map='Town03', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'wait_for_services') as wait, \
             patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}), \
             contextlib.redirect_stdout(self.output):
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 0)
        self.clients['carla'].Client.assert_called_once_with('127.0.0.1', 2000)
        self.carla_client.load_world.assert_called_once_with('Town03')
        self.assertEqual(self.carla_client.set_timeout.call_args_list, [call(300.), call(10.)])
        self.assertEqual(wait.call_args_list, [call(self.process), call(self.process)])
        run = next((self.root / 'outputs/exploration').iterdir())
        self.assertTrue(json.loads((run / 'map_verification.json').read_text())['passed'])

    def test_client_lives_through_owned_shutdown_on_success_and_setup_failure(self):
        for setup_fails in (False, True):
            with self.subTest(setup_fails=setup_fails):
                events, references = [], []

                class Client:
                    def set_timeout(self, value):
                        pass

                    def get_world(self):
                        return SimpleNamespace(get_map=lambda: SimpleNamespace(name='Carla/Maps/Town01'))

                    def __del__(self):
                        events.append('client_released')

                def create_client(host, port):
                    client = Client()
                    references.append(weakref.ref(client))
                    events.append('client_created')
                    return client

                def setup(output):
                    self.assertIsNotNone(references[0]())
                    events.append('setup')
                    if setup_fails:
                        raise RuntimeError('fixture setup failed')

                def stop(*args):
                    self.assertIsNotNone(references[0]())
                    events.append('simulator_stopped')
                    return {'passed': True, 'returncode': 0}

                self.process.poll.return_value = 0
                args = argparse.Namespace(map='Town01', quality='High', resolution=(1920, 1080))
                with patch.object(self.clients['carla'], 'Client', side_effect=create_client) as factory, \
                     patch.object(E, 'wait_for_services') as wait, \
                     patch.object(E, 'stop_owned_process', side_effect=stop), \
                     contextlib.redirect_stdout(self.output):
                    self.assertEqual(E.run_session(Path('/fixture/binary'), args, setup=setup),
                                     1 if setup_fails else 0)
                factory.assert_called_once_with('127.0.0.1', 2000)
                wait.assert_called_once_with(self.process)
                self.assertEqual(events, ['client_created', 'setup', 'simulator_stopped', 'client_released'])
                self.assertIsNone(references[0]())

    def test_wrong_loaded_map_fails_before_ready_and_cleans_owned_process(self):
        self.process.poll.return_value = None
        self.carla_client.get_world.return_value.get_map.return_value.name = 'Carla/Maps/Town10HD'
        args = argparse.Namespace(map='Town03', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}) as stop, \
             patch.object(E.signal, 'signal', return_value=signal.SIG_DFL), \
             contextlib.redirect_stdout(self.output):
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 1)
        stop.assert_called_once_with(self.process, 20, 'window_close_then_sigterm')
        self.assertNotIn('SESSION_READY', self.output.getvalue())
        self.assertIn('请求 Town03，实际 Carla/Maps/Town10HD', self.output.getvalue())
        runs = list((self.root / 'outputs/exploration').iterdir())
        self.assertEqual(len(runs), 1)
        result = json.loads((runs[0] / 'result.json').read_text())
        self.assertFalse(result['passed'])
        self.assertFalse(result['map_verification']['passed'])
        self.assertEqual(result['map_verification']['actual'], 'Carla/Maps/Town10HD')
        self.assertTrue(all(result['ports_released'].values()))
        self.assertEqual(json.loads((runs[0] / 'map_verification.json').read_text()),
                         result['map_verification'])
        self.assertEqual(self.clients['airsim'].mock_calls, [])
        self.process.terminate.assert_not_called()
        self.process.kill.assert_not_called()

    def test_map_query_error_fails_before_ready_and_cleans_owned_process(self):
        self.process.poll.return_value = None
        self.carla_client.get_world.side_effect = RuntimeError('map RPC unavailable')
        args = argparse.Namespace(map='Town03', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}) as stop, \
             patch.object(E.signal, 'signal', return_value=signal.SIG_DFL), \
             contextlib.redirect_stdout(self.output):
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 1)
        stop.assert_called_once_with(self.process, 20, 'window_close_then_sigterm')
        self.assertNotIn('SESSION_READY', self.output.getvalue())
        runs = list((self.root / 'outputs/exploration').iterdir())
        result = json.loads((runs[0] / 'result.json').read_text())
        self.assertFalse(result['passed'])
        self.assertIsNone(result['map_verification'])
        self.assertIn('map RPC unavailable', result['error'])
        self.assertEqual(self.clients['airsim'].mock_calls, [])

    def test_verification_error_keeps_single_client_and_cleans_owned_process(self):
        self.process.poll.return_value = None
        world = SimpleNamespace(get_map=lambda: SimpleNamespace(name='Carla/Maps/Town01'))
        self.carla_client.get_world.side_effect = [world, RuntimeError('verification RPC unavailable')]
        args = argparse.Namespace(map='Town01', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'wait_for_services') as wait, \
             patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}) as stop, \
             contextlib.redirect_stdout(self.output):
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 1)
        self.clients['carla'].Client.assert_called_once_with('127.0.0.1', 2000)
        self.assertEqual(self.carla_client.set_timeout.call_args_list, [call(300.), call(10.)])
        wait.assert_called_once_with(self.process)
        stop.assert_called_once_with(self.process, 20, 'window_close_then_sigterm')
        run = next((self.root / 'outputs/exploration').iterdir())
        self.assertFalse(json.loads((run / 'map_selection.json').read_text())['load_world_called'])
        result = json.loads((run / 'result.json').read_text())
        self.assertIsNone(result['map_verification'])
        self.assertIn('verification RPC unavailable', result['error'])
        self.assertNotIn('SESSION_READY', self.output.getvalue())

    def test_load_world_error_fails_before_ready_and_cleans_owned_process(self):
        self.process.poll.return_value = None
        self.carla_client.load_world.side_effect = RuntimeError('load_world failed')
        args = argparse.Namespace(map='Town03', quality='High', resolution=(1920, 1080))
        with patch.object(E, 'stop_owned_process', return_value={'passed': True, 'returncode': 0}) as stop, \
             patch.object(E.signal, 'signal', return_value=signal.SIG_DFL), \
             patch.object(E, 'verify_loaded_map') as verify, \
             contextlib.redirect_stdout(self.output):
            self.assertEqual(E.run_session(Path('/fixture/binary'), args), 1)
        self.carla_client.load_world.assert_called_once_with('Town03')
        verify.assert_not_called()
        stop.assert_called_once_with(self.process, 20, 'window_close_then_sigterm')
        self.assertNotIn('SESSION_READY', self.output.getvalue())
        run = next((self.root / 'outputs/exploration').iterdir())
        result = json.loads((run / 'result.json').read_text())
        self.assertFalse(result['passed'])
        self.assertIsNone(result['map_verification'])
        self.assertIn('load_world failed', result['error'])
        self.assertEqual(self.clients['airsim'].mock_calls, [])


if __name__ == '__main__':
    unittest.main()
