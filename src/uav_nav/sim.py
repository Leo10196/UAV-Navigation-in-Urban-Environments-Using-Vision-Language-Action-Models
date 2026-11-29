"""The simulator process: the fixed CARLA-Air binary, its map and settings, its ports, and its windows.

A session starts the patched shipping binary on a chosen map, waits for the CARLA and AirSim
services, verifies the loaded map, hands control to the caller, and stops only the processes
it started. Also the small JSON and SHA256 helpers every record uses.
"""
from __future__ import annotations
import argparse
import copy
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import uuid


XPROP = "/usr/bin/xprop"
CLIENT_MESSAGE = 33
SUBSTRUCTURE_NOTIFY_MASK = 1 << 19
SUBSTRUCTURE_REDIRECT_MASK = 1 << 20


class _ClientMessageData(ctypes.Union):
    _fields_ = [("b", ctypes.c_char * 20), ("s", ctypes.c_short * 10),
                ("l", ctypes.c_long * 5)]


class _ClientMessageEvent(ctypes.Structure):
    # Field types and order match /usr/include/X11/Xlib.h.
    _fields_ = [("type", ctypes.c_int), ("serial", ctypes.c_ulong),
                ("send_event", ctypes.c_int), ("display", ctypes.c_void_p),
                ("window", ctypes.c_ulong), ("message_type", ctypes.c_ulong),
                ("format", ctypes.c_int), ("data", _ClientMessageData)]


class _XEvent(ctypes.Union):
    _fields_ = [("type", ctypes.c_int), ("xclient", _ClientMessageEvent),
                ("pad", ctypes.c_long * 24)]


def _xprop(*arguments):
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    result = subprocess.run([XPROP, *arguments], capture_output=True, text=True,
                            timeout=3, env=env)
    if result.returncode != 0:
        raise RuntimeError("xprop could not read the requested property")
    return result.stdout.strip()


def _window_pid(window_id):
    text = _xprop("-id", hex(window_id), "_NET_WM_PID")
    match = re.fullmatch(r"_NET_WM_PID\(CARDINAL\)\s*=\s*([0-9]+)", text)
    return int(match.group(1)) if match else None


def _client_windows():
    text = _xprop("-root", "_NET_CLIENT_LIST")
    match = re.fullmatch(r"_NET_CLIENT_LIST\(WINDOW\): window id #\s*(.*)", text)
    if not match:
        return []
    entries = match.group(1)
    if not entries:
        return []
    tokens = [token.strip() for token in entries.split(",")]
    if not all(re.fullmatch(r"0x[0-9a-fA-F]+", token) for token in tokens):
        raise RuntimeError("Unrecognized X11 client window list")
    return sorted({int(token, 16) for token in tokens if int(token, 16) != 0})


def _send_close(window_id):
    """Send EWMH _NET_CLOSE_WINDOW to the root; never destroy the window."""
    library = ctypes.CDLL("libX11.so.6")
    library.XOpenDisplay.argtypes = [ctypes.c_char_p]
    library.XOpenDisplay.restype = ctypes.c_void_p
    library.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    library.XDefaultRootWindow.restype = ctypes.c_ulong
    library.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    library.XInternAtom.restype = ctypes.c_ulong
    library.XSendEvent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                                   ctypes.c_long, ctypes.POINTER(_XEvent)]
    library.XSendEvent.restype = ctypes.c_int
    library.XFlush.argtypes = [ctypes.c_void_p]
    library.XFlush.restype = ctypes.c_int
    library.XCloseDisplay.argtypes = [ctypes.c_void_p]
    library.XCloseDisplay.restype = ctypes.c_int
    display = library.XOpenDisplay(None)
    if not display:
        return False
    try:
        root = library.XDefaultRootWindow(display)
        # only_if_exists=True avoids creating an atom on unsupported desktops.
        atom = library.XInternAtom(display, b"_NET_CLOSE_WINDOW", 1)
        if not root or not atom:
            return False
        event = _XEvent()
        event.xclient.type = CLIENT_MESSAGE
        event.xclient.send_event = 1
        event.xclient.display = display
        event.xclient.window = window_id
        event.xclient.message_type = atom
        event.xclient.format = 32
        event.xclient.data.l[0] = 0  # CurrentTime
        event.xclient.data.l[1] = 1  # EWMH source: application
        sent = library.XSendEvent(
            display, root, 0,
            SUBSTRUCTURE_REDIRECT_MASK | SUBSTRUCTURE_NOTIFY_MASK,
            ctypes.byref(event),
        )
        library.XFlush(display)
        return bool(sent)
    finally:
        library.XCloseDisplay(display)


def request_owned_window_close(process):
    """Close only an unambiguous live window with this Popen object's exact PID."""
    pid = getattr(process, "pid", None)
    result = {"requested": False, "pid": pid, "window_id": None, "reason": ""}
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        result["reason"] = "No valid owned process PID"
        return result
    try:
        if process.poll() is not None:
            result["reason"] = "Owned process already exited"
            return result
        matches = []
        for window_id in _client_windows():
            try:
                if _window_pid(window_id) == pid:
                    matches.append(window_id)
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                # A window may disappear while reading the client list.
                continue
        if len(matches) != 1:
            result["reason"] = f"Expected one owned window; found {len(matches)}"
            return result
        window_id = matches[0]
        result["window_id"] = hex(window_id)
        if process.poll() is not None:
            result["reason"] = "Owned process exited before close request"
            return result
        if _window_pid(window_id) != pid:
            result["reason"] = "Window ownership changed before close request"
            return result
        if process.poll() is not None:
            result["reason"] = "Owned process exited during window ownership check"
            return result
        result["requested"] = _send_close(window_id)
        result["reason"] = ("EWMH close requested; process exit is not yet verified"
                            if result["requested"] else "X11 did not accept the close request")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result["reason"] = f"Window close unavailable: {type(exc).__name__}: {exc}"
    return result


BINARY_REL = "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
# Where CARLA-Air v0.1.7 is unpacked: CARLA_AIR_ROOT, or ~/CarlaAir-v0.1.7.
CARLA_AIR_ROOT = Path(os.environ.get('CARLA_AIR_ROOT', Path.home()/'CarlaAir-v0.1.7'))
ORIGINAL_SIMULATOR_BINARY = CARLA_AIR_ROOT/BINARY_REL
FIXED_SIMULATOR_BINARY = ORIGINAL_SIMULATOR_BINARY.with_name('CarlaUE4-Linux-Shipping-ground-ray-fix')
SHUTDOWN_REPAIRS = {
    ORIGINAL_SIMULATOR_BINARY: ('c729f155837970f52e6ec149fb1ddb5b74df3246f95fc170ba41c16a94555c90'),
    FIXED_SIMULATOR_BINARY: ('6e2e6443a35c0e30bfa4185a5e9d78cda225762d4cddca459addb3ad3e15244f'),
}
CAMERA_DETACH_REPAIRS = {
    ORIGINAL_SIMULATOR_BINARY: '7c9ac741b55c805fbd9ff7fcc5a0b3c5b048134cdc27b948a4beb8d09599f483',
    FIXED_SIMULATOR_BINARY: '650205b279c61029fb0a6714cc6a6f5cf27d7dd164bc8acb5bf06817c915d4f4',
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def dump_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_binary(path, expected):
    if (path.is_symlink() or path.resolve()!=path or not path.is_file()
            or not os.access(path,os.X_OK) or path.stat().st_nlink!=1):
        raise ValueError('Pinned simulator binaries must be executable, regular nonlinked files: '+str(path))
    if sha256(path)!=expected:
        raise ValueError('Pinned simulator binary SHA256 differs: '+str(path))


def clean_env():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if "LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = ":".join(
            item for item in env["LD_LIBRARY_PATH"].split(":")
            if item and not item.startswith("/opt/ros/"))
    return env


def port_listening(port):
    for address in ("127.0.0.1", "::1"):
        try:
            with socket.create_connection((address, port), timeout=0.2):
                return True
        except OSError:
            pass
    return False


def port_bindable(port):
    # Detect existing bind/listen even before a service accepts connections.
    for family, address in ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                # TIME_WAIT after a closed connection is not a running server.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                sock.bind((address, port))
        except OSError as exc:
            if family == socket.AF_INET6 and exc.errno in (97, 99):
                continue
            return False
    return True


def related_processes():
    found = []
    for folder in Path("/proc").iterdir():
        if not folder.name.isdecimal():
            continue
        try:
            exe = os.readlink(folder / "exe")
            args = (folder / "cmdline").read_bytes().split(b"\0")
            matching_traffic = any(Path(os.fsdecode(arg)).name == "auto_traffic.py" for arg in args if arg)
            simulator_names={Path(BINARY_REL).name,FIXED_SIMULATOR_BINARY.name,
                             *(path.name+'-shutdown-fix' for path in SHUTDOWN_REPAIRS),
                             *(path.name+'-shutdown-fix-camera-detach-fix' for path in CAMERA_DETACH_REPAIRS)}
            if Path(exe.removesuffix(' (deleted)')).name in simulator_names or matching_traffic:
                found.append({"pid": int(folder.name), "executable": exe,
                              "kind": "traffic" if matching_traffic else "simulator"})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def stop_owned_process(process, timeout_s=20, method="sigterm"):
    if process is None:
        return {"passed": True, "reason": "No simulator was created"}
    result = {"pid": process.pid, "signals": [], "passed": False}
    if process.poll() is not None:
        result.update(passed=process.returncode == 0, reason="Owned process already exited", returncode=process.returncode)
        return result
    if method == "window_close_then_sigterm":
        result["window_close"] = request_owned_window_close(process)
        if result["window_close"].get("requested"):
            try:
                result["returncode"] = process.wait(timeout=timeout_s)
                result["passed"] = result["returncode"] == 0
                result["reason"] = "Window close completed" if result["passed"] else "Window close exited with an unexpected status"
                return result
            except subprocess.TimeoutExpired:
                result["window_close"]["timeout"] = True
    try:
        process.terminate()
        result["signals"].append("SIGTERM")
        result["returncode"] = process.wait(timeout=timeout_s)
        # UE4 GracefulTerminationHandler exits with 128+Signal after receiving
        # our SIGTERM. Accept that code only on this explicitly requested path;
        # a window close must still return 0, and SIGSEGV remains a failure.
        result["passed"] = result["returncode"] in (0, -15, 143)
        if result['returncode'] in (-15,143):
            result['reason']='Owned process terminated by requested SIGTERM'
        if not result["passed"]:
            result["reason"] = "Owned process exited with an unexpected status"
    except subprocess.TimeoutExpired:
        result["reason"] = "Owned process did not exit after SIGTERM; no SIGKILL sent"
    except OSError as exc:
        result["reason"] = str(exc)
    return result


SIMULATOR_ROOT = ORIGINAL_SIMULATOR_BINARY.parents[3]
MAP_DIRECTORY = SIMULATOR_ROOT / 'CarlaUE4/Content/Carla/Maps'
SETTINGS_SOURCE = SIMULATOR_ROOT / 'AirSimConfig/settings.json'
VULKAN_ICD = Path('/usr/share/vulkan/icd.d/nvidia_icd.json')
PORTS = (2000, 2001, 2002, 41451)


def installed_maps(directory=MAP_DIRECTORY):
    return sorted(p.stem for p in directory.glob('Town*.umap') if p.is_file())


def resolution(value):
    if not re.fullmatch(r'[1-9][0-9]*x[1-9][0-9]*', value):
        raise argparse.ArgumentTypeError('分辨率格式：1920x1080')
    return tuple(int(part) for part in value.split('x'))


def session_settings(source):
    """Use each map's default spawn; native game-mode input owns flight."""
    settings = copy.deepcopy(source)
    settings.update(SimMode='Multirotor', ApiServerPort=41451,
                    ViewMode='SpringArmChase')
    vehicle = settings['Vehicles']['SimpleFlight']
    for key in ('X', 'Y', 'Z', 'Yaw', 'Pitch', 'Roll'):
        vehicle.pop(key, None)
    settings['SubWindows'] = [
        {'WindowID': index, 'ImageType': image_type, 'Visible': index == 0,
         'CameraName': '0', 'VehicleName': 'SimpleFlight', 'External': False}
        for index, image_type in enumerate((0, 3, 5))
    ]
    return settings


def simulator_binary():
    # The shipping binary with the ground-ray, shutdown and camera-detach repairs.
    binary = FIXED_SIMULATOR_BINARY.with_name(
        FIXED_SIMULATOR_BINARY.name + '-shutdown-fix-camera-detach-fix')
    verified_binary(binary, CAMERA_DETACH_REPAIRS[FIXED_SIMULATOR_BINARY])
    return binary


def launch_command(binary, quality, size, settings_path):
    width, height = size
    # This Shipping build ignores command-line map overrides. Start the package
    # normally, then select the requested world through CARLA before user input.
    return [str(binary), 'CarlaUE4', '-windowed',
            f'-ResX={width}', f'-ResY={height}', '-carla-rpc-port=2000',
            '-quality-level=' + quality, '-TexturePoolSize=2048',
            '-unattended', '-nosound', '-UseVSync', '--settings', str(settings_path)]


def select_map(client, requested):
    client.set_timeout(300.)
    initial = client.get_world().get_map().name
    changed = initial.rsplit('/', 1)[-1] != requested
    if changed:
        print(f'MAP_LOADING from={initial} to={requested}；请等待完成后再操作。', flush=True)
        client.load_world(requested)
    return {'startup_map': initial, 'load_world_called': changed}


def verify_loaded_map(client, requested):
    client.set_timeout(10.)
    actual = client.get_world().get_map().name
    result = {'requested': requested, 'actual': actual,
              'passed': actual.rsplit('/', 1)[-1] == requested,
              'method': 'CARLA get_world().get_map().name; read-only'}
    return result


def wait_for_services(process, timeout_s=300.):
    deadline = time.monotonic() + timeout_s
    while process.poll() is None:
        if port_listening(2000) and port_listening(41451):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError('300秒内服务未就绪；查看 simulator.log')
        time.sleep(.5)
    raise RuntimeError(f'仿真在就绪前退出，返回码 {process.returncode}')


def conflicts():
    processes = related_processes()
    occupied = [port for port in PORTS if not port_bindable(port)]
    if processes or occupied:
        raise RuntimeError('已有仿真/交通实例或端口占用；请先正常关闭：' +
                           json.dumps({'processes': processes, 'ports': occupied}, ensure_ascii=False))


def run_session(binary, args, *, setup=None, output_parent=None,
                purpose='simulator_session', stop_after_s=None,
                output_directory=None, settings_transform=None, model_used=False):
    """Own one simulator on one map; setup(out) runs once it is ready, then the session waits for the window to close."""
    conflicts()
    if output_directory is None:
        parent = output_parent or PROJECT_ROOT / 'outputs/exploration'
        parent.mkdir(parents=True, exist_ok=True)
        out = parent / (args.map + '-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S')
                        + '-' + uuid.uuid4().hex[:8])
        out.mkdir()
    else:
        out = Path(output_directory)
        for name in ('airsim_settings.json', 'launch.json', 'simulator.log', 'result.json'):
            if (out / name).exists():
                raise FileExistsError(out / name)
    settings_path = out / 'airsim_settings.json'
    settings = session_settings(json.loads(SETTINGS_SOURCE.read_text()))
    if settings_transform is not None:
        settings = settings_transform(settings)
    dump_json(settings_path, settings)
    command = launch_command(binary, args.quality, args.resolution, settings_path)
    dump_json(out / 'launch.json', {
        'purpose': purpose, 'map': args.map,
        'command': command, 'binary_sha256': CAMERA_DETACH_REPAIRS[FIXED_SIMULATOR_BINARY],
        'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'AirSim_client_created': setup is not None,
        'CARLA_usage': 'select requested map before user flight, then verify actual map',
        'model_used': model_used, 'automatic_recording': False,
    })
    env = clean_env()
    env.pop('LD_LIBRARY_PATH', None)
    env['VK_ICD_FILENAMES'] = str(VULKAN_ICD)
    process = None
    carla_client = None
    error = None
    shutdown = None
    map_verification = None
    setup_result = None
    try:
        conflicts()
        with (out / 'simulator.log').open('xb') as log:
            process = subprocess.Popen(command, cwd=SIMULATOR_ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            dump_json(out / 'process.json', {'pid': process.pid, 'owned': True})
            print(f'SESSION_START map={args.map} pid={process.pid} log={out / "simulator.log"}', flush=True)
            wait_for_services(process)
            import carla
            carla_client = carla.Client('127.0.0.1', 2000)
            selection = select_map(carla_client, args.map)
            dump_json(out / 'map_selection.json', selection)
            # load_world rebuilds AirSim too; do not reuse pre-switch readiness.
            if selection['load_world_called']:
                wait_for_services(process)
            map_verification = {**selection, **verify_loaded_map(carla_client, args.map)}
            dump_json(out / 'map_verification.json', map_verification)
            if not map_verification['passed']:
                raise RuntimeError('地图加载不符：请求 ' + args.map +
                                   '，实际 ' + map_verification['actual'])
            if setup is not None:
                setup_result = setup(out)
            print(f'SESSION_READY requested={args.map} actual={map_verification["actual"]}', flush=True)
            ready_at = time.monotonic()
            while process.poll() is None:
                if stop_after_s is not None and time.monotonic() - ready_at >= stop_after_s:
                    break
                time.sleep(.5)
    except KeyboardInterrupt:
        print('\n正在关闭本次仿真……', flush=True)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            shutdown = stop_owned_process(process, 20, 'window_close_then_sigterm')
        finally:
            # CARLA owns a world-state stream. Keep it alive throughout the
            # session, and release it only after owned simulator shutdown.
            carla_client = None
            signal.signal(signal.SIGINT, previous)
        released = {str(port): port_bindable(port) for port in PORTS}
        result = {'map': args.map, 'map_verification': map_verification,
                  'purpose': purpose, 'scene_setup': setup_result,
                  'error': error, 'shutdown': shutdown,
                  'ports_released': released,
                  'passed': bool(error is None and map_verification and map_verification['passed']
                                 and shutdown['passed'] and all(released.values()))}
        dump_json(out / 'result.json', result)
        print('SESSION_RESULT ' + json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['passed'] else 1
