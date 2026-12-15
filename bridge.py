# trackrl

import json
import os, time
import tempfile
import subprocess

import zmq
from tqdm import tqdm

from paths import *
from track.track_io import Track

DEBUG = False

NUM_TICKS_PER_MONTH = 16384
NUM_TICKS_PER_WEEK = NUM_TICKS_PER_MONTH // 4
TD9_HEADER_LINE_COUNT = 34
TD9_COLOUR_SCHEME_MASK = 0x30

class BridgeStartupError(RuntimeError):
    """OpenRCT2 could not load the park needed for testing."""

class BridgeExecutableError(BridgeStartupError):
    """The configured OpenRCT2 executable could not be launched."""

class TrackTestingError(RuntimeError):
    """A ride did not complete a valid OpenRCT2 test."""

class StalledVehicleError(TrackTestingError):
    """A ride remains unrated and has a stalled vehicle after two months."""

class TrackPlacementError(TrackTestingError):
    """OpenRCT2 rejected a track or its entrance/exit placement."""

def start_bridge(park_path, port, headless, max_attempts=3):
    assert max_attempts > 0
    park_path = str(park_path)
    if '/' not in park_path:
        park_path = PARK_PATH + park_path
    for attempt in tqdm(range(1, max_attempts + 1), desc=f"Starting OpenRCT2 on port {port}", leave=False):
        bridge = Bridge(port=str(port), headless=headless)
        try:
            bridge.bind()
            bridge.start(park_path)
            bridge.send_park(park_path)
            if not bridge.park_loaded:
                raise BridgeStartupError(f"Park was not loaded: {park_path}")
            return bridge
        except Exception as exc:
            bridge.unbind()
            if isinstance(exc, BridgeExecutableError):
                raise
            if attempt == max_attempts:
                raise BridgeStartupError(
                    f"OpenRCT2 startup failed on port {port} after {max_attempts} attempts: {exc}"
                ) from exc
            tqdm.write(f"OpenRCT2 startup attempt {attempt} on port {port} failed: {exc}; restarting")

def _format_command_failure(command: list[str], result: subprocess.CompletedProcess) -> str:
    output = "\n".join(
        text.strip()
        for text in (result.stdout, result.stderr)
        if text and text.strip()
    )
    message = f"{' '.join(command)} failed with exit code {result.returncode}"
    if output:
        message += f":\n{output}"
    return message


def _process_tree_pids(root_pid: int) -> set[int]:
    pids = {int(root_pid)}
    try:
        import psutil
    except ImportError:
        psutil = None

    if psutil is not None:
        try:
            process = psutil.Process(root_pid)
            for child_process in process.children(recursive=True):
                pids.add(int(child_process.pid))
            return pids
        except (OSError, psutil.Error):
            pass

    try:
        result = subprocess.run(
            ["ps", "-axo", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return pids
    if result.returncode != 0:
        return pids

    children_by_parent = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        try:
            pid, parent_pid = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        children_by_parent.setdefault(parent_pid, []).append(pid)

    pending = [int(root_pid)]
    while pending:
        parent_pid = pending.pop()
        for child_pid in children_by_parent.get(parent_pid, []):
            if child_pid not in pids:
                pids.add(child_pid)
                pending.append(child_pid)
    return pids


def _window_area(window: dict) -> int:
    bounds = window.get("kCGWindowBounds") or {}
    width = int(bounds.get("Width") or 0)
    height = int(bounds.get("Height") or 0)
    return width * height

def _window_summary(window: dict) -> str:
    owner = window.get("kCGWindowOwnerName") or "<unknown owner>"
    name = window.get("kCGWindowName") or "<untitled>"
    owner_pid = window.get("kCGWindowOwnerPID")
    window_id = window.get("kCGWindowNumber")
    area = _window_area(window)
    return f"id={window_id} pid={owner_pid} owner={owner!r} title={name!r} area={area}"

def _rct_window_id_for_process(root_pid: int) -> str:
    from Quartz import CGWindowListCopyWindowInfo, kCGNullWindowID, kCGWindowListOptionOnScreenOnly

    target_pids = _process_tree_pids(root_pid)
    windows = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID) or []
    candidates = []
    for window in windows:
        owner_pid = window.get("kCGWindowOwnerPID")
        if owner_pid not in target_pids:
            continue
        if int(window.get("kCGWindowLayer") or 0) != 0:
            continue
        if _window_area(window) <= 0:
            continue
        candidates.append(window)

    if not candidates:
        matching_windows = [
            _window_summary(window)
            for window in windows
            if window.get("kCGWindowOwnerPID") in target_pids
        ]
        openrct2_windows = [
            window
            for window in windows
            if "OpenRCT2" in str(window.get("kCGWindowOwnerName") or "")
            and int(window.get("kCGWindowLayer") or 0) == 0
            and _window_area(window) > 0
        ]
        if len(openrct2_windows) == 1:
            window_id = openrct2_windows[0].get("kCGWindowNumber")
            if window_id is None:
                raise RuntimeError(
                    f"Matched fallback OpenRCT2 window without a window id: "
                    f"{_window_summary(openrct2_windows[0])}"
                )
            return str(window_id)

        detail_parts = []
        if matching_windows:
            detail_parts.append("Windows owned by target process tree:")
            detail_parts.extend(matching_windows[:20])
        if openrct2_windows:
            detail_parts.append("Visible OpenRCT2 windows:")
            detail_parts.extend(_window_summary(window) for window in openrct2_windows[:20])
        if not detail_parts:
            detail_parts.append("<no on-screen OpenRCT2 windows found>")
        detail = "\n".join(detail_parts)
        raise RuntimeError(
            "Could not find an on-screen OpenRCT2 window for "
            f"process tree rooted at pid {root_pid}.\n{detail}"
        )

    candidates.sort(key=_window_area, reverse=True)
    window_id = candidates[0].get("kCGWindowNumber")
    if window_id is None:
        raise RuntimeError(f"Matched OpenRCT2 window without a window id: {_window_summary(candidates[0])}")
    return str(window_id)

def _write_td9_without_colour_schemes(td9_filepath: str) -> str:
    """Write a temporary TD9 with per-piece colour-scheme bits cleared."""
    with open(td9_filepath, "r") as source_file:
        lines = source_file.readlines()

    stripped_lines = []
    in_track_elements = False
    track_elements_done = False
    for index, line in enumerate(lines):
        stripped_line = line.rstrip("\n")
        if stripped_line == "ENT":
            in_track_elements = False
            track_elements_done = True
        elif index >= TD9_HEADER_LINE_COUNT and not track_elements_done:
            in_track_elements = True

        if in_track_elements and "," in stripped_line:
            segment, raw_flags = stripped_line.split(",", 1)
            try:
                flags = int(raw_flags) & ~TD9_COLOUR_SCHEME_MASK
                line = f"{segment},{flags}\n"
            except ValueError:
                pass
        stripped_lines.append(line)

    with tempfile.NamedTemporaryFile(
        mode="w", prefix="trackrl_bridge_no_colors_", suffix=".td9", delete=False
    ) as temp_file:
        temp_file.writelines(stripped_lines)
        return temp_file.name

def _translate_ride_positions(ride_positions, cy: int, cx: int, cz: int) -> list[tuple[int, int, int]]:
    """
    Rotate Python's horizontal coordinates into the imported TD9 frame, then
    anchor the first tile at (cy, cx, cz). Python reserves negated track-block
    offsets, so both horizontal axes are reversed relative to OpenRCT2.
    """
    rp = list(ride_positions)
    if not rp:
        raise ValueError("ride_positions must contain at least one (y, x, z) triplet.")

    # Anchor is always the first tile.
    y0, x0, z0 = map(int, rp[0])
    out = []
    for y, x, z in rp:
        ny = int(cy) - (int(y) - y0)
        nx = int(cx) - (int(x) - x0)
        nz = int(cz) + (int(z) - z0)
        out.append((ny, nx, nz))

    return out

class Bridge:
    def __init__(self, port, headless):
        self.context = None
        self.send_socket = None
        self.rcv_socket = None
        self.rct_process = None
        self.bound = False
        self.park_loaded = False
        self.port = port
        self.headless = headless
        self.test_ride_index = None

    def bind(self):
        self.context = zmq.Context()
        self.send_socket = self.context.socket(zmq.CLIENT)
        self.send_socket.connect("tcp://localhost:" + str(self.port))
    
        self.rcv_socket = self.context.socket(zmq.SERVER)
        self.rcv_socket.bind("tcp://*:" + str(int(self.port)+1))
        
        # Discard an initial message, if any.
        self._receive(100)
        self.bound = True

    def _receive(self, timeout_ms):
        # Some libzmq builds cannot poll a thread-safe SERVER socket.
        self.rcv_socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        try:
            return self.rcv_socket.recv()
        except zmq.Again:
            return None
        
    def unbind(self):
        # Startup can fail before binding or spawning finishes. Stop and reap
        # the process before a retry reuses its ports, and discard queued sends.
        try:
            if self.rct_process is not None:
                if self.rct_process.poll() is None:
                    self.rct_process.kill()
                self.rct_process.wait(timeout=10)
                if self.rct_process.stdout is not None:
                    self.rct_process.stdout.close()
                if self.rct_process.stderr is not None:
                    self.rct_process.stderr.close()
        finally:
            if self.context is not None:
                self.context.destroy(linger=0)
            self.bound = False
            self.park_loaded = False
            self.test_ride_index = None
            self.context = None
            self.send_socket = None
            self.rcv_socket = None
            self.rct_process = None

    def start(self, park_path=None):
        #return
        
        args = [
            RCT_EXECUTABLE,
            park_path if park_path is not None else PARK_PATH + "Leafy Lake (with path).park",
            "--port="+self.port,
        ]
        if self.headless:
            args.append("--headless")
        
        #print(args)

        if DEBUG:
            self.rct_process = subprocess.Popen(["lldb", "-o", "run", args[0], "--", *args[1:]])
        else:
            try:
                self.rct_process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except (FileNotFoundError, PermissionError) as exc:
                raise BridgeExecutableError(
                    f"Cannot launch OpenRCT2 on port {self.port}: {exc}. "
                    "Set TRACKRL_RCT_EXECUTABLE to the absolute path of your executable "
                    "from the bridge-enabled openrct2-pathrl build."
                ) from exc
    
    def get_output(self):
        stdout, stderr = self.rct_process.communicate()

        # Process the output as needed
        print(stdout.decode())
        print(stderr.decode())
    
    def send_park(self, park_path):
        assert self.bound
        self.park_loaded = False
        self.test_ride_index = None
    
        start_time = time.time()
        
        assert '"' not in park_path
        if '/' not in park_path:
            park_path = PARK_PATH + park_path
        message = '{"action": "load_park", "path": "' + park_path + '", "as_scenario": 1}'
        self.send_socket.send_string(message)
    
        result = self._receive(60000)
        if result is None:
            raise BridgeStartupError(f"TIMEOUT on load park after 60 seconds: {park_path}")
        end_time = time.time()

        message = self.send_action("get_starting_map_info")
        if message == b"TIMEOUT":
            raise BridgeStartupError(f"TIMEOUT reading starting map info: {park_path}")
        message = json.loads(message)

        xs, ys = [], []
        for coord in message['positions']:
            xs.append(int(coord['x']))
            ys.append(int(coord['y']))
        min_xs, min_ys, max_xs, max_ys = min(xs), min(ys), max(xs), max(ys)
        self.map_dx, self.map_dy = min_xs, min_ys

        DEFAULT_YX = (6832//32, 6320//32)
        self.scaled_y, self.scaled_x = DEFAULT_YX[0] - self.map_dy, DEFAULT_YX[1] - self.map_dx

        self.park_loaded = True
        self.test_ride_index = None

        return result

    def send_action(self, action, verbose=False, **kwargs):
        #return b'0'
        
        assert self.bound
        start_time = time.time()
        
        d = {
            'action': action,
            **kwargs
        }
        message = str(d).replace("'", '"')
        if DEBUG or verbose:
            print("Sending:", message)

        self.send_socket.send_string(message)

        message = self._receive(60000 if action == 'run_sim' else 20000)
        if message is None:
            print("TIMEOUT on action:", d)
            #input("???")
            return b"TIMEOUT"
        if DEBUG and 'visit_count' not in action and 'get_available_rides' not in action:
            try:
                print("Received:", json.loads(message))
            except json.JSONDecodeError:
                print("Received:", message)
        end_time = time.time()
        #input(">")
        return message
    
    def capture_rct_window_to_file(self, filename):
        assert hasattr(self, "rct_process")
        root_pid = self.rct_process.pid
        if self.rct_process.poll() is not None:
            raise RuntimeError(f"OpenRCT2 process {root_pid} is no longer running")

        filename = os.path.abspath(os.path.expanduser(filename))
        output_dir = os.path.dirname(filename)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        window_id = _rct_window_id_for_process(root_pid)
        capture_command = ["screencapture", f"-l{window_id}", filename]
        capture_result = subprocess.run(
            capture_command,
            capture_output=True,
            text=True,
            check=False,
        )
        if capture_result.returncode != 0:
            raise RuntimeError(_format_command_failure(capture_command, capture_result))
        if not os.path.exists(filename):
            raise RuntimeError(f"screencapture completed without creating {filename}")
    
    def build_td9_track(self, track: Track, open=True, use_colors=False):
        assert self.bound
        assert self.park_loaded
        assert type(track) == Track
        assert hasattr(track, 'td9_filepath')

        entrance = track.entrance.pt
        exit_pos = track.exit.pt
        ride_positions = list(track.coords)
        ride_positions.extend([entrance, exit_pos])
        ride_positions = _translate_ride_positions(ride_positions, cy=self.scaled_y, cx=self.scaled_x, cz=0)

        exit_pos = ride_positions.pop()[:-1]
        entrance = ride_positions.pop()[:-1]

        entrance_dir = track.entrance.direction ^ 2
        exit_dir = track.exit.direction ^ 2
        delta_x, delta_y = track.e_delta
        delta_x, delta_y = -delta_x, -delta_y # invert the delta to match the entrance direction
        entrance = (entrance[0], entrance[1], 0)
        exit_pos = (exit_pos[0], exit_pos[1], 0)

        td9_filepath = track.td9_filepath
        temporary_td9_filepath = None
        if not use_colors:
            temporary_td9_filepath = _write_td9_without_colour_schemes(td9_filepath)
            td9_filepath = temporary_td9_filepath

        result = self.send_action("set_cash", cash=10000000)
        try:
            result = self.send_action("place_ride", verbose=False,
                tracked=1,
                path=td9_filepath,
                x=self.scaled_x+self.map_dx,
                y=self.scaled_y+self.map_dy,
                z=0, #round(entrance_z*1000),
                track_dir=0,
                entrance_x=entrance[1]+self.map_dx,
                entrance_y=entrance[0]+self.map_dy,
                entrance_z=0, #round(entrance_z*1000),
                entrance_dir=entrance_dir,
                exit_x=exit_pos[1]+self.map_dx,
                exit_y=exit_pos[0]+self.map_dy,
                exit_z=0, #round(exit_pos[2]*1000),
                exit_dir=exit_dir,
                start_campaign=0,
                do_not_open=0 if open else 1,
                remove_all=1,
                price=0,
                scroll_to=1,
            )
        finally:
            if temporary_td9_filepath is not None:
                os.unlink(temporary_td9_filepath)
        result = json.loads(result)
        return result
    
    def build_td6_track(self, td6_filepath: str):
        # Note: Entrance/exit will be screwed up.
        assert self.bound
        assert self.park_loaded
        assert type(td6_filepath) == str

        result = self.send_action("set_cash", cash=10000000)
        result = self.send_action("place_ride", verbose=False,
            tracked=1,
            path=td6_filepath,
            x=self.scaled_x + self.map_dx,
            y=self.scaled_y + self.map_dy,
            z=0,
            track_dir=0,
            entrance_x=self.scaled_x + self.map_dx+1,
            entrance_y=self.scaled_y + self.map_dy+1,
            entrance_z=0,
            entrance_dir=0,
            exit_x=self.scaled_x + self.map_dx+2,
            exit_y=self.scaled_y + self.map_dy+1,
            exit_z=0,
            exit_dir=0,
            start_campaign=0,
            do_not_open=0,
            remove_all=1,
            price=0,
            scroll_to=1,
        )
        try:
            result = json.loads(result)
        except Exception as e:
            print(f"Failed to parse result: {result}")
            result = {'err_no': -1, 'err_msg': f"Failed to parse result: {result}"}
        return result

    def _remove_test_ride(self):
        if self.test_ride_index is not None:
            result = json.loads(self.send_action("remove_ride", ride_index=self.test_ride_index))
            assert result['err_no'] == 0, f"Failed to remove previous test ride: {result}"
            self.test_ride_index = None

    def _wait_for_ride_ratings(self, ride_index):
        for month in range(1, 3):
            self.send_action('set_speed', speed=8)
            self.send_action('run_sim', num_ticks=NUM_TICKS_PER_MONTH,
                             show_guest_thoughts=0, collect_rating_debug=1)
            self.send_action('set_speed', speed=1)
            result = json.loads(self.send_action('get_stats_for_ride_index', ride_index=ride_index))
            if str(result['err_no']) != '0':
                raise TrackTestingError(f"Failed to get ride stats: {result}")
            if 'has_stalled_vehicle' not in result:
                raise TrackTestingError("OpenRCT2 is missing has_stalled_vehicle; rebuild the bridge executable")
            if all(result.get(key + '_known') is True for key in ('excitement', 'intensity', 'nausea')):
                return result
            # This flag is a late-return warning, not proof of zero velocity.
            # Allow the second month even if it was already set in month one.
        if result['has_stalled_vehicle']:
            raise StalledVehicleError("Stalled vehicle in testing: no valid ratings after two months")
        raise TrackTestingError("No valid ride ratings after two months")

    def test_td9_track(self, track: Track, use_colors=False) -> None:
        '''Test a TD9 ride for up to two months, accepting only known ratings.'''
        assert self.bound
        assert self.park_loaded
        assert type(track) == Track
        assert hasattr(track, 'td9_filepath')

        # Wait for demolition before querying the next placement.
        self._remove_test_ride()

        result = self.build_td9_track(track, use_colors=use_colors)
        if result['err_no'] != 0:
            raise TrackPlacementError(f"Failed to place ride: {result}")
        ride_index = result['ride_index']
        self.test_ride_index = ride_index
        build_cost = result['build_cost']

        try:
            result = self._wait_for_ride_ratings(ride_index)
        except TrackTestingError:
            self._remove_test_ride()
            raise

        result['build_cost'] = build_cost

        for key, value in result.items():
            if type(value) is str:
                value = float(value)
            setattr(track, key, value)

    def test_td6_track(self, td6_filepath: str, save_to_td9=True, save_path=None) -> dict:
        '''Sends a TD6 track to RCT2, tests it for a month, and returns the ride stats as a dict.'''
        assert self.bound
        assert self.park_loaded
        assert type(td6_filepath) == str

        self._remove_test_ride()
        result = self.build_td6_track(td6_filepath)
        if result['err_no'] != 0:
            print(f"Failed to place ride from {td6_filepath}: {result}")
            return result
        #assert result['err_no'] == 0, f"Failed to place ride: {result}"
        ride_index = result['ride_index']
        self.test_ride_index = ride_index
        build_cost = result['build_cost']

        try:
            result = self._wait_for_ride_ratings(ride_index)
        except TrackTestingError as exc:
            self._remove_test_ride()
            return {'err_no': -1, 'err_msg': f"{type(exc).__name__}: {exc}"}

        result['build_cost'] = build_cost

        if save_to_td9:
            if os.path.exists(f"{RCT_WORKING_DIR}/exportX.td9"):
                os.remove(f"{RCT_WORKING_DIR}/exportX.td9")

            result = self.send_action("save_ride_track_to_td9",
                ride_index=ride_index,
                path="____test.td6"
            )
            try:
                result = json.loads(result)
            except:
                return {'err_no': -1, 'err_msg': f"Failed to save track: {result}"}

            assert result['err_no'] == 0, f"Failed to save ride track to td9: {result}; requested filepath: {td6_filepath+'_.td6'}"
            #EXPORTX_PATH = "/Users/jcampbell/Projects/Research/park_gen/trackrl/exportX.td9"
            #assert os.path.exists(EXPORTX_PATH)

            if save_path is None:
                save_path = td6_filepath.replace('.td6', '.td9')
            #os.rename(EXPORTX_PATH, save_path)
            with open(save_path, 'w') as f:
                f.write(result['track'])

        return result
