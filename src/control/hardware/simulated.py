"""In-process robot simulation. No ROS, device drivers, network or media players.

Each SimulatedRobot owns its device state. For example::

    robot = SimulatedRobot()
    robot.button.on_state_changed(lambda pressed: print("pressed:", pressed))
    robot.button.press()
    robot.button.release()
    robot.camera.on()
    photo = robot.camera.snapshot()
    robot.microphone.open()
    audio = robot.microphone.record()
    robot.display.startup()
    robot.display.show_image("face.gif")
    robot.speaker.play("hello.wav")  # Requires an existing audio file.
    head = robot.servos["head_turn"]
    head.set_limits(-45, 45)
    robot.ssr.ensure_off()
    robot.ssr.turn_on(timeout_ms=500)
    head.move(15)

Set ``robot.camera.jpeg`` or ``robot.microphone.wav`` to fixture bytes to
include media alongside the message. The speaker checks that the MP3 or WAV
file exists but does not decode or play it. The display only logs the filename;
only an explicit microphone ``record_to_file`` writes a file.

Button-to-display caveat: Simulated button callbacks run on the caller's thread
and propagate exceptions. The real button runs callbacks on a driver thread
and suppresses callback exceptions. Updating the display directly in a callback
can therefore pass in simulation but fail silently on hardware. Have the
callback enqueue an event and update the display on the thread that started it.

A power loss between poses rejects the next command without changing position:

    >>> now = 0.0
    >>> robot = SimulatedRobot(ssr=SimulatedMotorPowerSwitch(clock=lambda: now))
    >>> wrist = robot.servos["wrist_right"]
    >>> wrist.set_limits(-30, 30)
    >>> robot.ssr.ensure_off()
    [SIM] SSR off
    >>> robot.ssr.turn_on(timeout_ms=500)
    [SIM] SSR on
    >>> now = 0.4
    >>> wrist.move(20)
    [SIM] Servo wrist_right: 20.0 degrees
    >>> now = 0.5
    >>> try:
    ...     wrist.move(-20)
    ... except MotorPowerOffError as error:
    ...     print(error)
    Motor power is off; no servo positions changed
    >>> wrist.get_position()
    20.0
"""

import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import ceil, isfinite
from pathlib import Path
from time import monotonic


@dataclass
class SimulatedButton:
    """RGB button with synchronous, test-driven press and release events."""

    _pressed: bool = field(default=False, init=False)
    _color: tuple[int, int, int] = field(default=(0, 0, 0), init=False)
    _callback: Callable[[bool], None] | None = field(default=None, init=False)

    def on_state_changed(self, callback: Callable[[bool], None]) -> None:
        """Replace the handler for subsequent state changes."""
        self._callback = callback

    def is_pressed(self) -> bool:
        """Return the current input level."""
        return self._pressed

    def press(self) -> None:
        """Hold the button down until release."""
        self._set_pressed(True)

    def release(self) -> None:
        """Release the button."""
        self._set_pressed(False)

    def _set_pressed(self, pressed: bool) -> None:
        if self._pressed != pressed:
            self._pressed = pressed
            if self._callback is not None:
                self._callback(pressed)

    def set_color(self, red: int, green: int, blue: int) -> None:
        """Set the LED's three byte-valued channels."""
        if not all(0 <= channel <= 255 for channel in (red, green, blue)):
            raise ValueError("RGB channels must be between 0 and 255")
        self._color = red, green, blue

    def get_color(self) -> tuple[int, int, int]:
        """Return the stored LED color."""
        return self._color

    def turn_off(self) -> None:
        """Turn the button LED off."""
        self.set_color(0, 0, 0)


@dataclass(frozen=True)
class SimulatedSnapshot:
    """Message-only snapshot unless JPEG fixture data was supplied."""

    message: str
    jpeg: bytes | None = field(repr=False)


@dataclass
class SimulatedCamera:
    """Still camera without a capture device."""

    jpeg: bytes | None = field(default=None, repr=False)
    _on: bool = field(default=False, init=False)

    def on(self) -> None:
        """Enable snapshots."""
        self._on = True

    def off(self) -> None:
        """Disable snapshots."""
        self._on = False

    def is_on(self) -> bool:
        """Return whether snapshots are enabled."""
        return self._on

    def snapshot(self, timeout_s: float = 2.0) -> SimulatedSnapshot:
        """Return a message and optional JPEG immediately."""
        if not self._on:
            raise RuntimeError("Camera is off")
        if timeout_s <= 0:
            raise TimeoutError("Snapshot timed out")
        result = SimulatedSnapshot("[SIM] Photo taken", self.jpeg)
        print(result.message)
        return result


@dataclass(frozen=True)
class SimulatedRecording:
    """Message-only recording unless WAV fixture data was supplied."""

    message: str
    wav: bytes | None = field(repr=False)


@dataclass
class SimulatedMicrophone:
    """Microphone with optional prerecorded WAV bytes and scripted transcription."""

    wav: bytes | None = field(default=None, repr=False)
    transcript: str = "[SIM] Speech recognized"
    _open: bool = field(default=False, init=False)

    def open(self) -> None:
        """Enable recording."""
        self._open = True

    def close(self) -> None:
        """Disable recording."""
        self._open = False

    @property
    def is_open(self) -> bool:
        """Return whether recording is enabled."""
        return self._open

    def record(self) -> SimulatedRecording:
        """Return a simulated capture without writing a file."""
        if not self._open:
            raise RuntimeError("Microphone is closed")
        result = SimulatedRecording("[SIM] Audio recorded", self.wav)
        print(result.message)
        return result

    def record_to_file(self, path: Path, duration_s: float, channels: tuple[int, ...] = (0,)) -> None:
        """Write the fixture verbatim, or generate silent 16 kHz PCM for the requested channels."""
        if not isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Recording duration must be positive and finite")
        if not channels or not all(0 <= channel < 6 for channel in channels):
            raise ValueError("Expected microphone channels between 0 and 5")
        recording = self.record()
        if recording.wav is not None:
            path.write_bytes(recording.wav)
            return
        self._write_silence(path, duration_s, len(channels))

    @staticmethod
    def _write_silence(path: Path, duration_s: float, channel_count: int) -> None:
        with wave.open(str(path), "wb") as stream:
            stream.setparams((channel_count, 2, 16000, 0, "NONE", "not compressed"))
            frames = round(duration_s * 16000)
            while frames:
                chunk = min(frames, 16000)
                stream.writeframesraw(bytes(chunk * 2 * channel_count))
                frames -= chunk

    def transcribe(self, max_duration_s: float, silence_timeout_s: float = 1.0) -> str:
        """Return the scripted text without speech recognition."""
        if min(max_duration_s, silence_timeout_s) <= 0:
            raise ValueError("Recording timeouts must be positive")
        self.record()
        return self.transcript


class SimulatedSpeaker:
    """Console-only speaker; never reads the file or starts a player."""

    def play(self, path: str | Path, priority: int = 0) -> None:
        """Announce an existing MP3 or WAV file without decoding or queueing it."""
        audio_path = Path(path)
        if audio_path.suffix.lower() not in {".mp3", ".wav"}:
            raise ValueError(f"[SIM] Unsupported audio format: {audio_path} (expected MP3 or WAV)")
        if not audio_path.is_file():
            raise FileNotFoundError(f"[SIM] Audio file is missing or not a regular file: {audio_path}")
        print(f"[SIM] {audio_path.name} is playing")

    def say(self, text: str, priority: int = 0) -> None:
        """Print the text instead of synthesizing it."""
        print(f"[SIM] Speaker: {text}")


@dataclass
class SimulatedDisplay:
    """Console-only display; media files need not exist."""

    _started: bool = field(default=False, init=False)

    def startup(self) -> None:
        """Enable the display."""
        self._started = True

    def cleanup(self) -> None:
        """Release the simulated display."""
        self._started = False

    def show_image(self, path: str | Path) -> None:
        """Announce a JPEG, PNG or animated GIF."""
        self._show(Path(path), {".jpg": "JPEG", ".jpeg": "JPEG", ".gif": "GIF", ".png": "PNG"})

    def play_video(self, path: str | Path) -> None:
        """Announce an MP4 without launching a player."""
        self._show(Path(path), {".mp4": "MP4"})

    def _show(self, path: Path, formats: Mapping[str, str]) -> None:
        if not self._started:
            raise RuntimeError("Display is not started")
        kind = formats.get(path.suffix.lower())
        if kind is None:
            raise ValueError(f"Unsupported display format: {path.suffix}")
        print(f"[SIM] Displaying {kind}: {path.name}")


_SIDED_SERVOS = (
    "upper_arm_{}_rotation",
    "elbow_{}",
    "lower_arm_{}_rotation",
    "wrist_{}",
    "shoulder_{}_vertical",
    "shoulder_{}_horizontal",
    "thumb_{}_opposition",
    "thumb_{}_stretch",
    "index_{}",
    "middle_{}",
    "ring_{}",
    "pinky_{}",
)
_SERVO_NAMES = ("head_turn", "head_tilt", *(name.format(side) for side in ("left", "right") for name in _SIDED_SERVOS))
_FINGER_GROUPS = {
    f"fingers_{side}": (f"thumb_{side}_stretch", f"index_{side}", f"middle_{side}", f"ring_{side}", f"pinky_{side}") for side in ("left", "right")
}


def _angle(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError("Expected a finite angle in degrees")
    return float(value)


@dataclass(frozen=True)
class SimulatedServo:
    """Named handle into one simulated controller's state."""

    name: str
    _controller: "SimulatedServoController"

    def move(self, angle_deg: float) -> None:
        """Set the target angle immediately."""
        self._controller.move_many({self.name: angle_deg})

    def get_position(self) -> float:
        """Return the stored angle, initially zero; groups have no single position."""
        if self.name in _FINGER_GROUPS:
            raise ValueError("Cannot read a group position")
        return self._controller._positions[self.name]

    def set_limits(self, min_deg: float, max_deg: float) -> None:
        """Set inclusive limits; group limits may only narrow member ranges."""
        low, high = _angle(min_deg), _angle(max_deg)
        updates = {}
        for name in _FINGER_GROUPS.get(self.name, (self.name,)):
            bounds = self._controller._limits.get(name) if self.name in _FINGER_GROUPS else None
            limits = (max(low, bounds[0]), min(high, bounds[1])) if bounds else (low, high)
            if limits[0] > limits[1]:
                raise ValueError(f"Invalid limits for {name}: {limits}")
            updates[name] = limits
        self._controller._limits.update(updates)

    def get_limits(self) -> tuple[float, float] | None:
        """Return the common limits, or None if any member is unconfigured."""
        members = _FINGER_GROUPS.get(self.name, (self.name,))
        if not all(name in self._controller._limits for name in members):
            return None
        bounds = [self._controller._limits[name] for name in members]
        low, high = max(pair[0] for pair in bounds), min(pair[1] for pair in bounds)
        if low > high:
            raise RuntimeError(f"No common limits for {self.name}")
        return low, high


class MotorPowerOffError(RuntimeError):
    """A simulated move was rejected because motor power was off."""


class SimulatedServoController:
    """Track positions in degrees without importing ROS."""

    def __init__(self, power_is_on: Callable[[], bool]) -> None:
        """Start all named servos at zero degrees, with no configured limits."""
        self._power_is_on = power_is_on
        self._positions = dict.fromkeys(_SERVO_NAMES, 0.0)
        self._limits: dict[str, tuple[float, float]] = {}

    def __getitem__(self, name: str) -> SimulatedServo:
        """Return a handle for a known logical servo or finger group."""
        if name not in self._positions and name not in _FINGER_GROUPS:
            raise KeyError(f"Unknown servo: {name}")
        return SimulatedServo(name, self)

    def move_many(self, targets_deg: Mapping[str, float]) -> None:
        """Validate all targets before changing or printing any positions."""
        updates = self._expand_targets(targets_deg)
        if not self._power_is_on():
            raise MotorPowerOffError("Motor power is off; no servo positions changed")
        self._positions.update(updates)
        for name, value in updates.items():
            print(f"[SIM] Servo {name}: {value} degrees")

    def _expand_targets(self, targets_deg: Mapping[str, float]) -> dict[str, float]:
        if not targets_deg:
            raise ValueError("At least one target is required")
        updates: dict[str, float] = {}
        for name, angle in targets_deg.items():
            for member in _FINGER_GROUPS.get(name, (name,)):
                if member in updates:
                    raise ValueError(f"Overlapping targets for {member}")
                updates[member] = self._target(member, angle)
        return updates

    def _target(self, name: str, angle: float) -> float:
        limits = self[name].get_limits()
        value = _angle(angle)
        if limits is None:
            raise RuntimeError(f"Set limits before moving {name}")
        if not limits[0] <= value <= limits[1]:
            raise ValueError(f"{name}: {value} outside limits {limits}")
        return value


@dataclass
class SimulatedMotorPowerSwitch:
    """Timed SSR state only; no connection to the real motor power supply."""

    clock: Callable[[], float] = monotonic
    _known: bool = field(default=False, init=False)
    _deadline: float | None = field(default=None, init=False)

    def ensure_off(self) -> None:
        """Establish a known OFF state before first use."""
        self.turn_off()
        self._known = True

    def turn_on(self, *, timeout_ms: int) -> None:
        """Enable or renew the simulated output for the given duration."""
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 0xFFFFFFFF:
            raise ValueError("timeout_ms must be an integer between 1 and 4294967295")
        if not self._known:
            raise RuntimeError("Call ensure_off() before turn_on()")
        self._deadline = self.clock() + timeout_ms / 1000
        print("[SIM] SSR on")

    def turn_off(self) -> None:
        """Clear the output and cancel its timeout."""
        self._deadline = None
        print("[SIM] SSR off")

    def get_timer_remaining_ms(self) -> int:
        """Return remaining time, or zero when off or expired."""
        if self._deadline is None:
            return 0
        return max(0, ceil((self._deadline - self.clock()) * 1000))

    def is_on(self) -> bool:
        """Report whether the simulated output is currently enabled."""
        return self.get_timer_remaining_ms() > 0


@dataclass
class SimulatedRobot:
    """Hardware-free devices belonging to one robot, with no shared mutable state."""

    button: SimulatedButton = field(default_factory=SimulatedButton)
    camera: SimulatedCamera = field(default_factory=SimulatedCamera)
    microphone: SimulatedMicrophone = field(default_factory=SimulatedMicrophone)
    speaker: SimulatedSpeaker = field(default_factory=SimulatedSpeaker)
    display: SimulatedDisplay = field(default_factory=SimulatedDisplay)
    ssr: SimulatedMotorPowerSwitch = field(default_factory=SimulatedMotorPowerSwitch)
    servos: SimulatedServoController = field(init=False)

    def __post_init__(self) -> None:
        """Check this robot's relay for every move, including direct servo calls."""
        self.servos = SimulatedServoController(lambda: self.ssr.is_on())
