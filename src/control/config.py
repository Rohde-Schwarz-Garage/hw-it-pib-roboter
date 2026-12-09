"""Load, validate, and update the control service TOML configuration."""

from __future__ import annotations

import os
import re
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from threading import RLock
from types import MappingProxyType

CONFIG_FILES: tuple[str, ...] = (
    "api.toml",
    "hardware.toml",
    "motors.toml",
    "servo_limits.toml",
    "camera.toml",
    "microphone.toml",
    "speech.toml",
    "display.toml",
    "ai.toml",
)
SERVO_NAME_PATTERN: re.Pattern[str] = re.compile(r"^[a-z][a-z0-9_]*$")
TINKERFORGE_UID_PATTERN: re.Pattern[str] = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{1,6}$")
SERVO_BRICKLET_MAX_CHANNEL: int = 9
BUTTON_POSITIONS: frozenset[str] = frozenset({"left", "middle", "right"})
_CONFIG_WRITE_LOCK: RLock = RLock()


class ConfigError(ValueError):
    """Report a missing, malformed, or invalid control configuration."""


@dataclass(frozen=True)
class ServoLimit:
    """Hold one servo's permitted range and configured default position."""

    min_deg: int
    max_deg: int
    default_deg: int


@dataclass(frozen=True)
class AppConfig:
    """Expose validated configuration data to the control service."""

    config_dir: Path
    api: Mapping[str, object]
    hardware: Mapping[str, object]
    motors: Mapping[str, object]
    servo_limits: Mapping[str, ServoLimit]
    servo_names: Mapping[str, str]
    servo_groups: Mapping[str, tuple[str, ...]]
    configured_servo_names: frozenset[str]
    camera: Mapping[str, object]
    microphone: Mapping[str, object]
    speech: Mapping[str, object]
    display: Mapping[str, object]
    ai: Mapping[str, object]


def _config_directory(directory: str | Path | None) -> Path:
    """Resolve the config directory from an argument, environment, or checkout."""
    if directory is not None:
        return Path(directory).expanduser().resolve()
    environment_path = os.environ.get("CONTROL_CONFIG_DIR")
    if environment_path:
        return Path(environment_path).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "config").resolve()


def _read_toml(path: Path) -> dict[str, object]:
    """Read one TOML file and include its path in parser and I/O errors."""
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError as error:
        raise ConfigError(f"Required configuration file is missing: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"Invalid TOML in {path}: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root must be a table: {path}")
    return data


def _table(value: object, label: str) -> dict[str, object]:
    """Return a TOML table or raise a labeled configuration error."""
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a TOML table.")
    return value


def _child_table(parent: dict[str, object], key: str, label: str) -> dict[str, object]:
    """Return a required child table."""
    if key not in parent:
        raise ConfigError(f"Missing required configuration table: {label}.")
    return _table(parent[key], label)


def _string(table: dict[str, object], key: str, label: str, *, allow_empty: bool = False) -> str:
    """Read a string value and optionally allow an empty placeholder."""
    value = table.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ConfigError(f"{label} must be {'a string' if allow_empty else 'a non-empty string'}.")
    return value


def _boolean(table: dict[str, object], key: str, label: str) -> bool:
    """Read a boolean while rejecting integer values."""
    value = table.get(key)
    if type(value) is not bool:
        raise ConfigError(f"{label} must be a boolean.")
    return value


def _integer(table: dict[str, object], key: str, label: str, minimum: int, maximum: int | None = None) -> int:
    """Read an integer within inclusive bounds."""
    value = table.get(key)
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ConfigError(f"{label} must be an integer between {minimum} and {maximum or 'infinity'}.")
    return value


def _number(table: dict[str, object], key: str, label: str, minimum: float = 0.0) -> float:
    """Read a finite numeric value at or above the specified minimum."""
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be a finite number greater than or equal to {minimum}.")
    try:
        number = float(value)
    except OverflowError:
        raise ConfigError(f"{label} must be finite.") from None
    if not isfinite(number) or number < minimum:
        raise ConfigError(f"{label} must be a finite number greater than or equal to {minimum}.")
    return number


def _validate_api(data: dict[str, object]) -> None:
    """Validate server binding and API behavior settings."""
    server = _child_table(data, "server", "api.server")
    _string(server, "host", "api.server.host")
    _integer(server, "port", "api.server.port", 1, 65535)
    _boolean(server, "docs_enabled", "api.server.docs_enabled")
    _boolean(server, "cors_enabled", "api.server.cors_enabled")
    level = _string(server, "log_level", "api.server.log_level").upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError("api.server.log_level must be DEBUG, INFO, WARNING, ERROR, or CRITICAL.")


def _validate_uid(value: object, label: str, *, configured: bool) -> None:
    """Validate an optional Tinkerforge Base58 UID."""
    if not isinstance(value, str):
        raise ConfigError(f"{label} must be a string.")
    if configured and not TINKERFORGE_UID_PATTERN.fullmatch(value):
        raise ConfigError(f"{label} must be a valid Tinkerforge Base58 UID (1-6 characters).")
    if value and not TINKERFORGE_UID_PATTERN.fullmatch(value):
        raise ConfigError(f"{label} is not a valid Tinkerforge Base58 UID.")


def _validate_hardware(data: dict[str, object]) -> dict[str, object]:
    """Validate the Tinkerforge connection, Servo Bricklets, relay, and buttons."""
    connection = _child_table(data, "tinkerforge", "hardware.tinkerforge")
    _string(connection, "host", "hardware.tinkerforge.host")
    _integer(connection, "port", "hardware.tinkerforge.port", 1, 65535)
    controllers = _child_table(data, "servo_controllers", "hardware.servo_controllers")
    for number, raw_controller in controllers.items():
        controller = _table(raw_controller, f"hardware.servo_controllers.{number}")
        _validate_servo_controller(number, controller)
    _validate_relay(_child_table(data, "relay", "hardware.relay"))
    _validate_buttons(_child_table(data, "buttons", "hardware.buttons"))
    return controllers


def _validate_relay(relay: dict[str, object]) -> None:
    """Validate the solid-state relay Bricklet placeholder."""
    relay_configured = _boolean(relay, "configured", "hardware.relay.configured")
    _validate_uid(relay.get("uid"), "hardware.relay.uid", configured=relay_configured)
    _integer(relay, "timeout_ms", "hardware.relay.timeout_ms", 1, 0xFFFFFFFF)
    _integer(relay, "controller_number", "hardware.relay.controller_number", 0)


def _validate_servo_controller(number: str, controller: dict[str, object]) -> None:
    """Validate one Tinkerforge Servo Bricklet definition."""
    label = f"hardware.servo_controllers.{number}"
    if not number.isdigit() or str(int(number)) != number or int(number) < 1:
        raise ConfigError(f"hardware.servo_controllers key {number!r} must be a positive controller number.")
    configured = _boolean(controller, "configured", f"{label}.configured")
    if _string(controller, "kind", f"{label}.kind") != "tinkerforge_bricklet":
        raise ConfigError(f"{label}.kind must be 'tinkerforge_bricklet'.")
    if _string(controller, "device_type", f"{label}.device_type") != "Servo Bricklet":
        raise ConfigError(f"{label}.device_type must be 'Servo Bricklet'.")
    _validate_uid(controller.get("uid"), f"{label}.uid", configured=configured)


def _validate_buttons(buttons: dict[str, object]) -> None:
    """Validate named RGB LED Button Bricklets and reject duplicate UIDs."""
    uids: set[str] = set()
    for name, raw_button in buttons.items():
        uid = _validate_button(name, raw_button)
        if uid and uid in uids:
            raise ConfigError(f"Tinkerforge UID {uid!r} is assigned to multiple buttons.")
        uids.add(uid)


def _validate_button(name: str, raw_button: object) -> str:
    """Validate one named button and return its UID."""
    if not SERVO_NAME_PATTERN.fullmatch(name):
        raise ConfigError(f"Invalid button name in hardware.buttons: {name!r}.")
    label = f"hardware.buttons.{name}"
    button = _table(raw_button, label)
    configured = _boolean(button, "configured", f"{label}.configured")
    uid = _string(button, "uid", f"{label}.uid", allow_empty=True)
    _validate_uid(uid, f"{label}.uid", configured=configured)
    if _string(button, "position", f"{label}.position") not in BUTTON_POSITIONS:
        raise ConfigError(f"{label}.position must be one of {sorted(BUTTON_POSITIONS)}.")
    _integer(button, "controller_number", f"{label}.controller_number", 0)
    return uid


def _validate_servo_limits(data: dict[str, object]) -> dict[str, ServoLimit]:
    """Validate all configured degree ranges and defaults."""
    raw_limits = _child_table(data, "servo_limits", "servo_limits")
    result: dict[str, ServoLimit] = {}
    for name, raw_limit in raw_limits.items():
        result[name] = _validate_one_servo_limit(name, raw_limit)
    if not result:
        raise ConfigError("servo_limits must contain at least one servo.")
    return result


def _validate_one_servo_limit(name: str, raw_limit: object) -> ServoLimit:
    """Validate a single servo name, range, and default value."""
    if not SERVO_NAME_PATTERN.fullmatch(name):
        raise ConfigError(f"Invalid servo name in servo_limits: {name!r}.")
    limit = _table(raw_limit, f"servo_limits.{name}")
    minimum = _integer(limit, "min_deg", f"servo_limits.{name}.min_deg", -180, 180)
    maximum = _integer(limit, "max_deg", f"servo_limits.{name}.max_deg", -180, 180)
    default = _integer(limit, "default_deg", f"servo_limits.{name}.default_deg", -180, 180)
    if minimum > maximum or not minimum <= default <= maximum:
        raise ConfigError(f"servo_limits.{name} must satisfy min_deg <= default_deg <= max_deg.")
    return ServoLimit(minimum, maximum, default)


def _validate_motors(data: dict[str, object], controllers: dict[str, object], limits: dict[str, ServoLimit]) -> None:
    """Validate ROS joint mappings, hardware assignments, groups, and settings."""
    ros = _child_table(data, "ros", "motors.ros")
    _validate_ros_settings(ros)
    mappings = _child_table(data, "motor_mapping", "motors.motor_mapping")
    settings = _child_table(data, "motor_settings", "motors.motor_settings")
    if set(mappings) != set(limits) or set(settings) != set(limits):
        raise ConfigError("motor_mapping, motor_settings, and servo_limits must list the same servo names.")
    _validate_motor_tables(mappings, settings, controllers)
    _validate_groups(_child_table(data, "servo_groups", "motors.servo_groups"), set(mappings))


def _validate_ros_settings(ros: dict[str, object]) -> None:
    """Validate ROS domain and servo feedback/request timing."""
    _integer(ros, "domain_id", "motors.ros.domain_id", 0, 232)
    _number(ros, "servo_timeout_s", "motors.ros.servo_timeout_s", 0.000001)
    _number(ros, "feedback_max_age_s", "motors.ros.feedback_max_age_s", 0.000001)


def _validate_motor_tables(
    mappings: dict[str, object],
    settings: dict[str, object],
    controllers: dict[str, object],
) -> None:
    """Validate each motor's physical mapping and optional driver settings."""
    joints: set[str] = set()
    occupied_channels: set[tuple[int, int]] = set()
    for name, raw_mapping in mappings.items():
        mapping = _table(raw_mapping, f"motors.motor_mapping.{name}")
        _validate_motor_mapping(name, mapping, controllers, joints, occupied_channels)
        _validate_motor_settings(name, _table(settings.get(name), f"motors.motor_settings.{name}"))


def _validate_motor_mapping(
    name: str,
    mapping: dict[str, object],
    controllers: dict[str, object],
    joints: set[str],
    occupied_channels: set[tuple[int, int]],
) -> None:
    """Validate one logical motor's ROS name and optional physical assignment."""
    configured = _boolean(mapping, "configured", f"motors.motor_mapping.{name}.configured")
    joint = _string(mapping, "ros_joint", f"motors.motor_mapping.{name}.ros_joint")
    if joint in joints:
        raise ConfigError(f"ROS joint name {joint!r} is assigned more than once.")
    joints.add(joint)
    controller_number = _integer(mapping, "controller_number", f"motors.motor_mapping.{name}.controller_number", 0)
    channel = _integer(mapping, "channel", f"motors.motor_mapping.{name}.channel", -1, SERVO_BRICKLET_MAX_CHANNEL)
    if configured:
        _validate_controller_assignment(name, controller_number, channel, controllers, occupied_channels)


def _validate_controller_assignment(
    name: str,
    controller_number: int,
    channel: int,
    controllers: dict[str, object],
    occupied_channels: set[tuple[int, int]],
) -> None:
    """Require an active motor to reference a configured Servo Bricklet and a free channel."""
    controller_key = str(controller_number)
    if controller_number < 1 or controller_key not in controllers:
        raise ConfigError(f"motors.motor_mapping.{name} references an unknown servo controller.")
    controller = _table(controllers[controller_key], f"hardware.servo_controllers.{controller_key}")
    if not _boolean(controller, "configured", f"hardware.servo_controllers.{controller_key}.configured"):
        raise ConfigError(f"motors.motor_mapping.{name} references an unconfigured servo controller.")
    _reserve_channel(name, controller_number, channel, occupied_channels)


def _reserve_channel(name: str, controller_number: int, channel: int, occupied_channels: set[tuple[int, int]]) -> None:
    """Reject negative channels and channels already used on the same Servo Bricklet."""
    if channel < 0:
        raise ConfigError(f"motors.motor_mapping.{name}.channel must be non-negative.")
    location = controller_number, channel
    if location in occupied_channels:
        raise ConfigError(f"Servo controller/channel {location} is assigned to multiple motors.")
    occupied_channels.add(location)


def _validate_motor_settings(name: str, settings: dict[str, object]) -> None:
    """Validate configured servo settings while accepting explicit placeholders."""
    label = f"motors.motor_settings.{name}"
    for key in ("rotation_range_min", "rotation_range_max"):
        if key in settings:
            raise ConfigError(f"{label}.{key} is not allowed; set the limit in servo_limits.toml.")
    if not _boolean(settings, "configured", f"{label}.configured"):
        return
    _validate_motor_ranges(settings, label)
    _validate_motor_profile(settings, label)


def _validate_motor_ranges(settings: dict[str, object], label: str) -> None:
    """Validate the pulse-width range; rotation ranges come from servo_limits.toml."""
    pulse_min = _integer(settings, "pulse_width_min", f"{label}.pulse_width_min", 1)
    pulse_max = _integer(settings, "pulse_width_max", f"{label}.pulse_width_max", 1)
    if pulse_min >= pulse_max:
        raise ConfigError(f"{label} pulse widths must be increasing.")


def _validate_motor_profile(settings: dict[str, object], label: str) -> None:
    """Validate remaining driver settings and rotation endpoint convention."""
    for key in ("velocity", "acceleration", "deceleration", "period"):
        _integer(settings, key, f"{label}.{key}", 0)
    _boolean(settings, "turned_on", f"{label}.turned_on")
    _boolean(settings, "visible", f"{label}.visible")
    if _string(settings, "upper_endpoint", f"{label}.upper_endpoint") not in {"min", "max"}:
        raise ConfigError(f"{label}.upper_endpoint must be 'min' or 'max'.")
    for key in ("current_limit", "torque_limit"):
        if key in settings:
            _number(settings, key, f"{label}.{key}")


def _validate_groups(groups: dict[str, object], servo_names: set[str]) -> None:
    """Validate named servo groups and their member references."""
    if set(groups) != {"fingers_left", "fingers_right"}:
        raise ConfigError("motors.servo_groups must define fingers_left and fingers_right.")
    for name, members in groups.items():
        _validate_group_members(name, members, servo_names)


def _validate_group_members(name: str, members: object, servo_names: set[str]) -> None:
    """Validate a group's list of servo references."""
    if not isinstance(members, list) or not members:
        raise ConfigError(f"motors.servo_groups.{name} must be a non-empty array.")
    if any(not isinstance(member, str) or member not in servo_names for member in members):
        raise ConfigError(f"motors.servo_groups.{name} contains an unknown servo.")
    if len(set(members)) != len(members):
        raise ConfigError(f"motors.servo_groups.{name} contains duplicate members.")


def _validate_camera(data: dict[str, object]) -> None:
    """Validate camera resolution, frame rate, and recording paths."""
    camera = _child_table(data, "camera", "camera.camera")
    _validate_camera_resolution(camera)
    _integer(camera, "jpeg_quality", "camera.jpeg_quality", 1, 100)
    _integer(camera, "keyframe_interval", "camera.keyframe_interval", 1, 600)
    _string(camera, "device_id", "camera.device_id", allow_empty=True)
    _validate_camera_paths(camera)


def _validate_camera_resolution(camera: dict[str, object]) -> None:
    """Validate DepthAI image alignment, frame rate, and encoder throughput."""
    width = _integer(camera, "width", "camera.width", 32, 3840)
    height = _integer(camera, "height", "camera.height", 8, 2160)
    fps = _number(camera, "fps", "camera.fps", 1.0)
    if width % 32 or height % 8 or fps > 60 or 2 * width * height * fps > 3840 * 2160 * 30:
        raise ConfigError("Camera resolution or frame rate exceeds DepthAI encoder constraints.")


def _validate_camera_paths(camera: dict[str, object]) -> None:
    """Validate camera timeouts and output paths."""
    _number(camera, "snapshot_timeout_s", "camera.snapshot_timeout_s", 0.000001)
    _number(camera, "usb_restart_timeout_s", "camera.usb_restart_timeout_s", 0.000001)
    _string(camera, "snapshot_directory", "camera.snapshot_directory")
    _string(camera, "recording_directory", "camera.recording_directory")


def _validate_microphone(data: dict[str, object]) -> None:
    """Validate capture, USB, and LED ring configuration."""
    capture = _child_table(data, "capture", "microphone.capture")
    _integer(capture, "sample_rate_hz", "microphone.capture.sample_rate_hz", 1)
    _integer(capture, "channel_count", "microphone.capture.channel_count", 1)
    _integer(capture, "block_size_frames", "microphone.capture.block_size_frames", 1)
    _string(capture, "device_name", "microphone.capture.device_name")
    usb = _child_table(data, "usb", "microphone.usb")
    _string(usb, "device_path", "microphone.usb.device_path")
    _integer(usb, "timeout_ms", "microphone.usb.timeout_ms", 1)
    _validate_leds(_child_table(data, "led", "microphone.led"))


def _validate_leds(led: dict[str, object]) -> None:
    """Validate the microphone LED ring layout and wakeup color."""
    _integer(led, "zero_deg_led_index", "microphone.led.zero_deg_led_index", 0, 11)
    _boolean(led, "clockwise", "microphone.led.clockwise")
    for channel in ("red", "green", "blue"):
        _integer(led, f"wakeup_{channel}", f"microphone.led.wakeup_{channel}", 0, 255)


def _validate_speech(data: dict[str, object]) -> None:
    """Validate optional speech-recognition and text-to-speech configuration."""
    _validate_vosk(_child_table(data, "vosk", "speech.vosk"))
    _validate_wake_word(_child_table(data, "wake_word", "speech.wake_word"))
    _validate_tts(_child_table(data, "tts", "speech.tts"), _child_table(data, "piper", "speech.piper"))
    _validate_speaker(_child_table(data, "speaker", "speech.speaker"))


def _validate_vosk(vosk: dict[str, object]) -> None:
    """Require both local language models when Vosk is enabled."""
    vosk_enabled = _boolean(vosk, "enabled", "speech.vosk.enabled")
    _string(vosk, "english_model_name", "speech.vosk.english_model_name", allow_empty=True)
    _string(vosk, "german_model_name", "speech.vosk.german_model_name", allow_empty=True)
    english_path = _string(vosk, "english_model_path", "speech.vosk.english_model_path", allow_empty=True)
    german_path = _string(vosk, "german_model_path", "speech.vosk.german_model_path", allow_empty=True)
    if vosk_enabled and (not english_path or not german_path):
        raise ConfigError("Both Vosk model paths are required when speech.vosk.enabled is true.")


def _validate_wake_word(wake_word: dict[str, object]) -> None:
    """Require the model path when wake-word detection is enabled."""
    _number(wake_word, "timeout_s", "speech.wake_word.timeout_s", 0.000001)
    if _boolean(wake_word, "enabled", "speech.wake_word.enabled"):
        _string(wake_word, "model_path", "speech.wake_word.model_path")
    else:
        _string(wake_word, "model_path", "speech.wake_word.model_path", allow_empty=True)


def _validate_speaker(speaker: dict[str, object]) -> None:
    """Validate text-to-speech output limits and default volume."""
    _integer(speaker, "default_volume_percent", "speech.speaker.default_volume_percent", 0, 100)
    _number(speaker, "synthesis_timeout_s", "speech.speaker.synthesis_timeout_s", 0.000001)
    _integer(speaker, "max_text_length", "speech.speaker.max_text_length", 1)


def _validate_tts(tts: dict[str, object], piper: dict[str, object]) -> None:
    """Validate the selected speech engine and conditional Piper model path."""
    source = _string(tts, "source", "speech.tts.source")
    if source not in {"espeak-ng", "piper"}:
        raise ConfigError("speech.tts.source must be 'espeak-ng' or 'piper'.")
    language = _string(tts, "language", "speech.tts.language")
    if language not in {"de", "en"}:
        raise ConfigError("speech.tts.language must be 'de' or 'en'.")
    model_directory = _string(piper, "model_directory", "speech.piper.model_directory", allow_empty=True)
    _string(piper, "german_model_name", "speech.piper.german_model_name", allow_empty=True)
    _string(piper, "english_model_name", "speech.piper.english_model_name", allow_empty=True)
    if source == "piper" and not model_directory:
        raise ConfigError("speech.piper.model_directory is required when the TTS source is Piper.")


def _validate_display(data: dict[str, object]) -> None:
    """Validate display executable configuration."""
    display = _child_table(data, "display", "display.display")
    _string(display, "mpv_path", "display.mpv_path")
    _boolean(display, "fullscreen", "display.fullscreen")


def _validate_ai(data: dict[str, object]) -> None:
    """Validate optional AI provider settings without storing credentials."""
    ai = _child_table(data, "ai", "ai.ai")
    if _boolean(ai, "enabled", "ai.enabled"):
        _string(ai, "provider", "ai.provider")
        _string(ai, "base_url", "ai.base_url")
        _string(ai, "model", "ai.model")
    else:
        for key in ("provider", "base_url", "model"):
            _string(ai, key, f"ai.{key}", allow_empty=True)
    _string(ai, "api_key_env", "ai.api_key_env")
    _number(ai, "timeout_s", "ai.timeout_s", 0.000001)


def _freeze(value: object) -> object:
    """Recursively make configuration mappings and arrays read-only."""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _freeze_table(table: dict[str, object]) -> Mapping[str, object]:
    """Return a recursively immutable view of one configuration file."""
    return MappingProxyType({key: _freeze(value) for key, value in table.items()})


def _servo_names(data: dict[str, object]) -> Mapping[str, str]:
    """Build the logical-to-ROS joint mapping from the validated motor tables."""
    mappings = _child_table(data, "motor_mapping", "motors.motor_mapping")
    names: dict[str, str] = {}
    for name, raw_mapping in mappings.items():
        mapping = _table(raw_mapping, f"motors.motor_mapping.{name}")
        joint = mapping.get("ros_joint")
        if not isinstance(joint, str):
            raise ConfigError(f"motors.motor_mapping.{name}.ros_joint must be a string.")
        names[name] = joint
    return MappingProxyType(names)


def _servo_groups(data: dict[str, object]) -> Mapping[str, tuple[str, ...]]:
    """Build immutable servo groups from their validated TOML arrays."""
    groups = _child_table(data, "servo_groups", "motors.servo_groups")
    result: dict[str, tuple[str, ...]] = {}
    for name, members in groups.items():
        if not isinstance(members, list) or any(not isinstance(member, str) for member in members):
            raise ConfigError(f"motors.servo_groups.{name} must be an array of servo names.")
        result[name] = tuple(member for member in members if isinstance(member, str))
    return MappingProxyType(result)


def load_config(directory: str | Path | None = None) -> AppConfig:
    """Load every TOML file, validate cross-file references, and return read-only data."""
    config_dir = _config_directory(directory)
    files = {Path(filename).stem: _read_toml(config_dir / filename) for filename in CONFIG_FILES}
    limits = _validate_files(files)
    return _build_config(config_dir, files, limits)


def _validate_files(files: dict[str, dict[str, object]]) -> dict[str, ServoLimit]:
    """Validate each file and cross-file motor references."""
    _validate_api(files["api"])
    controllers = _validate_hardware(files["hardware"])
    limits = _validate_servo_limits(files["servo_limits"])
    _validate_motors(files["motors"], controllers, limits)
    _validate_camera(files["camera"])
    _validate_microphone(files["microphone"])
    _validate_speech(files["speech"])
    _validate_display(files["display"])
    _validate_ai(files["ai"])
    return limits


def _configured_servo_names(motors: dict[str, object]) -> frozenset[str]:
    """Return logical servo names whose physical servo mappings are enabled."""
    mappings = _child_table(motors, "motor_mapping", "motors.motor_mapping")
    return frozenset(
        name
        for name, raw_mapping in mappings.items()
        if _boolean(_table(raw_mapping, f"motors.motor_mapping.{name}"), "configured", f"motors.motor_mapping.{name}.configured")
    )


def _build_config(config_dir: Path, files: dict[str, dict[str, object]], limits: dict[str, ServoLimit]) -> AppConfig:
    """Create the immutable config API from validated TOML documents."""
    frozen_files = {name: _freeze_table(value) for name, value in files.items()}
    return AppConfig(
        config_dir=config_dir,
        api=frozen_files["api"],
        hardware=frozen_files["hardware"],
        motors=frozen_files["motors"],
        servo_limits=MappingProxyType(limits),
        servo_names=_servo_names(files["motors"]),
        servo_groups=_servo_groups(files["motors"]),
        configured_servo_names=_configured_servo_names(files["motors"]),
        camera=frozen_files["camera"],
        microphone=frozen_files["microphone"],
        speech=frozen_files["speech"],
        display=frozen_files["display"],
        ai=frozen_files["ai"],
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return the process-wide validated configuration instance."""
    return load_config()


def _serialize_servo_limits(limits: Mapping[str, ServoLimit]) -> str:
    """Serialize validated servo limits as deterministic TOML tables."""
    lines: list[str] = []
    for name, limit in sorted(limits.items()):
        if not SERVO_NAME_PATTERN.fullmatch(name):
            raise ConfigError(f"Invalid servo name: {name!r}.")
        lines.extend(
            (
                f"[servo_limits.{name}]",
                f"min_deg = {limit.min_deg}",
                f"max_deg = {limit.max_deg}",
                f"default_deg = {limit.default_deg}",
                "",
            )
        )
    return "\n".join(lines)


def update_servo_limit(
    name: str,
    min_deg: int,
    max_deg: int,
    default_deg: int,
    directory: str | Path | None = None,
) -> ServoLimit:
    """Validate and atomically persist one servo's limits in servo_limits.toml."""
    config_dir = _config_directory(directory)
    path = config_dir / "servo_limits.toml"
    with _CONFIG_WRITE_LOCK:
        limits = _validate_servo_limits(_read_toml(path))
        if name not in limits:
            raise ConfigError(f"Unknown servo name: {name!r}.")
        candidate = _validate_servo_limits(
            {
                "servo_limits": {
                    **{servo_name: vars(limit) for servo_name, limit in limits.items() if servo_name != name},
                    name: {"min_deg": min_deg, "max_deg": max_deg, "default_deg": default_deg},
                }
            }
        )
        _atomic_write(path, _serialize_servo_limits(candidate))
        get_config.cache_clear()
        return candidate[name]


def _atomic_write(path: Path, content: str) -> None:
    """Replace a TOML file atomically using a temporary file in the same directory."""
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / path.name
        with temporary_path.open("w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)
