"""Control the pib's OAK-D Lite colour camera as a plain Python library.

The OAK-D Lite is connected to the Raspberry Pi with one USB 3 cable and is driven
with DepthAI v3. Only the colour sensor (CAM_A) is used. No neural network, model
file or network access is involved, so the module works offline.

Example:
    View without saving, then save a snapshot and record a short clip::

        with Camera() as camera:
            jpeg = camera.snapshot().jpeg  # in memory only, nothing is saved
            camera.set_path("/home/pib/media")
            camera.snapshot().save()  # photo1.jpg, photo2.jpg, ...
            camera.recording_start()  # vid1.h264, vid2.h264, ...
            ...
            video = camera.recording_end()

Hardware:
    The device is exclusive. While another process, for example the ``ros-camera``
    container, holds it, ``on()`` raises ``CameraUnavailableError``.
    Switching on or off takes about 2-4 s, longer while the device is faulting.
    Shutdown stops the pipeline and waits for its host workers before returning.
    Enable DEBUG logging for this module to trace shutdown on a slow USB connection.
    Changing a setting while the camera is on restarts the pipeline and retries
    briefly if the USB camera is not yet available. Settings cannot be changed during a recording. If the camera
    cannot restart with new settings, the previous settings are restored.
    The defaults (720p, 30 fps, JPEG quality 80) are chosen for continuous
    operation: they keep the ISP and both on-device encoders well below their
    limits, so the chip stays cool. The JPEG and H.264 encoders both encode every
    frame and share one throughput budget, so settings that would exceed it are
    rejected. Higher values produce more heat; watch ``get_chip_temperature_c()``
    when raising them. Switch the camera off when it is not needed.

Errors:
    If the USB connection is lost while the camera is on, the state becomes
    ``CameraState.FAULT`` and device commands raise ``CameraFaultError``; DepthAI's
    own reconnect attempts are disabled so this happens at once. Call ``on()`` to
    reconnect or ``off()`` to release the device. Changing a setting while faulted
    releases the device and leaves the camera off. A recording that stops because
    of a lost camera, a full disk or any other error is never lost silently: the
    next ``recording_end()`` or ``recording_start()`` raises ``RecordingError``,
    and ``get_recording_error()`` shows it without clearing it. Files are written
    without holding a lock, so stalled storage never blocks other commands, and
    ``off()`` releases the device without waiting for the disk.

Recordings:
    Recordings are raw H.264 streams (``vid<N>.h264``) that start at the first keyframe
    captured after ``recording_start()``; if the encoder does not repeat the stream
    headers (SPS/PPS) at that keyframe, they are added so the file plays on its own.
    Convert a file offline with ``ffmpeg -framerate <fps> -i vid1.h264 -c copy vid1.mp4``,
    using the frame rate the video was recorded with (``get_fps()``).
    A recording that ends before its first keyframe raises ``RecordingError`` and its
    empty file is removed.
    Photos and videos are numbered from the highest existing number in the save
    path, so numbering continues across restarts. There is no default save path;
    saving without one raises ``UnknownPathError``.
    If the host cannot keep up, for example because the SD card stalls, frames are
    dropped; the recording then skips ahead to the next keyframe so the video stays
    decodable, and ``get_dropped_frames()`` reports the frames missing from the file.
    Frames still queued when ``recording_end()`` is called are dropped.

Privacy:
    The camera is off until ``on()`` is called, and ``off()`` releases the USB device.
    Nothing is written to disk except an explicitly started recording or an
    explicitly saved snapshot; existing files are never overwritten, and new files
    are readable by their owner only.
    This module opens no network connections and offers no streaming. Importing it
    restricts DepthAI to USB cameras (network cameras are never searched for or
    opened) and disables DepthAI's telemetry, crash-dump files, crash-dump upload
    and pipeline analytics, which DepthAI would otherwise write to ``.cache/depthai``
    and send to Luxonis. Import this module before anything else imports depthai;
    otherwise a warning is logged because the settings may not take effect.
    Image data is never logged; ``repr()`` of a ``Snapshot`` omits the image.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, sleep
from types import TracebackType
from typing import Any, BinaryIO

_LOGGER: logging.Logger = logging.getLogger(__name__)

if "depthai" in sys.modules:
    _LOGGER.warning("depthai was imported before %s; its privacy settings may not take effect", __name__)

# DepthAI reads these when it connects, crashes or starts a pipeline, so they must be set before it is used.
os.environ["DEPTHAI_PROTOCOL"] = "usb"  # never search for or connect to network cameras
os.environ["DEPTHAI_TELEMETRY"] = "0"  # newer 3.x releases send telemetry unless this is set
os.environ["DEPTHAI_CRASHDUMP"] = "0"
os.environ["DEPTHAI_DISABLE_CRASHDUMP_COLLECTION"] = "1"
os.environ["DEPTHAI_DISABLE_FEEDBACK"] = "1"
os.environ.pop("DEPTHAI_ENABLE_ANALYTICS_COLLECTION", None)

import depthai as dai  # noqa: E402

DEFAULT_WIDTH: int = 1280
DEFAULT_HEIGHT: int = 720
DEFAULT_FPS: float = 30.0
DEFAULT_JPEG_QUALITY: int = 80
DEFAULT_KEYFRAME_INTERVAL: int = 30  # one keyframe per second at DEFAULT_FPS
WIDTH_ALIGNMENT: int = 32  # RVC2 video encoder hardware constraint
HEIGHT_ALIGNMENT: int = 8  # RVC2 video encoder hardware constraint
MAX_WIDTH: int = 3840
MAX_HEIGHT: int = 2160
MAX_ENCODER_PIXELS_PER_S: int = 3840 * 2160 * 30  # RVC2 encoder throughput (4K at 30 fps), shared by all encoders
MIN_FPS: float = 1.0
MAX_FPS: float = 60.0
MIN_JPEG_QUALITY: int = 1
MAX_JPEG_QUALITY: int = 100
MAX_KEYFRAME_INTERVAL: int = 600
SNAPSHOT_TIMEOUT_S: float = 2.0
POLL_INTERVAL_S: float = 0.005
JOIN_TIMEOUT_S: float = 2.0
USB_RESTART_TIMEOUT_S: float = 5.0
USB_RESTART_POLL_S: float = 0.25
RECORDING_QUEUE_SIZE: int = 60
PRIVATE_FILE_MODE: int = 0o600
PHOTO_PREFIX: str = "photo"
PHOTO_SUFFIX: str = ".jpg"
VIDEO_PREFIX: str = "vid"
VIDEO_SUFFIX: str = ".h264"
ENCODED_STREAMS: int = 2  # MJPEG and H.264 encode every frame and share the encoder budget
H264_SPS: int = 7
H264_PPS: int = 8

# A closed queue raises QueueException, which derives from Exception rather than RuntimeError (depthai-core v3.6.1).
_DEVICE_ERRORS: tuple[type[Exception], ...] = (RuntimeError, dai.MessageQueue.QueueException)


class CameraError(RuntimeError):
    """The camera failed or reported an error."""


class CameraUnavailableError(CameraError):
    """No camera was found, or another process holds it."""


class CameraFaultError(CameraError):
    """The camera stopped working while on, for example because the USB connection was lost."""


class CameraStateError(CameraError):
    """The command is not allowed in the current camera state."""


class SnapshotTimeoutError(CameraError, TimeoutError):
    """No new frame arrived in time."""


class UnknownPathError(CameraError):
    """A photo or video should be saved, but no save path was set."""


class RecordingError(CameraError):
    """A recording stopped early or its file could not be completed; the file holds the frames written before."""


class CameraState(Enum):
    """Operating state of the camera."""

    OFF = "off"
    ON = "on"
    RECORDING = "recording"
    FAULT = "fault"


def _check_range(name: str, value: float, low: float, high: float) -> None:
    """Raise ``ValueError`` if ``value`` lies outside ``low`` to ``high``."""
    if not low <= value <= high:
        msg = f"{name} must be between {low} and {high}, got {value}"
        raise ValueError(msg)


def _check_multiple(name: str, value: int, multiple: int) -> None:
    """Raise ``ValueError`` if ``value`` is not a multiple of ``multiple``."""
    if value % multiple:
        msg = f"{name} must be a multiple of {multiple} for the video encoder, got {value}"
        raise ValueError(msg)


def _check_encoder_load(width: int, height: int, fps: float) -> None:
    """Raise ``ValueError`` if both encoders together exceed the shared encoder throughput."""
    load = ENCODED_STREAMS * width * height * fps
    if load > MAX_ENCODER_PIXELS_PER_S:
        msg = (
            f"{width}x{height} at {fps} fps needs {load:.0f} pixels per second for the JPEG and H.264 encoders, "
            f"more than the shared limit of {MAX_ENCODER_PIXELS_PER_S}"
        )
        raise ValueError(msg)


@dataclass(frozen=True)
class CameraConfig:
    """Settings applied when the camera is switched on.

    Attributes:
        width: Frame width in pixels; a multiple of ``WIDTH_ALIGNMENT``.
        height: Frame height in pixels; a multiple of ``HEIGHT_ALIGNMENT``.
        fps: Frame rate in frames per second.
        jpeg_quality: Snapshot JPEG quality from 1 to 100.
        keyframe_interval: Frames between H.264 keyframes; sets the delay until a recording starts.
        device_id: DepthAI device ID; ``None`` selects the first camera found.
    """

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    fps: float = DEFAULT_FPS
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    keyframe_interval: int = DEFAULT_KEYFRAME_INTERVAL
    device_id: str | None = None

    def __post_init__(self) -> None:
        """Validate all settings before any hardware is touched.

        Raises:
            ValueError: If a setting is out of range, misaligned or too demanding for the encoder.
        """
        _check_range("width", self.width, WIDTH_ALIGNMENT, MAX_WIDTH)
        _check_range("height", self.height, HEIGHT_ALIGNMENT, MAX_HEIGHT)
        _check_multiple("width", self.width, WIDTH_ALIGNMENT)
        _check_multiple("height", self.height, HEIGHT_ALIGNMENT)
        _check_range("fps", self.fps, MIN_FPS, MAX_FPS)
        _check_encoder_load(self.width, self.height, self.fps)
        _check_range("jpeg_quality", self.jpeg_quality, MIN_JPEG_QUALITY, MAX_JPEG_QUALITY)
        _check_range("keyframe_interval", self.keyframe_interval, 1, MAX_KEYFRAME_INTERVAL)


@dataclass(frozen=True)
class Snapshot:
    """One JPEG still image, held in memory only.

    Attributes:
        jpeg: Encoded JPEG data; excluded from ``repr()`` so it never ends up in logs.
        width: Image width in pixels.
        height: Image height in pixels.
        sequence_number: Frame counter assigned by the device.
        received_at: Local time the image reached the host.
        directory: Save path of the camera when the image was taken, or ``None`` if none was set.
    """

    jpeg: bytes = field(repr=False)
    width: int
    height: int
    sequence_number: int
    received_at: datetime
    directory: Path | None

    def save(self) -> Path:
        """Write the image as the next free ``photo<N>.jpg`` in ``directory``.

        The directory is the one set for snapshots when the image was taken.
        Numbering continues from the highest existing ``photo<N>.jpg``; existing files are never
        overwritten. If writing fails, the incomplete file is removed.

        Returns:
            The path that was written.

        Raises:
            UnknownPathError: If no save path was set when the image was taken.
            OSError: If the directory cannot be created or the file cannot be written, for example because the disk is full.
        """
        path, file = _open_numbered_file(self.directory, PHOTO_PREFIX, PHOTO_SUFFIX)
        try:
            with file:
                file.write(self.jpeg)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path


@dataclass
class _Session:
    """Resources that exist only while the camera is on."""

    device: dai.Device
    pipeline: dai.Pipeline
    jpeg_queue: dai.MessageQueue
    h264_queue: dai.MessageQueue
    stop_event: Event = field(default_factory=Event)
    drain_thread: Thread | None = None
    fault: BaseException | None = None
    h264_headers: bytes = b""


@dataclass
class _Recording:
    """An open recording file and its progress."""

    path: Path
    file: BinaryIO
    started_at: datetime
    capture_cutoff: timedelta
    has_keyframe: bool = False
    frames: int = 0
    dropped_frames: int = 0
    last_sequence_number: int | None = None


def _find_usb_device(device_id: str | None) -> dai.DeviceInfo:
    """Return the requested or the first camera connected over USB; network cameras are never selected."""
    usb_devices = [info for info in dai.Device.getAllAvailableDevices() if info.protocol == dai.XLinkProtocol.X_LINK_USB_VSC]
    matches = [info for info in usb_devices if device_id in (None, info.getDeviceId())]
    if not matches:
        wanted = "USB camera" if device_id is None else f"USB camera {device_id}"
        msg = f"Found no {wanted}; it may be unplugged or in use by another process"
        raise CameraUnavailableError(msg)
    return matches[0]


def _open_device(device_id: str | None) -> dai.Device:
    """Connect to the requested or the first available USB camera."""
    try:
        return dai.Device(_find_usb_device(device_id))
    except CameraError:
        raise
    except RuntimeError as error:
        msg = f"Camera not found or in use by another process: {error}"
        raise CameraUnavailableError(msg) from error


def _build_pipeline(device: dai.Device, config: CameraConfig) -> _Session:
    """Create and start one colour stream feeding a JPEG and an H.264 encoder."""
    device.setMaxReconnectionAttempts(0)  # a lost camera must fault at once, not hide behind reconnect attempts
    pipeline = dai.Pipeline(device)
    camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    frames = camera.requestOutput((config.width, config.height), type=dai.ImgFrame.Type.NV12, fps=config.fps)
    jpeg = pipeline.create(dai.node.VideoEncoder).build(frames, frameRate=config.fps, profile=dai.VideoEncoderProperties.Profile.MJPEG)
    jpeg.setQuality(config.jpeg_quality)
    h264 = pipeline.create(dai.node.VideoEncoder).build(frames, frameRate=config.fps, profile=dai.VideoEncoderProperties.Profile.H264_MAIN)
    h264.setKeyframeFrequency(config.keyframe_interval)
    jpeg_queue = jpeg.out.createOutputQueue(maxSize=1, blocking=False)
    h264_queue = h264.out.createOutputQueue(maxSize=RECORDING_QUEUE_SIZE, blocking=False)
    pipeline.start()
    return _Session(device, pipeline, jpeg_queue, h264_queue)


def _release_device(device: dai.Device) -> None:
    """Close the USB device; report SDK errors without masking an earlier failure."""
    _LOGGER.debug("Closing camera USB device")
    try:
        device.close()
    except _DEVICE_ERRORS as error:
        _LOGGER.warning("Camera USB close reported an error: %s", error)
    else:
        _LOGGER.debug("Camera USB close returned")


def _open_session(config: CameraConfig) -> _Session:
    """Connect to the device and start the pipeline; the device is released on any failure."""
    device = _open_device(config.device_id)
    try:
        return _build_pipeline(device, config)
    except BaseException as error:
        _release_device(device)
        if isinstance(error, RuntimeError):
            msg = f"Failed to start the camera pipeline: {error}"
            raise CameraError(msg) from error
        raise


def _close_session(session: _Session) -> None:
    """Stop and join DepthAI's host workers before the pipeline object is destroyed."""
    try:
        _LOGGER.debug("Stopping camera pipeline")
        session.pipeline.stop()
        # The Python wait() binding releases the GIL; don't defer this join to the native destructor.
        _LOGGER.debug("Camera pipeline stop returned; waiting for host workers")
        session.pipeline.wait()
        _LOGGER.debug("Camera pipeline workers finished")
    except _DEVICE_ERRORS as error:
        _LOGGER.warning("Camera pipeline shutdown reported an error: %s", error)
    finally:
        _release_device(session.device)


def _wait_for_packet(queue: dai.MessageQueue, timeout_s: float) -> dai.EncodedFrame:
    """Return the next packet captured after this call, or raise after ``timeout_s``.

    Packets captured earlier, including ones still in flight over USB, are discarded.
    """
    cutoff = dai.Clock.now()
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        packet = queue.tryGet()
        if packet is not None and packet.getTimestamp() >= cutoff:
            return packet
        if packet is None:
            sleep(POLL_INTERVAL_S)
    msg = f"No new frame within {timeout_s} s"
    raise SnapshotTimeoutError(msg)


def _next_number(directory: Path, prefix: str, suffix: str) -> int:
    """Return one more than the highest ``<prefix><N><suffix>`` number in ``directory``."""
    pattern = re.compile(rf"{re.escape(prefix)}(\d+){re.escape(suffix)}")
    numbers = [int(match.group(1)) for entry in directory.iterdir() if (match := pattern.fullmatch(entry.name))]
    return max(numbers, default=0) + 1


def _ensure_directory(directory: Path) -> Path:
    """Return ``directory``, creating it and any missing parents first."""
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _optional_directory(path: str | Path | None) -> Path | None:
    """Return ``None`` for no path, otherwise the path as an absolute directory, created if missing."""
    return None if path is None else _ensure_directory(Path(path).absolute())


def _positive_timeout(name: str, value: float) -> float:
    """Return a positive finite timeout."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number.")
    try:
        timeout = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a positive finite number.") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return timeout


def _camera_directories(
    path: str | Path | None,
    snapshot_directory: str | Path | None,
    recording_directory: str | Path | None,
) -> tuple[Path | None, Path | None]:
    """Resolve separate output directories and the legacy shared-path argument."""
    if path is not None:
        if snapshot_directory is not None or recording_directory is not None:
            raise ValueError("path cannot be combined with separate snapshot or recording directories.")
        snapshot_directory = recording_directory = path
    return _optional_directory(snapshot_directory), _optional_directory(recording_directory)


def _create_private_file(path: Path) -> BinaryIO:
    """Create a new file readable and writable by its owner only; fail if it exists."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    return os.fdopen(os.open(path, flags, PRIVATE_FILE_MODE), "wb")


def _open_numbered_file(directory: Path | None, prefix: str, suffix: str) -> tuple[Path, BinaryIO]:
    """Create the next free ``<prefix><N><suffix>`` file without overwriting, recreating a removed directory."""
    if directory is None:
        msg = "No save path set; call Camera.set_path() before saving"
        raise UnknownPathError(msg)
    number = _next_number(_ensure_directory(directory), prefix, suffix)
    while True:
        path = directory / f"{prefix}{number}{suffix}"
        try:
            return path, _create_private_file(path)
        except FileExistsError:
            number += 1


def _recording_failure(recording: _Recording, cause: BaseException) -> RecordingError:
    """Describe why ``recording`` stopped, keeping ``cause`` as the underlying error."""
    msg = f"Recording {recording.path} stopped after {recording.frames} frames: {cause}"
    failure = RecordingError(msg)
    failure.__cause__ = cause
    return failure


def _close_recording_file(recording: _Recording) -> None:
    """Close a detached recording file and report dropped frames.

    Raises:
        RecordingError: If the file cannot be completed, for example because the disk is full.
    """
    try:
        recording.file.close()
    except OSError as error:
        raise _recording_failure(recording, error) from error
    if recording.dropped_frames:
        _LOGGER.warning("Recording %s is missing %d dropped frames", recording.path, recording.dropped_frames)


def _join_drain_thread(session: _Session) -> None:
    """Wait a bounded time for the recorder thread of a stopping ``session``."""
    if session.drain_thread is not None:
        session.drain_thread.join(JOIN_TIMEOUT_S)


def _remove_if_empty(path: Path) -> bool:
    """Delete ``path`` if it holds no data and return whether it was deleted."""
    with suppress(OSError):
        if path.stat().st_size == 0:
            path.unlink()
            return True
    return False


def _discard_failed(recording: _Recording | None) -> None:
    """Close the file of a failed, detached recording and delete it if nothing was written."""
    if recording is None:
        return
    with suppress(OSError, ValueError):
        recording.file.close()
    _remove_if_empty(recording.path)


def _finalize_recording(recording: _Recording) -> Path:
    """Close a detached recording and make sure it holds video.

    Raises:
        RecordingError: If the file cannot be completed, or if no keyframe arrived before the end;
            an empty file is removed.
    """
    _close_recording_file(recording)
    if _remove_if_empty(recording.path):
        msg = f"Recording {recording.path} ended before the first keyframe; nothing was recorded and the empty file was removed"
        raise RecordingError(msg)
    return recording.path


def _parameter_sets(data: bytes) -> bytes:
    """Return the SPS and PPS units of an H.264 Annex B packet, each with a 4-byte start code."""
    units = re.split(rb"(?=\x00\x00\x01)", data)
    # Trailing zero bytes belong to the next 4-byte start code and are not part of the unit.
    return b"".join(b"\x00" + unit.rstrip(b"\x00") for unit in units if len(unit) > 3 and unit[3] & 0x1F in (H264_SPS, H264_PPS))


def _remember_headers(session: _Session, packet: dai.EncodedFrame) -> bytes | None:
    """For a keyframe, store its SPS/PPS headers in ``session`` and return its data; otherwise return ``None``."""
    if packet.getFrameType() != dai.EncodedFrame.FrameType.I:
        return None
    data = packet.getData().tobytes()
    headers = _parameter_sets(data)
    if headers:
        session.h264_headers = headers
    return data


def _with_headers(session: _Session, recording: _Recording, payload: bytes) -> bytes:
    """Prefix the first frame of a recording with the stream headers if the encoder did not repeat them.

    A recording starts mid-stream, and players cannot decode H.264 without SPS/PPS.
    """
    if recording.frames or _parameter_sets(payload):
        return payload
    return session.h264_headers + payload


def _missing_frames(recording: _Recording, sequence_number: int) -> int:
    """Return how many frames were lost before ``sequence_number``; the device numbers frames consecutively."""
    previous = recording.last_sequence_number
    recording.last_sequence_number = sequence_number
    return 0 if previous is None else max(0, sequence_number - previous - 1)


def _wait_for_keyframe(recording: _Recording, packet: dai.EncodedFrame) -> bool:
    """Return ``True`` while ``packet`` must be skipped because no keyframe has started the stream yet."""
    recording.has_keyframe = packet.getFrameType() == dai.EncodedFrame.FrameType.I
    if not recording.has_keyframe and recording.frames:
        recording.dropped_frames += 1
    return not recording.has_keyframe


def _accept_packet(recording: _Recording, packet: dai.EncodedFrame) -> bool:
    """Decide whether to write ``packet``; writing starts, and restarts after lost frames, at a keyframe.

    Frames captured before ``recording_start()`` are ignored. Frames lost in transfer and frames
    skipped while waiting for the next keyframe both count as dropped.
    """
    if packet.getTimestamp() < recording.capture_cutoff:
        return False
    missing = _missing_frames(recording, packet.getSequenceNum())
    if missing and recording.frames:
        recording.dropped_frames += missing
        recording.has_keyframe = False
    return recording.has_keyframe or not _wait_for_keyframe(recording, packet)


class Camera:
    """Digital representation of the pib's OAK-D Lite colour camera.

    Public methods may be called from several threads; commands are serialized.
    Use ``on()``/``off()`` or a ``with`` block to control when the device is held.
    """

    def __init__(
        self,
        config: CameraConfig | None = None,
        path: str | Path | None = None,
        *,
        snapshot_directory: str | Path | None = None,
        recording_directory: str | Path | None = None,
        snapshot_timeout_s: float = SNAPSHOT_TIMEOUT_S,
        usb_restart_timeout_s: float = USB_RESTART_TIMEOUT_S,
    ) -> None:
        """Create the camera object without touching the hardware.

        Args:
            config: Settings applied at ``on()``; defaults to ``CameraConfig()``.
            path: Legacy shared directory for photos and videos; optional.
            snapshot_directory: Directory for saved photos, created if missing; optional.
            recording_directory: Directory for saved videos, created if missing; optional.
            snapshot_timeout_s: Default maximum wait for a new snapshot frame.
            usb_restart_timeout_s: Maximum time to wait for the USB camera after a pipeline restart.

        Raises:
            OSError: If a supplied output directory cannot be created.
            ValueError: If ``path`` is combined with a specific directory or a timeout is invalid.
        """
        self._config: CameraConfig = config or CameraConfig()
        self._snapshot_directory, self._recording_directory = _camera_directories(
            path, snapshot_directory, recording_directory
        )
        self._snapshot_timeout_s, self._usb_restart_timeout_s = (
            _positive_timeout("snapshot_timeout_s", snapshot_timeout_s),
            _positive_timeout("usb_restart_timeout_s", usb_restart_timeout_s),
        )
        self._command_lock, self._record_lock = Lock(), Lock()
        self._session: _Session | None = None
        self._recording: _Recording | None = None
        self._recording_failure: RecordingError | None = None

    def __enter__(self) -> Camera:
        """Switch the camera on."""
        self.on()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        """Switch the camera off, ending any recording."""
        self.off()

    # --- Power -----------------------------------------------------------------

    def on(self) -> None:
        """Connect to the camera and start capturing; does nothing if already on.

        A faulted camera is released and reconnected.

        Raises:
            CameraUnavailableError: If no camera is found or another process holds it.
            CameraError: If the pipeline cannot be started.
        """
        with self._command_lock:
            self._start()

    def off(self) -> None:
        """End any recording, stop capturing and release the device; does nothing if already off.

        Never raises because of a recording: if its file cannot be completed, the error is
        kept for the next recording command. The device is released in every case.
        """
        with self._command_lock:
            self._stop()

    # --- Capture ---------------------------------------------------------------

    def snapshot(self, timeout_s: float | None = None) -> Snapshot:
        """Capture a new JPEG still image; also works while recording.

        Frames buffered before the call are discarded, so the image is at most
        one frame interval older than the call.

        Args:
            timeout_s: Maximum wait for a new frame; defaults to the configured snapshot timeout.

        Returns:
            The captured image, held in memory only.

        Raises:
            CameraStateError: If the camera is off.
            CameraFaultError: If the camera connection is lost.
            SnapshotTimeoutError: If no new frame arrives within ``timeout_s``.
        """
        with self._command_lock:
            session = self._require_session()
            with self._device_errors(session):
                session.jpeg_queue.tryGetAll()
                packet = _wait_for_packet(session.jpeg_queue, self._snapshot_timeout_s if timeout_s is None else timeout_s)
                jpeg, sequence_number = packet.getData().tobytes(), packet.getSequenceNum()
            config, directory = self._config, self._snapshot_directory
        return Snapshot(jpeg, config.width, config.height, sequence_number, datetime.now(), directory)

    def recording_start(self) -> Path:
        """Start recording H.264 video into the next free ``vid<N>.h264`` in the recording directory.

        The recording directory is set with ``set_recording_directory()`` or the legacy ``set_path()``.
        Writing begins with the next keyframe, at most ``keyframe_interval`` frames later.

        Returns:
            Path of the recording file.

        Raises:
            RecordingError: If the previous recording failed and this was not reported yet;
                the error is reported once, so calling again starts a new recording.
            CameraStateError: If the camera is off or a recording is already running.
            CameraFaultError: If the camera connection is lost.
            UnknownPathError: If no save path is set.
            OSError: If the save directory cannot be created.
        """
        with self._command_lock, self._record_lock:
            self._raise_recording_failure()
            self._require_session()
            if self._recording is not None:
                msg = f"Recording already running: {self._recording.path}"
                raise CameraStateError(msg)
            path, file = _open_numbered_file(self._recording_directory, VIDEO_PREFIX, VIDEO_SUFFIX)
            self._recording = _Recording(path, file, datetime.now(), dai.Clock.now())
        return path

    def recording_end(self) -> Path:
        """Stop the running recording and close its file.

        Returns:
            Path of the finished recording file.

        Raises:
            RecordingError: If the recording stopped early (camera lost, disk full), its file could
                not be completed, or it ended before the first keyframe; an empty file is removed.
            CameraStateError: If no recording is running.
        """
        with self._command_lock, self._record_lock:
            self._raise_recording_failure()
            recording = self._take_recording()
        if recording is None:
            msg = "No recording running"
            raise CameraStateError(msg)
        return _finalize_recording(recording)

    # --- State getters ---------------------------------------------------------

    def get_state(self) -> CameraState:
        """Return the current operating state."""
        session = self._session
        if session is None:
            return CameraState.OFF
        if session.fault is not None:
            return CameraState.FAULT
        return CameraState.ON if self._recording is None else CameraState.RECORDING

    def is_on(self) -> bool:
        """Return whether the camera is connected and delivers frames."""
        return self.get_state() in (CameraState.ON, CameraState.RECORDING)

    def is_recording(self) -> bool:
        """Return whether a recording is running."""
        return self._recording is not None

    def get_recording_path(self) -> Path | None:
        """Return the file of the running recording, or ``None`` if not recording."""
        recording = self._recording
        return None if recording is None else recording.path

    def get_recording_started_at(self) -> datetime | None:
        """Return the local start time of the running recording, or ``None`` if not recording."""
        recording = self._recording
        return None if recording is None else recording.started_at

    def get_recorded_frames(self) -> int:
        """Return the number of frames written to the running recording, or 0 if not recording."""
        recording = self._recording
        return 0 if recording is None else recording.frames

    def get_dropped_frames(self) -> int:
        """Return the number of frames lost from the running recording, or 0 if not recording."""
        recording = self._recording
        return 0 if recording is None else recording.dropped_frames

    def get_recording_error(self) -> RecordingError | None:
        """Return the failure of the last recording that was not reported yet, without clearing it."""
        return self._recording_failure

    def get_device_id(self) -> str:
        """Return the DepthAI ID of the connected camera.

        Raises:
            CameraStateError: If the camera is off.
            CameraFaultError: If the camera connection is lost.
        """
        with self._command_lock:
            session = self._require_session()
            with self._device_errors(session):
                return session.device.getDeviceId()

    def get_chip_temperature_c(self) -> float:
        """Return the average chip temperature in degrees Celsius.

        Raises:
            CameraStateError: If the camera is off.
            CameraFaultError: If the camera connection is lost.
        """
        with self._command_lock:
            session = self._require_session()
            with self._device_errors(session):
                return session.device.getChipTemperature().average

    # --- Settings --------------------------------------------------------------

    def get_path(self) -> Path | None:
        """Return the snapshot directory through the legacy shared-path accessor."""
        return self._snapshot_directory

    def set_path(self, path: str | Path | None) -> None:
        """Set both output directories through the legacy shared-path setter.

        Takes effect for the next ``snapshot()`` and ``recording_start()``; a running recording is not moved.
        A missing directory is created.

        Raises:
            OSError: If ``path`` is given but cannot be created as a directory.
        """
        directory = _optional_directory(path)
        self._snapshot_directory = directory
        self._recording_directory = directory

    def get_snapshot_directory(self) -> Path | None:
        """Return the directory where snapshots are saved."""
        return self._snapshot_directory

    def set_snapshot_directory(self, path: str | Path | None) -> None:
        """Set the directory for future snapshot saves."""
        self._snapshot_directory = _optional_directory(path)

    def get_recording_directory(self) -> Path | None:
        """Return the directory where recordings are saved."""
        return self._recording_directory

    def set_recording_directory(self, path: str | Path | None) -> None:
        """Set the directory for future recordings."""
        self._recording_directory = _optional_directory(path)

    def get_config(self) -> CameraConfig:
        """Return all current settings."""
        return self._config

    def set_config(self, config: CameraConfig) -> None:
        """Replace all settings; restarts the pipeline if the camera is on.

        Raises:
            CameraStateError: If a recording is running.
            CameraError: If the camera cannot restart with the new settings; the previous
                settings are then restored and the camera is restarted with them if possible.
        """
        with self._command_lock:
            self._apply(config)

    def get_fps(self) -> float:
        """Return the frame rate in frames per second."""
        return self._config.fps

    def set_fps(self, fps: float) -> None:
        """Set the frame rate; restarts the pipeline if the camera is on.

        Raises:
            ValueError: If ``fps`` is outside ``MIN_FPS`` to ``MAX_FPS`` or overloads the encoder.
            CameraStateError: If a recording is running.
            CameraError: If the camera cannot restart; the previous settings are restored.
        """
        self._update(fps=fps)

    def get_resolution(self) -> tuple[int, int]:
        """Return the frame size as ``(width, height)`` in pixels."""
        return self._config.width, self._config.height

    def set_resolution(self, width: int, height: int) -> None:
        """Set the frame size; restarts the pipeline if the camera is on.

        Raises:
            ValueError: If the size exceeds ``MAX_WIDTH`` x ``MAX_HEIGHT``, is not a multiple of
                ``WIDTH_ALIGNMENT`` x ``HEIGHT_ALIGNMENT`` or overloads the encoder.
            CameraStateError: If a recording is running.
            CameraError: If the camera cannot restart; the previous settings are restored.
        """
        self._update(width=width, height=height)

    def get_jpeg_quality(self) -> int:
        """Return the snapshot JPEG quality from 1 to 100."""
        return self._config.jpeg_quality

    def set_jpeg_quality(self, quality: int) -> None:
        """Set the snapshot JPEG quality; restarts the pipeline if the camera is on.

        Raises:
            ValueError: If ``quality`` is outside 1 to 100.
            CameraStateError: If a recording is running.
            CameraError: If the camera cannot restart; the previous settings are restored.
        """
        self._update(jpeg_quality=quality)

    def get_keyframe_interval(self) -> int:
        """Return the number of frames between H.264 keyframes."""
        return self._config.keyframe_interval

    def set_keyframe_interval(self, frames: int) -> None:
        """Set the number of frames between H.264 keyframes; restarts the pipeline if the camera is on.

        Raises:
            ValueError: If ``frames`` is outside 1 to ``MAX_KEYFRAME_INTERVAL``.
            CameraStateError: If a recording is running.
            CameraError: If the camera cannot restart; the previous settings are restored.
        """
        self._update(keyframe_interval=frames)

    def get_device_selector(self) -> str | None:
        """Return the configured device ID, or ``None`` for the first camera found."""
        return self._config.device_id

    def set_device_selector(self, device_id: str | None) -> None:
        """Select a camera by DepthAI ID; restarts the pipeline if the camera is on.

        Raises:
            CameraStateError: If a recording is running.
            CameraError: If the camera cannot restart; the previous settings are restored.
        """
        self._update(device_id=device_id)

    # --- Internals -------------------------------------------------------------

    def _update(self, **changes: Any) -> None:  # noqa: ANN401
        """Validate changed settings and apply them."""
        with self._command_lock:
            self._apply(replace(self._config, **changes))

    def _apply(self, config: CameraConfig) -> None:
        """Store new settings and restart a running camera; the caller holds ``_command_lock``.

        A faulted camera is released and stays off with the new settings.
        """
        if self._recording is not None:
            msg = "Settings cannot be changed during a recording; call recording_end() first"
            raise CameraStateError(msg)
        previous = self._config
        was_on = self.is_on()
        self._stop()
        self._config = config
        if was_on:
            self._restart_or_roll_back(previous)

    def _restart_or_roll_back(self, previous: CameraConfig) -> None:
        """Start with the new settings; on any failure restore ``previous``, try to start with it and re-raise."""
        try:
            self._restart_when_available()
        except Exception:
            self._config = previous
            try:
                self._restart_when_available()
            except Exception:
                _LOGGER.exception("Could not restart camera with its previous settings")
            raise

    def _restart_when_available(self) -> None:
        """Allow the USB device time to reappear after closing it for a configuration change."""
        deadline = monotonic() + self._usb_restart_timeout_s
        while True:
            try:
                self._start()
                return
            except CameraUnavailableError:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise
                _LOGGER.debug("USB camera unavailable after restart; retrying discovery")
                sleep(min(USB_RESTART_POLL_S, remaining))

    def _start(self) -> None:
        """Open the device and start the recorder thread; the caller holds ``_command_lock``."""
        if self._session is not None and self._session.fault is None:
            return
        self._stop()
        session = _open_session(self._config)
        self._start_drain_thread(session)
        self._session = session

    def _start_drain_thread(self, session: _Session) -> None:
        """Start the recorder thread of ``session``; on failure release the session and raise ``CameraError``."""
        session.drain_thread = Thread(target=self._drain_loop, args=(session,), name="camera-recorder", daemon=True)
        try:
            session.drain_thread.start()
        except BaseException as error:
            _close_session(session)
            if isinstance(error, RuntimeError):
                msg = f"Failed to start the camera recorder thread: {error}"
                raise CameraError(msg) from error
            raise

    def _stop(self) -> None:
        """Detach any recording, stop the recorder thread and release the device; the caller holds ``_command_lock``.

        The device is released before the recording file is closed, and the file is closed in the
        background if the recorder thread is stuck on stalled storage, so ``off()`` never hangs on disk I/O.
        """
        session = self._session
        if session is None:
            return
        with self._record_lock:
            recording = self._take_recording()
        self._session = None
        session.stop_event.set()
        try:
            _join_drain_thread(session)
        finally:
            self._release_session(session, recording)

    def _release_session(self, session: _Session, recording: _Recording | None) -> None:
        """Release the device of a stopped ``session`` first, then close its detached recording."""
        try:
            _close_session(session)
        finally:
            if session.drain_thread is not None and session.drain_thread.is_alive():
                Thread(target=self._end_detached_recording, args=(recording,), name="camera-file-close", daemon=True).start()
            else:
                self._end_detached_recording(recording)

    def _require_session(self) -> _Session:
        """Return the active session or raise if the camera is off or faulted."""
        session = self._session
        if session is None:
            msg = "Camera is off; call on() first"
            raise CameraStateError(msg)
        if session.fault is not None:
            msg = f"Camera connection lost: {session.fault}; call on() to reconnect or off() to release it"
            raise CameraFaultError(msg)
        return session

    def _take_recording(self) -> _Recording | None:
        """Detach the running recording; the caller holds ``_record_lock``."""
        recording = self._recording
        self._recording = None
        return recording

    def _raise_recording_failure(self) -> None:
        """Report an unreported recording failure once; the caller holds ``_record_lock``."""
        failure = self._recording_failure
        if failure is not None:
            self._recording_failure = None
            raise failure

    def _keep_failure(self, failure: RecordingError) -> None:
        """Log ``failure`` and keep it unless an earlier one is still unreported; the caller holds ``_record_lock``."""
        _LOGGER.error("%s", failure)
        if self._recording_failure is None:
            self._recording_failure = failure

    def _end_detached_recording(self, recording: _Recording | None) -> None:
        """Close a recording detached during shutdown; a close error is kept, an empty file is removed."""
        if recording is None:
            return
        try:
            _close_recording_file(recording)
        except RecordingError as failure:
            with self._record_lock:
                self._keep_failure(failure)
            return
        _remove_if_empty(recording.path)

    def _fail_recording(self, cause: BaseException) -> _Recording | None:
        """Detach the recording after an error and keep the failure for the next recording command.

        The caller holds ``_record_lock`` and passes the result to ``_discard_failed()`` after releasing
        it, so closing the file never happens under the lock.
        """
        recording = self._take_recording()
        if recording is not None:
            self._keep_failure(_recording_failure(recording, cause))
        return recording

    def _fail_current_recording(self, cause: BaseException, *, only: _Recording | None = None, session: _Session | None = None) -> None:
        """Ignore late failures from a detached recording or a stopped session."""
        with self._record_lock:
            if session is not None and session.stop_event.is_set():
                return
            current = only is None or self._recording is only
            failed = self._fail_recording(cause) if current else None
        _discard_failed(failed)

    def _drain_loop(self, session: _Session) -> None:
        """Continuously empty the H.264 queue of ``session`` so recordings stay current.

        Any error while handling a packet fails the recording instead of silently ending the thread.
        """
        while not session.stop_event.is_set() and session.fault is None:
            packet = self._poll_packet(session)
            if packet is None:
                continue
            try:
                self._process_packet(session, packet)
            except Exception as error:  # the recorder thread must never die silently
                self._fail_current_recording(error, session=session)

    def _poll_packet(self, session: _Session) -> dai.EncodedFrame | None:
        """Return the next H.264 packet, or ``None`` after a short wait or a device fault."""
        try:
            packet = session.h264_queue.tryGet()
        except _DEVICE_ERRORS as error:
            self._handle_device_loss(session, error)
            return None
        if packet is None:
            sleep(POLL_INTERVAL_S)
        return packet

    def _handle_device_loss(self, session: _Session, error: BaseException) -> None:
        """Mark ``session`` as faulted and fail its recording, unless the session is being shut down.

        Used by the recorder thread and by foreground commands, so a fault always ends the recording.
        """
        with self._record_lock:
            if session.stop_event.is_set() or session.fault is not None:
                return
            session.fault = error
            _LOGGER.error("Camera connection lost: %s", error)
            failed = self._fail_recording(error)
        _discard_failed(failed)

    @contextmanager
    def _device_errors(self, session: _Session) -> Iterator[None]:
        """Turn raw DepthAI errors into ``CameraFaultError`` and fault the session and its recording."""
        try:
            yield
        except CameraError:
            raise
        except _DEVICE_ERRORS as error:
            self._handle_device_loss(session, error)
            msg = f"Camera connection lost: {error}; call on() to reconnect or off() to release it"
            raise CameraFaultError(msg) from error

    def _process_packet(self, session: _Session, packet: dai.EncodedFrame) -> None:
        """Remember stream headers from keyframes and append ``packet`` to the running recording."""
        keyframe_data = _remember_headers(session, packet)
        recording = self._admit_packet(session, packet)
        if recording is None:
            return
        payload = keyframe_data if keyframe_data is not None else packet.getData().tobytes()
        self._append(recording, _with_headers(session, recording, payload))

    def _admit_packet(self, session: _Session, packet: dai.EncodedFrame) -> _Recording | None:
        """Return the recording ``packet`` belongs to, or ``None`` if it must not be written."""
        with self._record_lock:
            recording = self._recording
            if recording is None or session.stop_event.is_set() or not _accept_packet(recording, packet):
                return None
            return recording

    def _append(self, recording: _Recording, payload: bytes) -> None:
        """Write ``payload`` without holding a lock, so stalled storage never blocks other commands."""
        try:
            recording.file.write(payload)
        except (OSError, ValueError) as error:
            self._fail_current_recording(error, only=recording)
            return
        with self._record_lock:
            recording.frames += 1
