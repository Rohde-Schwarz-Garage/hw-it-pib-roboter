"""Fullscreen SDL3 display adapter for images, touch input, and video playback."""

from __future__ import annotations

import ctypes
import importlib
import subprocess
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO, cast


class DisplayError(RuntimeError):
    """The display, image decoder, or video player failed."""


@dataclass(frozen=True)
class TouchState:
    """The most recently observed pointer or touchscreen state in window coordinates."""

    is_pressed: bool = False
    x: int | None = None
    y: int | None = None


@dataclass(frozen=True)
class _ClickableArea:
    x: int
    y: int
    width: int
    height: int
    callback: Callable[[], None]


class _FingerEvent(Protocol):
    fingerID: int  # noqa: N815
    x: float
    y: float


class _MouseEvent(Protocol):
    which: int
    button: int
    x: float
    y: float


class _Event(Protocol):
    type: int
    tfinger: _FingerEvent
    button: _MouseEvent


class _FrameArray(Protocol):
    def __getitem__(self, index: int) -> object: ...


class _DelayArray(Protocol):
    def __getitem__(self, index: int) -> int: ...


class _AnimationData(Protocol):
    w: int
    h: int
    count: int
    frames: _FrameArray
    delays: _DelayArray


class _Animation(Protocol):
    contents: _AnimationData


class _SDLApi(Protocol):
    """SDL functions and event constants used by the adapter."""

    SDL_HINT_TOUCH_MOUSE_EVENTS: bytes
    SDL_INIT_VIDEO: int
    SDL_WINDOW_FULLSCREEN: int
    SDL_WINDOW_HIDDEN: int
    SDL_TOUCH_MOUSEID: int
    SDL_BUTTON_LEFT: int
    SDL_EVENT_QUIT: int
    SDL_EVENT_FINGER_DOWN: int
    SDL_EVENT_FINGER_MOTION: int
    SDL_EVENT_FINGER_UP: int
    SDL_EVENT_FINGER_CANCELED: int
    SDL_EVENT_MOUSE_BUTTON_DOWN: int
    SDL_EVENT_MOUSE_BUTTON_UP: int
    SDL_Event: Callable[[], _Event]
    SDL_FRect: type[ctypes.Structure]
    SDL_Init: Callable[..., bool]
    SDL_SetHint: Callable[..., bool]
    SDL_GetError: Callable[[], bytes | None]
    SDL_Quit: Callable[[], None]
    SDL_CreateWindow: Callable[..., object]
    SDL_CreateRenderer: Callable[..., object]
    SDL_DestroyWindow: Callable[..., None]
    SDL_DestroyRenderer: Callable[..., None]
    SDL_ShowWindow: Callable[..., bool]
    SDL_HideWindow: Callable[..., bool]
    SDL_PollEvent: Callable[..., bool]
    SDL_GetWindowSize: Callable[..., bool]
    SDL_CreateTextureFromSurface: Callable[..., object]
    SDL_GetTextureSize: Callable[..., bool]
    SDL_DestroyTexture: Callable[..., None]
    SDL_GetTicks: Callable[[], int]
    SDL_SetRenderDrawColor: Callable[..., bool]
    SDL_RenderClear: Callable[..., bool]
    SDL_RenderPresent: Callable[..., bool]
    SDL_GetRenderOutputSize: Callable[..., bool]
    SDL_RenderTexture: Callable[..., bool]
    IMG_LoadTexture: Callable[..., object]
    IMG_LoadAnimation: Callable[..., _Animation | None]
    IMG_FreeAnimation: Callable[..., None]


_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".gif"})
_DEFAULT_FRAME_DELAY_MS: int = 100
_MPV_STOP_TIMEOUT_S: float = 2.0
_MPV_DIAGNOSTIC_LIMIT: int = 1000


def _checked_image_path(path: str | Path) -> Path:
    """Resolve and validate a supported regular image file."""
    candidate = Path(path)
    if candidate.suffix.lower() not in _IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {candidate.suffix}")
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as err:
        raise DisplayError(f"Cannot access image: {candidate}") from err
    if not resolved.is_file():
        raise DisplayError(f"Image is not a regular file: {resolved}")
    return resolved


class Display:
    """Render fullscreen images and GIFs while handling SDL input on the creating thread.

    Call :meth:`startup`, :meth:`start_showing`, then call :meth:`update` regularly
    from the same thread to process events and advance animations. :meth:`stop` may
    also be called from another thread to terminate an active mpv process.
    """

    def __init__(self, *, mpv_path: str | Path = "mpv", _sdl: _SDLApi | None = None) -> None:
        """Create an inactive display adapter; SDL is loaded lazily at startup."""
        self._mpv_path: str = str(mpv_path)
        self._sdl: _SDLApi | None = _sdl
        self._initialize_window_state()
        self._initialize_input_state()
        self._initialize_image_state()
        self._initialize_process_state()

    def _initialize_window_state(self) -> None:
        """Initialize SDL window and thread lifecycle state."""
        self._owner_thread: int | None = None
        self._window: object | None = None
        self._renderer: object | None = None
        self._started: bool = False
        self._showing: bool = False
        self._stop_requested: bool = False

    def _initialize_input_state(self) -> None:
        """Initialize pointer callbacks and clickable areas."""
        self._on_touch: Callable[[TouchState], None] | None = None
        self._touch_state: TouchState = TouchState()
        self._active_finger: int | None = None
        self._clickable_areas: list[_ClickableArea] = []

    def _initialize_image_state(self) -> None:
        """Initialize image textures and animation timing."""
        self._texture: object | None = None
        self._animation: _Animation | None = None
        self._frame_textures: list[object] = []
        self._frame_delays: list[int] = []
        self._frame_index: int = 0
        self._next_frame_at_ms: int = 0
        self._image_size: tuple[int, int] = (0, 0)

    def _initialize_process_state(self) -> None:
        """Initialize mpv process synchronization."""
        self._process: subprocess.Popen[bytes] | None = None
        self._mpv_pending: bool = False
        self._mpv_cancelled: bool = False
        self._mpv_stop_requested: bool = False
        self._mpv_stop_in_progress: bool = False
        self._mpv_stop_finished: threading.Event = threading.Event()
        self._mpv_stop_finished.set()
        self._process_lock: threading.Lock = threading.Lock()

    @property
    def touch_state(self) -> TouchState:
        """Return the current pointer pressed state and its last known coordinates."""
        return self._touch_state

    @property
    def is_touched(self) -> bool:
        """Return whether a finger or mouse button is currently down."""
        return self._touch_state.is_pressed

    @property
    def touch_x(self) -> int | None:
        """Return the last pointer x-coordinate in SDL window coordinates."""
        return self._touch_state.x

    @property
    def touch_y(self) -> int | None:
        """Return the last pointer y-coordinate in SDL window coordinates."""
        return self._touch_state.y

    @property
    def is_showing(self) -> bool:
        """Return whether the fullscreen display is currently visible."""
        return self._showing

    def _require_owner(self) -> None:
        """Reject SDL operations unless called from the initialized thread."""
        if self._owner_thread != threading.get_ident():
            raise DisplayError("SDL display operations must run on the startup thread.")

    @property
    def _api(self) -> _SDLApi:
        """Return the loaded SDL bindings or explain that startup has not run."""
        if self._sdl is None:
            raise DisplayError("Call startup() before using the display.")
        return self._sdl

    def _sdl_error(self, operation: str) -> DisplayError:
        """Build a backend error containing SDL's diagnostic when available."""
        message = self._api.SDL_GetError()
        detail = message.decode("utf-8", errors="replace") if message else "no SDL error detail"
        return DisplayError(f"{operation}: {detail}")

    def startup(self) -> None:
        """Initialize SDL and create a hidden fullscreen window and renderer."""
        if self._started:
            raise DisplayError("Display has already been started.")
        self._load_sdl()
        self._owner_thread = threading.get_ident()
        try:
            self._start_sdl()
        except Exception as err:
            failure = self._abort_startup(err)
            if failure is err:
                raise
            raise failure from err

    def _start_sdl(self) -> None:
        """Initialize SDL video, then create the hidden fullscreen window and renderer."""
        self._initialize_video()
        self._create_resources()

    def _abort_startup(self, err: Exception) -> DisplayError:
        """Quit SDL after a failed startup and return the error that should be raised."""
        self._owner_thread = None
        try:
            self._api.SDL_Quit()
        except Exception as cleanup_error:
            return DisplayError(f"SDL startup failed ({err}); SDL cleanup also failed: {cleanup_error}")
        if isinstance(err, DisplayError):
            return err
        return DisplayError(f"Could not initialize SDL display: {err}")

    def _initialize_video(self) -> None:
        """Initialize SDL video and disable duplicate touch-generated mouse input."""
        if not self._api.SDL_SetHint(self._api.SDL_HINT_TOUCH_MOUSE_EVENTS, b"0"):
            raise self._sdl_error("Could not disable duplicate touch-generated mouse events")
        if self._api.SDL_Init(self._api.SDL_INIT_VIDEO):
            return
        raise self._sdl_error("Could not initialize SDL video")

    def _load_sdl(self) -> None:
        """Import PySDL3 only when hardware initialization is requested."""
        if self._sdl is not None:
            return
        try:
            self._sdl = cast(_SDLApi, importlib.import_module("sdl3"))
        except (ImportError, OSError) as err:
            raise DisplayError("PySDL3 and the SDL3 native libraries are required.") from err

    def _create_resources(self) -> None:
        """Create the window and renderer, releasing partial resources on failure."""
        try:
            self._create_window()
        except Exception as err:
            if isinstance(err, DisplayError):
                raise
            raise DisplayError(f"Could not create SDL display resources: {err}") from err
        self._started = True

    def _create_window(self) -> None:
        """Create the fullscreen SDL window and its default renderer."""
        self._window = self._api.SDL_CreateWindow(
            b"pib display",
            0,
            0,
            self._api.SDL_WINDOW_FULLSCREEN | self._api.SDL_WINDOW_HIDDEN,
        )
        if not self._window:
            raise self._sdl_error("Could not create fullscreen window")
        self._create_renderer()

    def _create_renderer(self) -> None:
        """Create a renderer and destroy the window if renderer creation fails."""
        try:
            self._renderer = self._api.SDL_CreateRenderer(self._window, None)
        except Exception:
            self._api.SDL_DestroyWindow(self._window)
            self._window = None
            raise
        if not self._renderer:
            error = self._sdl_error("Could not create SDL renderer")
            self._api.SDL_DestroyWindow(self._window)
            self._window = None
            raise error

    def start_showing(self, on_touch: Callable[[TouchState], None] | None = None) -> None:
        """Show the window and register a pointer callback; press clicks dispatch even if it raises."""
        self._require_started()
        if self._showing:
            raise DisplayError("Display is already showing.")
        if not self._api.SDL_ShowWindow(self._window):
            raise self._sdl_error("Could not show fullscreen window")
        self._on_touch = on_touch
        self._showing = True

    def end_showing(self) -> None:
        """Hide the display and unregister its touch-state callback."""
        self._require_started()
        if not self._showing:
            return
        if not self._api.SDL_HideWindow(self._window):
            raise self._sdl_error("Could not hide fullscreen window")
        self._showing = False
        self._on_touch = None
        self._touch_state = TouchState()
        self._active_finger = None

    def _require_started(self) -> None:
        """Reject operations that need an initialized SDL window."""
        if not self._started:
            raise DisplayError("Call startup() before using the display.")
        self._require_owner()

    def add_clickable_area(self, x: int, y: int, width: int, height: int, callback: Callable[[], None]) -> None:
        """Register a rectangular click target in SDL window coordinates."""
        values = (x, y, width, height)
        if any(type(value) is not int for value in values) or width <= 0 or height <= 0:
            raise ValueError("Clickable coordinates must be integers and dimensions must be positive.")
        if not callable(callback):
            raise TypeError("Clickable area callback must be callable.")
        self._clickable_areas.append(_ClickableArea(x, y, width, height, callback))

    def clear_clickable_areas(self) -> None:
        """Remove all registered rectangular click targets."""
        self._clickable_areas.clear()

    def _notify_touch(self, pressed: bool, x: int, y: int) -> None:
        """Update pointer state and notify the optional touch-state callback."""
        self._touch_state = TouchState(pressed, x, y)
        if self._on_touch is not None:
            self._on_touch(self._touch_state)

    def _dispatch_click(self, x: int, y: int) -> None:
        """Invoke every clickable area containing the pointer coordinates."""
        for area in tuple(self._clickable_areas):
            if area.x <= x < area.x + area.width and area.y <= y < area.y + area.height:
                area.callback()

    def _notify_press_and_click(self, x: int, y: int) -> None:
        """Dispatch a press click even when the touch-state callback raises."""
        try:
            self._notify_touch(True, x, y)
        finally:
            self._dispatch_click(x, y)

    def _handle_finger_event(self, event: _Event) -> None:
        """Update the active finger and dispatch its down event to clickable areas."""
        finger = event.tfinger
        if event.type == self._api.SDL_EVENT_FINGER_DOWN:
            self._handle_finger_down(finger)
        elif finger.fingerID == self._active_finger:
            self._handle_finger_update(event.type, finger)

    def _handle_finger_down(self, finger: _FingerEvent) -> None:
        """Accept only the first active finger and dispatch its press."""
        if self._active_finger is not None:
            return
        x, y = self._finger_coordinates(finger)
        self._active_finger = finger.fingerID
        self._notify_press_and_click(x, y)

    def _handle_finger_update(self, event_type: int, finger: _FingerEvent) -> None:
        """Update the active finger and clear it after release or cancellation."""
        x, y = self._finger_coordinates(finger)
        if event_type in (self._api.SDL_EVENT_FINGER_UP, self._api.SDL_EVENT_FINGER_CANCELED):
            # Release before notifying so a raising callback cannot leave the finger stuck.
            self._active_finger = None
        self._notify_touch(event_type == self._api.SDL_EVENT_FINGER_MOTION, x, y)

    def _finger_coordinates(self, finger: _FingerEvent) -> tuple[int, int]:
        """Convert normalized touch coordinates to pixels within the SDL window."""
        width, height = self._window_width(), self._window_height()
        if width <= 0 or height <= 0:
            raise DisplayError("Fullscreen window has invalid dimensions.")
        return min(max(round(finger.x * width), 0), width - 1), min(max(round(finger.y * height), 0), height - 1)

    def _handle_mouse_event(self, event: _Event) -> None:
        """Handle physical mouse clicks while ignoring SDL's synthetic touch mouse."""
        if event.button.which == self._api.SDL_TOUCH_MOUSEID:
            return
        x, y = round(event.button.x), round(event.button.y)
        pressed = event.type == self._api.SDL_EVENT_MOUSE_BUTTON_DOWN
        if pressed and event.button.button == self._api.SDL_BUTTON_LEFT:
            self._notify_press_and_click(x, y)
        else:
            self._notify_touch(pressed, x, y)

    def _handle_events(self) -> None:
        """Poll all pending SDL events without blocking the rendering thread."""
        event = self._api.SDL_Event()
        while self._api.SDL_PollEvent(ctypes.byref(event)):
            if event.type == self._api.SDL_EVENT_QUIT:
                self._stop_requested = True
            elif event.type in (
                self._api.SDL_EVENT_FINGER_DOWN,
                self._api.SDL_EVENT_FINGER_MOTION,
                self._api.SDL_EVENT_FINGER_UP,
                self._api.SDL_EVENT_FINGER_CANCELED,
            ):
                self._handle_finger_event(event)
            elif event.type in (self._api.SDL_EVENT_MOUSE_BUTTON_DOWN, self._api.SDL_EVENT_MOUSE_BUTTON_UP):
                self._handle_mouse_event(event)

    def _window_width(self) -> int:
        """Read the SDL window width in coordinates used by mouse input."""
        width, height = ctypes.c_int(), ctypes.c_int()
        if not self._api.SDL_GetWindowSize(self._window, ctypes.byref(width), ctypes.byref(height)):
            raise self._sdl_error("Could not read fullscreen window size")
        return width.value

    def _window_height(self) -> int:
        """Read the SDL window height in coordinates used by mouse input."""
        width, height = ctypes.c_int(), ctypes.c_int()
        if not self._api.SDL_GetWindowSize(self._window, ctypes.byref(width), ctypes.byref(height)):
            raise self._sdl_error("Could not read fullscreen window size")
        return height.value

    def show_image(self, path: str | Path) -> None:
        """Display a PNG or JPEG image or start looping an animated GIF."""
        self._require_started()
        image_path = _checked_image_path(path)
        if image_path.suffix.lower() == ".gif":
            self._show_gif(image_path)
        else:
            self._show_still_image(image_path)

    def _show_gif(self, path: Path) -> None:
        """Decode a GIF and replace the image with its looping frames."""
        animation, delays = self._load_gif(path)
        try:
            texture = self._api.SDL_CreateTextureFromSurface(self._renderer, animation.contents.frames[0])
            if not texture:
                raise self._sdl_error(f"Could not create GIF frame texture for {path}")
        except Exception:
            self._api.IMG_FreeAnimation(animation)
            raise
        self._replace_image(None, animation, [texture], delays, animation.contents.w, animation.contents.h)

    def _show_still_image(self, path: Path) -> None:
        """Load a single-frame image and replace the current display content."""
        texture = self._api.IMG_LoadTexture(self._renderer, str(path).encode())
        if not texture:
            raise self._sdl_error(f"Could not load image {path}")
        try:
            size = self._texture_size(texture)
        except Exception:
            self._api.SDL_DestroyTexture(texture)
            raise
        self._replace_image(texture, None, [], [], *size)

    def _load_gif(self, path: Path) -> tuple[_Animation, list[int]]:
        """Decode a GIF and read its frame delays."""
        animation = self._api.IMG_LoadAnimation(str(path).encode())
        if not animation:
            raise self._sdl_error(f"Could not load GIF {path}")
        try:
            if animation.contents.count < 1 or animation.contents.w <= 0 or animation.contents.h <= 0:
                raise DisplayError(f"GIF contains no valid frames: {path}")
            delays = self._gif_frame_delays(animation)
            return animation, delays
        except Exception:
            self._api.IMG_FreeAnimation(animation)
            raise

    def _gif_frame_delays(self, animation: _Animation) -> list[int]:
        """Read frame durations, using a visible delay for zero-delay GIF frames."""
        try:
            delays = [int(animation.contents.delays[i]) for i in range(animation.contents.count)]
        except (IndexError, TypeError, ValueError) as err:
            raise DisplayError(f"GIF contains invalid frame delay data: {err}") from err
        return [delay if delay > 0 else _DEFAULT_FRAME_DELAY_MS for delay in delays]

    def _texture_size(self, texture: object) -> tuple[int, int]:
        """Read texture dimensions for aspect-preserving rendering."""
        width, height = ctypes.c_float(), ctypes.c_float()
        if not self._api.SDL_GetTextureSize(texture, ctypes.byref(width), ctypes.byref(height)):
            raise self._sdl_error("Could not read image texture size")
        size = round(width.value), round(height.value)
        if size[0] <= 0 or size[1] <= 0:
            raise DisplayError("Image texture has invalid dimensions.")
        return size

    def _replace_image(
        self, texture: object | None, animation: _Animation | None, frames: list[object], delays: list[int], width: int, height: int
    ) -> None:
        """Release the old image after a replacement has loaded; the new image is kept even if that release fails."""
        try:
            self._clear_image()
        finally:
            self._texture, self._animation = texture, animation
            self._frame_textures, self._frame_delays = frames, delays
            self._image_size, self._frame_index = (width, height), 0
            self._next_frame_at_ms = self._api.SDL_GetTicks() + (delays[0] if delays else 0)

    def _destroy_textures(self, textures: list[object]) -> None:
        """Destroy every SDL texture, re-raising the first failure after attempting all of them."""
        first_error: Exception | None = None
        for texture in textures:
            try:
                self._api.SDL_DestroyTexture(texture)
            except Exception as err:
                first_error = first_error or err
        if first_error is not None:
            raise first_error

    def _detach_image(self) -> tuple[list[object], _Animation | None]:
        """Reset the image state and return the textures and animation that still need releasing."""
        textures = ([self._texture] if self._texture is not None else []) + self._frame_textures
        animation = self._animation
        self._texture, self._animation = None, None
        self._frame_textures, self._frame_delays = [], []
        self._image_size = (0, 0)
        return textures, animation

    def _clear_image(self) -> None:
        """Detach the current image, then release all of its textures and decoded animation data."""
        textures, animation = self._detach_image()
        try:
            self._destroy_textures(textures)
        finally:
            if animation is not None:
                self._api.IMG_FreeAnimation(animation)

    def _advance_animation(self, now_ms: int) -> None:
        """Advance due GIF frames without sleeping or blocking event processing."""
        if not self._frame_textures:
            return
        total_duration = sum(self._frame_delays)
        frame_index, next_frame_at_ms = self._frame_index, self._next_frame_at_ms
        if now_ms >= next_frame_at_ms + total_duration:
            next_frame_at_ms += (now_ms - next_frame_at_ms) // total_duration * total_duration
        while now_ms >= next_frame_at_ms:
            frame_index = (frame_index + 1) % len(self._frame_delays)
            next_frame_at_ms += self._frame_delays[frame_index]
        if frame_index != self._frame_index:
            self._set_gif_frame(frame_index)
        self._next_frame_at_ms = next_frame_at_ms

    def _set_gif_frame(self, frame_index: int) -> None:
        """Replace the current GPU texture with the selected decoded GIF frame."""
        if self._animation is None:
            raise DisplayError("GIF animation data is unavailable.")
        texture = self._api.SDL_CreateTextureFromSurface(self._renderer, self._animation.contents.frames[frame_index])
        if not texture:
            raise self._sdl_error("Could not create GIF frame texture")
        previous = self._frame_textures[0]
        self._frame_textures[0] = texture
        self._frame_index = frame_index
        self._api.SDL_DestroyTexture(previous)

    def _render_image(self) -> None:
        """Clear the window and draw the current image centered without changing its aspect ratio."""
        if self._renderer is None:
            return
        if not self._api.SDL_SetRenderDrawColor(self._renderer, 0, 0, 0, 255) or not self._api.SDL_RenderClear(self._renderer):
            raise self._sdl_error("Could not clear fullscreen renderer")
        texture = self._frame_textures[0] if self._frame_textures else self._texture
        if texture is not None:
            self._draw_texture(texture)
        if not self._api.SDL_RenderPresent(self._renderer):
            raise self._sdl_error("Could not present fullscreen frame")

    def _draw_texture(self, texture: object) -> None:
        """Fit one image texture into the renderer output, preserving its aspect ratio."""
        output_width, output_height = ctypes.c_int(), ctypes.c_int()
        if not self._api.SDL_GetRenderOutputSize(self._renderer, ctypes.byref(output_width), ctypes.byref(output_height)):
            raise self._sdl_error("Could not read renderer output size")
        if output_width.value <= 0 or output_height.value <= 0:
            raise DisplayError("Renderer output has invalid dimensions.")
        width, height = self._image_size
        scale = min(output_width.value / width, output_height.value / height)
        target_width, target_height = width * scale, height * scale
        target = self._api.SDL_FRect((output_width.value - target_width) / 2, (output_height.value - target_height) / 2, target_width, target_height)
        if not self._api.SDL_RenderTexture(self._renderer, texture, None, ctypes.byref(target)):
            raise self._sdl_error("Could not render image texture")

    def update(self) -> bool:
        """Process input and render one frame; return whether display updates should continue."""
        self._require_started()
        if not self._showing:
            return False
        self._handle_events()
        if self._stop_requested:
            self.end_showing()
            self._stop_requested = False
            return False
        if self._frame_textures:
            self._advance_animation(self._api.SDL_GetTicks())
        self._render_image()
        return True

    def _hide_for_video(self) -> bool:
        """Hide the SDL window while preserving callbacks for video playback resume."""
        was_showing = self._showing
        if was_showing and not self._api.SDL_HideWindow(self._window):
            raise self._sdl_error("Could not hide fullscreen window for video playback")
        self._showing = False
        return was_showing

    def _resume_after_video(self, was_showing: bool) -> None:
        """Restore the fullscreen window after mpv exits."""
        if was_showing and not self._api.SDL_ShowWindow(self._window):
            raise self._sdl_error("Could not restore fullscreen window after video playback")
        self._showing = was_showing

    def _checked_video_path(self, path: str | Path) -> Path:
        """Resolve a regular local MP4 file or raise a clear input error."""
        candidate = Path(path)
        if candidate.suffix.lower() != ".mp4":
            raise ValueError("Expected an .mp4 video file.")
        try:
            video_path = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as err:
            raise DisplayError(f"Cannot access video: {candidate}") from err
        if not video_path.is_file():
            raise DisplayError(f"Video is not a regular file: {video_path}")
        return video_path

    def play_video(self, path: str | Path) -> None:
        """Play a local MP4 fullscreen in mpv and block until playback ends or stop() cancels it."""
        self._require_started()
        video_path = self._checked_video_path(path)
        with self._process_lock:
            self._mpv_pending, self._mpv_cancelled = True, False
        try:
            self._play_and_resume(video_path)
        finally:
            with self._process_lock:
                self._mpv_pending, self._mpv_cancelled = False, False

    def _play_and_resume(self, path: Path) -> None:
        """Hide the SDL window, play the video, and restore the previous visibility."""
        was_showing = self._hide_for_video()
        try:
            self._run_mpv(path)
        finally:
            self._resume_after_video(was_showing)

    def _run_mpv(self, path: Path) -> None:
        """Launch mpv, collect diagnostics without blocking its output pipe, and check its exit status."""
        try:
            diagnostics = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        except OSError as err:
            raise DisplayError(f"Could not create mpv diagnostics file: {err}") from err
        with diagnostics:
            process = self._start_mpv(path, diagnostics)
            if process is None:
                return
            return_code, detail, stopped = self._wait_and_diagnose_mpv(process, diagnostics)
        if not stopped:
            self._check_mpv_status(return_code, detail)

    def _wait_and_diagnose_mpv(self, process: subprocess.Popen[bytes], diagnostics: TextIO) -> tuple[int, str, bool]:
        """Wait for mpv, clear its handle, and read its diagnostic output."""
        try:
            return_code = self._wait_mpv(process)
        except OSError as err:
            raise self._abort_mpv(process, err) from err
        finally:
            stopped = self._release_mpv_handle()
        return return_code, self._read_mpv_diagnostics(diagnostics), stopped

    def _release_mpv_handle(self) -> bool:
        """Wait for a concurrent stop, clear the process handle, and report whether mpv was stopped on purpose."""
        self._mpv_stop_finished.wait()
        with self._process_lock:
            stopped = self._mpv_stop_requested
            self._process = None
            self._mpv_stop_in_progress = False
            self._mpv_stop_finished.set()
        return stopped

    def _abort_mpv(self, process: subprocess.Popen[bytes], wait_error: OSError) -> DisplayError:
        """Stop an mpv process that can no longer be waited on so it does not keep playing unobserved."""
        error = DisplayError(f"Could not wait for mpv to exit: {wait_error}")
        try:
            self._stop_process(process)
        except DisplayError as stop_error:
            error.add_note(f"mpv could not be stopped: {stop_error}")
        return error

    def _read_mpv_diagnostics(self, diagnostics: TextIO) -> str:
        """Read a bounded tail of mpv's diagnostic output."""
        try:
            diagnostics.seek(0)
            return diagnostics.read().strip()[-_MPV_DIAGNOSTIC_LIMIT:]
        except OSError as err:
            raise DisplayError(f"Could not read mpv diagnostics: {err}") from err

    def _start_mpv(self, path: Path, diagnostics: TextIO) -> subprocess.Popen[bytes] | None:
        """Start mpv with fullscreen output, or return None if stop() cancelled the pending playback."""
        with self._process_lock:
            if self._mpv_cancelled:
                return None
            try:
                process = subprocess.Popen(
                    [self._mpv_path, "--fullscreen", "--ontop", "--no-terminal", str(path)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=diagnostics,
                )
            except OSError as err:
                raise DisplayError(f"Could not launch mpv: {err}") from err
            self._mpv_stop_requested = False
            self._mpv_stop_in_progress = False
            self._mpv_stop_finished.set()
            self._process = process
            return process

    def _wait_mpv(self, process: subprocess.Popen[bytes]) -> int:
        """Wait in short intervals so the owner thread and stop() stay responsive."""
        while True:
            try:
                return process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                continue

    def _check_mpv_status(self, return_code: int, detail: str) -> None:
        """Raise an informative error when mpv cannot play the requested video."""
        if return_code != 0:
            suffix = f": {detail}" if detail else ""
            raise DisplayError(f"mpv exited with status {return_code}{suffix}")

    def stop(self) -> None:
        """Request display-loop shutdown and stop or cancel mpv; safe to call from another thread."""
        self._stop_requested = True
        self._stop_process()

    def _stop_process(self, process: subprocess.Popen[bytes] | None = None) -> None:
        """Cancel a pending launch or stop the given (default: active) mpv process unless a stop is already running."""
        target = self._claim_mpv_stop(process)
        if target is None:
            return
        stopped = False
        try:
            stopped = self._stop_mpv(target)
        finally:
            with self._process_lock:
                self._mpv_stop_requested = stopped
                self._mpv_stop_in_progress = False
                self._mpv_stop_finished.set()

    def _claim_mpv_stop(self, process: subprocess.Popen[bytes] | None) -> subprocess.Popen[bytes] | None:
        """Cancel a pending launch, or reserve a running mpv process for this caller to stop."""
        with self._process_lock:
            target = self._process if process is None else process
            if target is None and self._mpv_pending:
                self._mpv_cancelled = True
            if target is None or target.poll() is not None or self._mpv_stop_in_progress:
                return None
            self._mpv_stop_in_progress = True
            self._mpv_stop_finished.clear()
            return target

    def _stop_mpv(self, process: subprocess.Popen[bytes]) -> bool:
        """Terminate mpv and force-kill it if it does not exit promptly."""
        if process.poll() is not None:
            return False
        if not self._terminate_mpv(process):
            return False
        self._wait_or_kill_mpv(process)
        return True

    def _terminate_mpv(self, process: subprocess.Popen[bytes]) -> bool:
        """Request graceful process termination, tolerating a simultaneous normal exit."""
        try:
            process.terminate()
        except OSError as err:
            if process.poll() is None:
                raise DisplayError(f"Could not stop mpv: {err}") from err
            return False
        return True

    def _wait_or_kill_mpv(self, process: subprocess.Popen[bytes]) -> None:
        """Wait briefly for mpv, then kill and reap it if it ignores termination."""
        try:
            process.wait(timeout=_MPV_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._kill_mpv(process)
            self._wait_for_mpv(process)
        except OSError as err:
            raise DisplayError(f"Could not wait for mpv to stop: {err}") from err

    def _kill_mpv(self, process: subprocess.Popen[bytes]) -> None:
        """Force-terminate an mpv process that did not stop in time."""
        if process.poll() is not None:
            return
        try:
            process.kill()
        except OSError as err:
            if process.poll() is None:
                raise DisplayError(f"Could not force-stop mpv: {err}") from err

    def _wait_for_mpv(self, process: subprocess.Popen[bytes]) -> None:
        """Reap mpv after a forced stop."""
        try:
            process.wait()
        except OSError as err:
            raise DisplayError(f"Could not wait for mpv to stop: {err}") from err

    def cleanup(self) -> None:
        """Stop playback and release the image, renderer, window, and SDL resources."""
        if not self._started:
            return
        self._require_owner()
        try:
            self.stop()
        finally:
            self._cleanup_resources()

    def _cleanup_resources(self) -> None:
        """Release SDL resources even if hiding the window or freeing an image fails."""
        try:
            self.end_showing()
        finally:
            try:
                self._clear_image()
            finally:
                self._destroy_sdl_resources()

    def _destroy_sdl_resources(self) -> None:
        """Destroy the renderer and window and reset SDL lifecycle state."""
        if self._renderer is not None:
            self._api.SDL_DestroyRenderer(self._renderer)
            self._renderer = None
        if self._window is not None:
            self._api.SDL_DestroyWindow(self._window)
            self._window = None
        self._api.SDL_Quit()
        self._started, self._owner_thread = False, None
        self._showing, self._on_touch = False, None
        self._stop_requested = False
        self._touch_state, self._active_finger = TouchState(), None
