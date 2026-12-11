# Physical pib hardware: Python command reference

These adapters control the **physical robot**. There is no shared `robot` object: import the adapter for each device from `control.hardware`. The package and the device drivers must be available on the robot. For hardware-free development, see the [simulator reference](simulation-commands.md).

This example opens the camera, reads its device ID, and releases it without saving an image:

```python
from control.hardware.camera import Camera

with Camera() as camera:
    print(camera.get_device_id())
```

Each table lists public methods and attributes on an instance of the named class. Parentheses distinguish a method such as `is_on()` from a property such as `is_open`. Parameters after `*` must be passed by keyword.

## RGB button

[`control.hardware.buttons`](../src/control/hardware/buttons.py): `RgbLedButton(uid, ipcon)` takes the button's UID and a connected Tinkerforge `IPConnection`.

| Method | Effect or return value |
|---|---|
| `is_pressed()` | Return `True` while the button is pressed. |
| `on_state_changed(callback)` | Call `callback(True)` on press and `callback(False)` on release. The callback runs on the driver thread; queue an event for the display thread rather than updating the screen directly. |
| `set_color(red, green, blue)` | Set the LED color. Each channel ranges from 0 to 255. |
| `get_color()` | Return the configured `(red, green, blue)` tuple. |
| `turn_off()` | Turn off the button LED only. |

## Camera (OAK-D Lite)

[`control.hardware.camera`](../src/control/hardware/camera.py): `Camera(config=None, path=None)` does not open the device until `on()` is called. A `with Camera() as camera:` block handles `on()` and `off()`. No other process may hold the USB camera.

| Method | Effect or return value |
|---|---|
| `on()` / `off()` | Start capture or release the device. `off()` also ends an active recording. |
| `is_on()` / `is_recording()` | Check whether the camera is on or recording, respectively. |
| `get_state()` | Return a `CameraState`: `OFF`, `ON`, `RECORDING`, or `FAULT`. |
| `snapshot(timeout_s=2.0)` | Capture a new JPEG as an in-memory `Snapshot`, even during video recording. |
| `set_path(path)` / `get_path()` | Set or read the save directory as a `Path`. `None` means no directory is configured. |
| `recording_start()` / `recording_end()` | Start or finish an H.264 recording. Both return the file path. Set a save directory first. |
| `get_recording_path()` / `get_recording_started_at()` | Return the active recording's path or start time, respectively; otherwise `None`. |
| `get_recorded_frames()` / `get_dropped_frames()` | Return the number of frames written or lost during the active recording. |
| `get_recording_error()` | Read the last unreported recording error without clearing it, or return `None`. |
| `get_device_id()` / `get_chip_temperature_c()` | Read the connected camera's ID or average chip temperature in degrees Celsius. |
| `get_config()` / `set_config(config)` | Read or replace the entire `CameraConfig`. |
| `get_resolution()` / `set_resolution(width, height)` | Read or set `(width, height)` in pixels. |
| `get_fps()` / `set_fps(fps)` | Read or set the frame rate in frames per second. |
| `get_jpeg_quality()` / `set_jpeg_quality(quality)` | Read or set JPEG quality (1 to 100). |
| `get_keyframe_interval()` / `set_keyframe_interval(frames)` | Read or set the number of frames between H.264 keyframes. |
| `get_device_selector()` / `set_device_selector(device_id)` | Read or set the preferred device ID. `None` selects the first available camera. |

**Configuration:** `CameraConfig` fields default to `width=1280`, `height=720`, `fps=30.0`, `jpeg_quality=80`, `keyframe_interval=30`, and `device_id=None`. Changing the configuration while the camera is on restarts the pipeline. Configuration cannot change during video recording.

**Snapshot:** `photo = camera.snapshot()` exposes `jpeg` (bytes), `width`, `height`, `sequence_number`, `received_at`, and `directory`. Only `photo.save()` writes the next available `photo<N>.jpg` and returns its `Path`.

## Display and touch input

[`control.hardware.display`](../src/control/hardware/display.py): `Display(*, mpv_path="mpv")`. Handle the SDL window and input on the thread that calls `startup()`.

| Method | Effect or return value |
|---|---|
| `startup()` | Initialize SDL and create a hidden fullscreen window. |
| `start_showing(on_touch=None)` / `end_showing()` | Show the window and optionally register `callback(TouchState)`, or hide it and unregister the callback. |
| `add_clickable_area(x, y, width, height, callback)` | Register a rectangle in window coordinates. Pressing it calls `callback()`. |
| `clear_clickable_areas()` | Remove all registered click targets. |
| `show_image(path)` | Display a local PNG, JPEG, or animated GIF. |
| `update()` | Process input and render one frame. Call repeatedly in the display loop; exit when it returns `False`. |
| `play_video(path)` | Play a local MP4 fullscreen with mpv. Blocks until playback finishes or is stopped. |
| `stop()` | Request that the loop and video playback stop. May be called from another thread. |
| `cleanup()` | Stop playback and release the window, renderer, and SDL resources. |

**Properties:** `is_showing`, `is_touched`, `touch_x`, `touch_y`, and `touch_state`. The `TouchState` object has `is_pressed`, `x`, and `y` fields. Unknown coordinates are `None`.

## Microphone, speech recognition, and LED ring (ReSpeaker)

[`control.hardware.microphone`](../src/control/hardware/microphone.py): `Microphone(backend=None, speech_to_text=None, wake_word_detector=None, usb_device=None, led_config=None)`. The audio input device supplies samples; direction sensing and LEDs use USB (`/dev/respeaker` by default). `with Microphone() as mic:` opens and closes both.

| Method or property | Effect or return value |
|---|---|
| `open()` / `close()` / `is_open` | Open the devices, release them, or check whether they are open. |
| `record_to_file(path, duration_s, channels=(0,))` | Write the selected channels to a WAV file (`path` is a `pathlib.Path`). Channel 0 is processed audio; channels 1 to 4 are the raw microphones. |
| `record_until_silence_to_file(path, max_duration_s, silence_timeout_s=1.0)` | Save the processed channel as WAV until silence or the time limit. |
| `get_volume_dbfs(duration_s=0.5)` / `get_peak_volume_dbfs(duration_s=0.5)` | Measure the RMS or peak level of the raw microphones in dBFS. |
| `get_direction_deg()` / `is_voice_active()` | Read the direction of arrival (0 to 359 degrees) or the chip's voice activity flag (`bool`). |
| `configure_processing(agc, echo_cancellation, noise_suppression)` | Enable or disable automatic gain control, echo cancellation, and noise suppression. |
| `start_listening(callback)` / `stop_listening()` | Deliver processed audio to `callback(block)` on a background thread, or stop the stream and remove listeners. |
| `wait_for_wake_word(timeout_s=None)` | Wait for the configured detector to recognize a wake word; return a `bool`. |
| `transcribe(max_duration_s, silence_timeout_s=1.0)` | Record until silence and return text using the configured recognizer. |
| `start_live_transcription(english_model_path=None, german_model_path=None, on_utterance=None, *, language)` | Start live recognition with `language="en"` or `"de"`. Vosk uses the configured mode; the optional callback receives completed utterances in recording order. |
| `get_live_transcription_partial()` | Return provisional text for engines that support it. Raises `MicrophoneError` for parallel Vosk microphone sessions; use `pop_live_utterances()` instead. |
| `pop_live_utterances()` | Remove and return completed utterances as a list. Each `Utterance` has `text` and `language` fields. |
| `finish_live_transcription()` | End the session and return text not yet retrieved. |
| `get_live_transcription_language()` | Return the language of the last recognized utterance, or `None`. |
| `transcribe_wav(path, english_model_path=None, german_model_path=None)` | Transcribe an existing PCM WAV file. The microphone need not be open. |
| `leds` | Access the device's `LedRing`. |

Select the Vosk microphone mode when constructing the engine:

```python
engine = VoskSpeechToText(english_model_path, german_model_path, mode="streaming")
microphone = Microphone(speech_to_text=engine)
```

`mode="parallel"` opts into parallel recognition. It uses the ReSpeaker speech activity flag sampled alongside each captured block. Speech is segmented after one second of silence or at a maximum of ten seconds, with 200 ms of pre-roll to help preserve speech onsets. Two spawned processes each load the selected language model and independently recognize complete segments. Results are delivered in recording order, even if a later segment finishes first. This adds segmentation delay and resets recognition context at each segment boundary. VAD can still mistake noise for speech; this is not a confidence filter.

`mode="streaming"` is the default. It feeds audio blocks to one recognizer while the person speaks. It supports `get_live_transcription_partial()` and uses Vosk's own endpoint detection, rather than the parallel mode's ReSpeaker segmentation; it does not start the parallel worker processes. Existing callers that omit `mode` now use streaming; specify `mode="parallel"` to retain parallel behavior. Both modes use the same microphone start, polling and finish methods. The setting affects microphone sessions only: direct `VoskSpeechToText.start_session(...)` remains sequential, and one-shot and WAV transcription are unchanged. Custom speech engines keep their existing streaming behavior.

In parallel mode, model loading in the two workers can take time (startup limit: 120 seconds) and requires additional RAM beyond the models already loaded in the parent. The audio backend is restarted after session startup to discard audio accumulated during initialization. Protect executable entry points with `if __name__ == "__main__":` because worker processes use Python's `spawn` start method. Workers are released on finish, cancellation, or session failure, so starting another session loads their models again.

Live transcription processes audio and invokes `on_utterance` on a separate coordination thread. Keep callbacks fast and do not call `finish_live_transcription()` from a callback. Capture uses a bounded queue of 128 blocks (about eight seconds with the default configuration). A full queue logs one warning per saturation episode and drops incoming blocks. If no block can be enqueued for one second after saturation begins, pending blocks are discarded with a warning and the latest block is queued. A successful enqueue resets this timer. Parallel recognition also bounds pending segments to four, plus two active tasks, and bounds buffered results using `max_pending_utterances`. If that segment backlog remains saturated for one second across submissions, pending segments are cleared with a warning so new audio can enter; already running tasks are not interrupted. Discarded audio is lost. Buffers cannot compensate for recognition that is consistently slower than real time.

Finishing stops capture and drains audio blocks. Parallel mode then submits any unfinished speech segment and waits for ordered recognition results; streaming mode finalizes its recognizer. Waiting logs a warning about every five seconds. The drain timeout is five seconds without progress; captured-block processing and parallel worker recognition chunks provide progress in their respective drain stages, so total finishing time can be longer. Cancellation retains the separate two-second coordination-thread shutdown timeout, and child processes are explicitly terminated and joined during cleanup.

**LED ring:** Call these methods on `mic.leds`. `wakeup(direction_deg)` indicates a direction; `listen()`, `think()`, `speak()`, and `spin()` display patterns. `set_color(rgb)` takes **one RGB tuple** with values from 0 to 255. `set_brightness(brightness)` accepts 0 to 31. `off()` turns the ring off.

### Microphone configuration and lower-level interfaces

Use `Microphone` for ordinary recording. The following interfaces are available for custom audio sources, recognizers, and listeners:

| Class or interface | Public methods and attributes |
|---|---|
| `AudioConfig` | `sample_rate_hz=16000`, `channel_count=6`, `block_size_frames=1024`, `device_name="ReSpeaker 4 Mic Array"`. |
| `LedConfig` | `zero_deg_led_index=0`, `clockwise=True`, `wakeup_color=(0, 0, 255)`. |
| `AudioBackend` / `SounddeviceBackend(config)` | Read the `config` property; call `open()`, `read(frame_count)` (audio blocks as a NumPy array), and `close()`. |
| `ReSpeakerUsbDevice(device_path="/dev/respeaker", timeout_ms=8000)` | `open()`, `close()`, `control_read(request, value, index, length)`, and `control_write(request, value, index, data)` provide direct USB access. |
| `ReSpeakerTuning(device)` | `read_parameter(name)`, `write_parameter(name, value)`, `get_direction_deg()`, `is_voice_active()`, `set_agc_enabled(enabled)`, `set_echo_cancellation_enabled(enabled)`, `set_noise_suppression_enabled(enabled)`. |
| `LedRing(device, config=None)` | Same LED methods as `mic.leds`. |
| `AudioRecorder(backend, tuning)` | `record(duration_s)` and `record_until_silence(max_duration_s, silence_timeout_s)` return all channels as a NumPy array. |
| `AudioStream(backend)` | Manage callbacks with `add_listener(callback)`, `remove_listener(callback)`, and `clear_listeners()`. `start()` begins capture. `stop(timeout_s=2.0)` returns `True` if the stream has stopped, or `False` if it is still running after the timeout. Read status from `is_running` and `error`. |
| `WakeWordDetector` | `process(chunk)` returns `True` on detection; `reset()` clears the detector state. |
| `SpeechToText` | `transcribe(audio, sample_rate_hz)` converts mono audio to text. |
| `StreamingSpeechToText` | `start_session(sample_rate_hz, language)`, `accept_audio(audio)`, `get_partial_text()`, `pop_final_utterances()`, `finish_session()`, `cancel_session()`, `get_detected_language()`, `transcribe_wav(path)`. Microphone integration calls `start_microphone_session(sample_rate_hz, language, is_voice_active)`, `capture_audio(audio)`, and `accept_captured_audio(block)`; their defaults preserve sequential streaming. |

The [Vosk adapter](../src/control/hardware/stt/vosk_speech_to_text.py), `VoskSpeechToText(english_model_path, german_model_path, max_pending_utterances=256, *, mode="streaming")`, loads local models and provides both `transcribe(...)` and the streaming methods listed above. Its parallel implementation and workers live in the [stt package](../src/control/hardware/stt). Import the adapter with `from control.hardware.stt.vosk_speech_to_text import VoskSpeechToText`; it is not re-exported by the microphone module. The old `control.hardware.vosk_speech_to_text` module has been removed. Audio helper functions in the microphone module: `compute_rms_dbfs(samples)`, `compute_peak_dbfs(samples)`, and `save_wav(path, audio, sample_rate_hz)`.

## Speaker and text-to-speech

[`control.hardware.speaker`](../src/control/hardware/speaker.py): `Speaker(engine=None)` defaults to a German eSpeak NG voice and the default PortAudio output.

| Method | Effect or return value |
|---|---|
| `play(path, priority=0)` | Play a local WAV file synchronously. |
| `say(text, priority=0)` | Synthesize text and speak it synchronously. |
| `skip()` / `stop()` | Skip only the current output, or stop it and cancel queued requests. |
| `set_tts_source(source, language=None, *, model_dir=None, model=None)` | Select `"espeak-ng"` or `"piper"`. Optionally specify the Piper model. |
| `get_tts_source()` / `get_tts_language()` | Read the configured engine or language. |
| `set_volume(volume_percent)` / `get_volume()` | Set or read the global output volume as a percentage. |

For `play()` and `say()`, `priority` must be a nonnegative integer. Among queued requests, higher values play first; requests with the same priority play in arrival order. A higher-priority request does not interrupt the active clip.

**Direct playback:** `SoundDevicePlayer().play(clip, cancel=None)` plays an `AudioClip` synchronously; `stop()` requests cancellation. `AudioClip.wav_bytes` holds the WAV data.

The [TTS package](../src/control/hardware/tts/__init__.py) provides `create_tts_engine(source, language="de", model_dir=None, model=None)`, `EspeakEngine(language="de")`, and `PiperEngine(language, model_dir, model=None)`. Both engines implement `TtsEngine`: read `source` and `language`, or call `synthesize_cancellable(text, cancel)` to get an `AudioClip`. Shared [helper functions](../src/control/hardware/tts/common.py): `normalize_tts_language(language)`, `raise_if_cancelled(cancel)`, `encode_pcm(channels, rate, frames)`, `wait_for_process(process, cancel)`, `terminate_process(process)`, `read_tts_frames(reader)`, and `read_tts_output(path)`.

## Servos (ROS 2)

[`control.hardware.servos`](../src/control/hardware/servos.py): `ServoController(*, timeout_s=4.0, max_age_s=1.0)` requires the robot's ROS 2 environment, generated `datatypes`, and a reachable motor backend. The controller does not enable motor power.

| Operation or attribute | Effect or return value |
|---|---|
| `controller[name]` | Return a `Servo` for a logical name. Equivalent to `Servo(controller, name)`. |
| `controller.move_many(targets_deg)` | Validate the entire mapping of names to target angles, then send all targets as one trajectory point. |
| `controller.close()` | Release ROS resources. `with ServoController() as controller:` handles cleanup. **Closing does not stop the motors.** |
| `servo.name` | Logical servo name (property). |
| `servo.set_limits(min_deg, max_deg)` / `servo.get_limits()` | Set or read measured, inclusive limits in degrees. Unconfigured limits read as `None`. Limits are kept only in memory. |
| `servo.move(angle_deg)` | Request a target within configured limits. Success means the backend accepted the command, not that the joint reached its target. |
| `servo.get_position()` | Read a fresh measured position in degrees. Missing or stale data raises `TimeoutError`. |
| `servo.get_current()` | Return a fresh current magnitude from the backend (nominally mA; the unit is unverified for Feetech servos). Raises `TimeoutError` if fresh feedback is unavailable before the timeout. |

**Joint names:** `SERVO_NAMES` maps individual logical joint names to ROS names. Use `head_turn`, `head_tilt`, or replace `S` with `left` or `right` in `shoulder_S_vertical`, `shoulder_S_horizontal`, `upper_arm_S_rotation`, `elbow_S`, `lower_arm_S_rotation`, `wrist_S`, `thumb_S_opposition`, `thumb_S_stretch`, `index_S`, `middle_S`, `ring_S`, and `pinky_S`. `SERVO_GROUPS` contains `fingers_left` and `fingers_right`, each covering five stretch joints but not thumb opposition. Read position and current from individual joints only.

**On the physical robot:** Use measured joint limits. Limits do not prevent collisions. A submitted command may still execute after a timeout; do not retry blindly.

## Motor power relay (SSR)

[`control.hardware.ssr`](../src/control/hardware/ssr.py): `MotorPowerSwitch(uid, ipcon)` controls a Solid State Relay Bricklet 2.0. The caller owns the connected Tinkerforge `IPConnection`.

| Method | Effect or return value |
|---|---|
| `ensure_off()` | Command OFF and confirm by reading the Bricklet state. Call at startup and after every reconnect. Reestablish the state after a failed switching command. |
| `turn_on(*, timeout_ms)` | Enable the output for a limited time or renew the timer. Call `ensure_off()` successfully first. The caller must separately authorize motion and choose a timeout based on the required stopping time. |
| `turn_off()` | Turn the output off and cancel the timer. |
| `is_on()` | Return the reported output state. **This is not a measurement of motor supply voltage.** |
| `get_timer_remaining_ms()` | Return milliseconds remaining, or `0` if no timer is running. |
| `set_timer_expired_callback(callback)` | On timer expiry, pass the new output state to the callback. `None` unregisters it. Switching off manually does not trigger it. |
| `get_identity()` / `get_chip_temperature()` | Read the Bricklet identity or approximate chip temperature in degrees Celsius. |

The adapter does not enforce motion authorization and is not a substitute for overcurrent protection or a hardware emergency stop.
