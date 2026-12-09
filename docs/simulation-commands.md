# pib simulator: Python command reference

These commands control the [simulator](../src/control/hardware/simulated.py), not the physical robot. Each `SimulatedRobot` instance owns its devices and state. No ROS, Docker, or hardware is required. For the real robot, see the [physical hardware reference](pib-hardware.md).

## Quick start

Run the [test scenarios](../src/test_simulated.py) from the repository root with Python 3.12 or newer:

```powershell
python .\src\test_simulated.py
```

To try individual commands, start `python` in the `src` directory:

```python
from control.hardware.simulated import SimulatedRobot

robot = SimulatedRobot()
robot.button.on_state_changed(print)
robot.button.press()    # Prints True.
robot.button.release()  # Prints False.
```

Use the device in each heading as the prefix: `press()` under `robot.button` means `robot.button.press()`. Names without parentheses are attributes.

## RGB button: `robot.button`

| Method | Effect or return value |
|---|---|
| `press()` / `release()` | Press or release the button. It starts released. |
| `is_pressed()` | Return the current button state as a `bool`. |
| `on_state_changed(callback)` | Replace the handler. Only a state change triggers `callback(True)` or `callback(False)`. Unlike the physical button, the simulator runs the callback synchronously on the calling thread. |
| `set_color(red, green, blue)` / `get_color()` | Set the LED color (0 to 255 per channel) or read it as an RGB tuple. Initially `(0, 0, 0)`. |
| `turn_off()` | Turn off the LED without changing the pressed state. |

## Camera: `robot.camera`

| Method or attribute | Effect or return value |
|---|---|
| `on()` / `off()` / `is_on()` | Enable snapshots, disable them, or check the current state. The camera starts off. |
| `jpeg` | Writable test image data (`bytes`), initially `None`. The simulator does not generate an image. |
| `snapshot(timeout_s=2.0)` | Return a `SimulatedSnapshot` immediately. Raises `RuntimeError` if the camera is off, or `TimeoutError` if it is on and the timeout is not positive. |

**Result:** `photo = robot.camera.snapshot()` has read-only attributes `photo.message` (the console message) and `photo.jpeg` (the test bytes at capture time, or `None`).

## Microphone: `robot.microphone`

| Method or attribute | Effect or return value |
|---|---|
| `open()` / `close()` / `is_open` | Enable recording, disable it, or check the state. `is_open` is a property, not a method. The microphone starts closed. |
| `wav` | Writable WAV test data (`bytes`), initially `None`. |
| `transcript` | Writable text for simulated speech recognition. Defaults to `"[SIM] Speech recognized"`. |
| `record()` | Return a `SimulatedRecording` in memory without creating a file. |
| `record_to_file(path, duration_s, channels=(0,))` | Write to a `pathlib.Path`. If `wav` is set, copy its bytes unchanged; otherwise write silence as 16-bit, 16 kHz PCM. Duration must be positive and finite. Supply at least one channel index from 0 to 5. |
| `transcribe(max_duration_s, silence_timeout_s=1.0)` | Return `transcript` without waiting or recognizing speech. Both timeouts must be positive. |

All three capture methods require an open microphone. **Result:** `clip = robot.microphone.record()` has read-only attributes `clip.message` (the console message) and `clip.wav` (test bytes or `None`).

## Speaker: `robot.speaker`

| Method | Effect or return value |
|---|---|
| `say(text, priority=0)` | Print text to the console without generating speech. |
| `play(path, priority=0)` | Announce an existing `.wav` or `.mp3` file. Checks the extension and existence but does not play audio. |

`priority` has no effect in the simulator.

## Display: `robot.display`

| Method | Effect or return value |
|---|---|
| `startup()` / `cleanup()` | Enable or disable the display. It starts disabled. |
| `show_image(path)` | Announce a JPEG (`.jpg` or `.jpeg`), PNG, or GIF on the console. |
| `play_video(path)` | Announce an MP4 on the console. |

Both media commands require an active display. Unlike the speaker, the display only checks the extension; the file need not exist.

## Motor power relay: `robot.ssr`

| Method or attribute | Effect or return value |
|---|---|
| `ensure_off()` | Establish a known OFF state. Required before enabling power for the first time. |
| `turn_on(*, timeout_ms)` | Enable simulated power or renew the timer. Pass `timeout_ms` by keyword as an integer from 1 to 4,294,967,295. |
| `turn_off()` | Turn off power immediately and clear the timer. |
| `get_timer_remaining_ms()` / `is_on()` | Return remaining milliseconds (rounded up) or the power state. After expiry these return `0` and `False`, respectively. |
| `clock` | Replaceable zero-argument function returning seconds; defaults to `time.monotonic`. Set it before enabling power to control time in a test. |

## Servos: `robot.servos`

| Operation or attribute | Effect or return value |
|---|---|
| `robot.servos[name]` | Return a `SimulatedServo` for one joint or finger group. Unknown names raise `KeyError`. |
| `robot.servos.move_many(targets_deg)` | Set several targets from a `{name: angle}` mapping. All targets are validated before any position changes. Empty mappings and overlapping targets are rejected. |
| `servo.name` | Read-only joint or group name, where `servo` is the handle from `robot.servos[name]`. |
| `servo.set_limits(min_deg, max_deg)` | Set inclusive angle limits in degrees. Group limits can only narrow existing member limits. |
| `servo.get_limits()` | Return `(min_deg, max_deg)`, or `None` if any member is unconfigured. For groups, return the common range; raise `RuntimeError` if the ranges do not intersect. |
| `servo.move(angle_deg)` | Set the stored angle immediately. Requires configured limits and simulated motor power. |
| `servo.get_position()` | Return the stored angle in degrees (initially `0.0`). Groups have no single position and raise `ValueError`. |

**Joint names:** Use `head_turn`, `head_tilt`, or replace `S` with `left` or `right` in `shoulder_S_vertical`, `shoulder_S_horizontal`, `upper_arm_S_rotation`, `elbow_S`, `lower_arm_S_rotation`, `wrist_S`, `thumb_S_opposition`, `thumb_S_stretch`, `index_S`, `middle_S`, `ring_S`, and `pinky_S`. `fingers_left` and `fingers_right` each move five stretch joints, excluding thumb opposition.

**Simulation-only example:** If simulated power is off or its timer has expired, an otherwise valid move raises `MotorPowerOffError` and leaves the previous position unchanged.

```python
servo = robot.servos["wrist_right"]
servo.set_limits(-30, 30)
robot.ssr.ensure_off()
robot.ssr.turn_on(timeout_ms=1000)
try:
    servo.move(10)
    print(servo.get_position())  # 10.0
finally:
    robot.ssr.turn_off()
```
