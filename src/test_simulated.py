"""Hardware-free pib tests. Run directly or add test methods for new scenarios."""

import subprocess
import sys
import unittest
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter_ns

from control.hardware.simulated import MotorPowerOffError, SimulatedRobot


def _race_servos() -> None:
    """Make two threads command the same joints in opposite order."""
    robot = SimulatedRobot()
    joints = ("elbow_right", "wrist_right")
    for joint in joints:
        robot.servos[joint].set_limits(-30, 30)
    robot.ssr.ensure_off()
    robot.ssr.turn_on(timeout_ms=60000)
    ready = Barrier(2)

    def move(pair: tuple[str, str]) -> None:
        for angle in range(-30, 31):
            ready.wait()
            robot.servos.move_many({pair[0]: angle, pair[1]: -angle})

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(move, (joints, (joints[1], joints[0]))))


def _run_together(ready: Barrier, operation: Callable[[], object]) -> None:
    ready.wait()
    operation()


def _device_race_round(robot: SimulatedRobot, pool: ThreadPoolExecutor) -> None:
    events: list[bool] = []
    robot.button.on_state_changed(events.append)
    operations = (
        robot.button.press, robot.button.press, robot.camera.snapshot, robot.microphone.record,
        partial(robot.speaker.say, "Hello!"), partial(robot.display.show_image, "face.jpg"), robot.ssr.is_on,
        partial(robot.servos.move_many, {"elbow_right": 10, "wrist_right": -10}),
        partial(robot.servos.move_many, {"wrist_right": 20, "elbow_right": -20}),
    )
    ready = Barrier(len(operations))
    for result in [pool.submit(_run_together, ready, op) for op in operations]:
        result.result()
    robot.button.release()
    if events != [True, False]:
        raise AssertionError(f"Concurrent presses should produce one press and release, got {events}")
    pose = (robot.servos["elbow_right"].get_position(), robot.servos["wrist_right"].get_position())
    if pose not in ((10, -10), (-20, 20)):
        raise AssertionError(f"Concurrent moves left a mixed pose: {pose}")


def _race_all_devices() -> None:
    robot = SimulatedRobot()
    robot.camera.on()
    robot.microphone.open()
    robot.display.startup()
    for name in ("elbow_right", "wrist_right"):
        robot.servos[name].set_limits(-30, 30)
    robot.ssr.ensure_off()
    robot.ssr.turn_on(timeout_ms=60000)
    with ThreadPoolExecutor(max_workers=9) as pool:
        for _ in range(100):
            _device_race_round(robot, pool)


class SimulatedRobotTests(unittest.TestCase):
    """Run each scenario with a fresh simulated robot."""

    def setUp(self) -> None:
        """Create devices without connecting to hardware."""
        self.robot = SimulatedRobot()

    def _check_isolated(self, scenario: Callable[[], None]) -> None:
        name = scenario.__name__
        try:
            result = subprocess.run(
                [sys.executable, "-c", f"from test_simulated import {name}; {name}()"],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self.fail(f"{name} did not terminate within 10 seconds (possible deadlock)")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_concurrent_servo_moves_terminate(self) -> None:
        """Fail if the workers hang or the isolated simulation exits with an error."""
        self._check_isolated(_race_servos)

    def test_simultaneous_device_operations(self) -> None:
        """Check button events and whole-arm poses after simultaneous device operations."""
        self._check_isolated(_race_all_devices)

    def test_wave_and_greet(self) -> None:
        """Move multiple joints, greet, and verify power-off blocks further motion."""
        servos = self.robot.servos
        pose = {"shoulder_right_vertical": 20, "elbow_right": 25, "wrist_right": 15}
        for name in pose:
            servos[name].set_limits(-30, 30)
        self.robot.ssr.ensure_off()
        self.robot.ssr.turn_on(timeout_ms=5000)
        servos.move_many(pose)
        self.robot.speaker.say("Hello!")
        self.robot.ssr.turn_off()
        with self.assertRaises(MotorPowerOffError):
            servos.move_many(dict.fromkeys(pose, 0))
        self.assertEqual({name: servos[name].get_position() for name in pose}, pose)

    def _capture_on_press(self) -> list[bytes | None]:
        self.robot.camera.on()
        photos: list[bytes | None] = []

        def capture(pressed: bool) -> None:
            if pressed:
                photos.append(self.robot.camera.snapshot().jpeg)

        self.robot.button.on_state_changed(capture)
        return photos

    def test_button_triggers_one_photo(self) -> None:
        """Holding the button should not capture a second snapshot."""
        photos = self._capture_on_press()
        self.robot.camera.jpeg = b"fixture frame"
        self.robot.button.press()
        self.robot.button.press()
        self.robot.button.release()
        self.assertEqual(photos, [self.robot.camera.jpeg])

    def test_second_press_captures_fresh_photo(self) -> None:
        """Releasing and pressing again captures the next frame, not the previous one."""
        photos = self._capture_on_press()
        for frame in (b"frame A", b"frame B"):
            self.robot.camera.jpeg = frame
            self.robot.button.press()
            self.robot.button.release()
        self.assertEqual(photos, [b"frame A", b"frame B"])

    def _enable_arm(self) -> None:
        for joint in ("shoulder_right_vertical", "elbow_right"):
            self.robot.servos[joint].set_limits(-30, 30)
        self.robot.ssr.ensure_off()
        self.robot.ssr.turn_on(timeout_ms=1000)

    def _arm_position(self) -> tuple[float, float]:
        servos = self.robot.servos
        return servos["shoulder_right_vertical"].get_position(), servos["elbow_right"].get_position()

    def test_power_expires_mid_wave(self) -> None:
        """Accept a pose before the relay deadline but reject the next pose at expiry."""
        now = 0.0
        self.robot.ssr.clock = lambda: now
        self._enable_arm()
        now = 0.999
        self.robot.servos.move_many({"shoulder_right_vertical": 10, "elbow_right": 20})
        now = 1.0
        with self.assertRaises(MotorPowerOffError):
            self.robot.servos.move_many({"shoulder_right_vertical": -10, "elbow_right": -20})
        self.assertEqual(self._arm_position(), (10, 20))

    def test_invalid_elbow_rejects_whole_pose(self) -> None:
        """An invalid second target must not apply the valid first one."""
        self._enable_arm()
        self.robot.servos.move_many({"shoulder_right_vertical": 10, "elbow_right": 20})
        with self.assertRaisesRegex(ValueError, "elbow_right.*outside limits"):
            self.robot.servos.move_many({"shoulder_right_vertical": -10, "elbow_right": 31})
        self.assertEqual(self._arm_position(), (10, 20))

    def test_robots_keep_independent_state(self) -> None:
        """Motor power, joint positions and button handlers belong to one robot."""
        other = SimulatedRobot()
        events: list[bool] = []
        other.button.on_state_changed(events.append)
        self._enable_arm()
        self.robot.servos["elbow_right"].move(15)
        self.robot.button.press()
        self.assertFalse(other.ssr.is_on())
        self.assertEqual(other.servos["elbow_right"].get_position(), 0)
        self.assertEqual(events, [])
        other.button.press()
        self.assertEqual(events, [True])

    def test_closed_microphone_does_not_create_file(self) -> None:
        """A recording requested after close must fail without leaving a WAV file."""
        self.robot.microphone.open()
        self.robot.microphone.close()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "closed.wav"
            with self.assertRaisesRegex(RuntimeError, "Microphone is closed"):
                self.robot.microphone.record_to_file(path, duration_s=0.25)
            self.assertFalse(path.exists())

    def test_arm_rejects_out_of_bounds_moves(self) -> None:
        """Report the offending joint and leave it at its last valid position."""
        elbow = self.robot.servos["elbow_right"]
        elbow.set_limits(-30, 30)
        self.robot.ssr.ensure_off()
        self.robot.ssr.turn_on(timeout_ms=5000)
        elbow.move(15)
        for angle in (-31, 31):
            with self.subTest(angle=angle):
                with self.assertRaisesRegex(ValueError, rf"elbow_right: {angle}\.0 outside limits \(-30\.0, 30\.0\)"):
                    elbow.move(angle)
                self.assertEqual(elbow.get_position(), 15)

    def _time_preview_frame(self, path: Path, fixture: bytes) -> float:
        self.robot.camera.jpeg = fixture
        with redirect_stdout(StringIO()) as log:
            start = perf_counter_ns()
            jpeg = self.robot.camera.snapshot().jpeg
            if jpeg is None:
                self.fail("Snapshot did not contain frame bytes")
            path.write_bytes(jpeg)
            self.robot.display.show_image(path)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
        self.assertEqual(path.read_bytes(), fixture)
        self.assertIn(f"[SIM] Displaying JPEG: {path.name}", log.getvalue().splitlines())
        return elapsed_ms

    def test_snapshot_preview_delay(self) -> None:
        """Forward successive fixture frames to the simulated display and time each handoff."""
        self.robot.camera.on()
        self.addCleanup(self.robot.camera.off)
        self.robot.display.startup()
        self.addCleanup(self.robot.display.cleanup)
        with TemporaryDirectory() as directory:
            delays = [self._time_preview_frame(Path(directory) / f"{i}.jpg", bytes([i])) for i in range(10)]
        print(f"[SIM] Snapshot to display call ({len(delays)} frames, includes file write): mean {mean(delays):.3f} ms, max {max(delays):.3f} ms")

    def test_record_and_play_wav(self) -> None:
        """Record a short simulated WAV and hand it to the simulated speaker."""
        self.robot.microphone.open()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            self.robot.microphone.record_to_file(path, duration_s=0.25)
            with wave.open(str(path), "rb") as audio:
                self.assertEqual(audio.getnframes(), audio.getframerate() // 4)
            self.robot.speaker.play(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
