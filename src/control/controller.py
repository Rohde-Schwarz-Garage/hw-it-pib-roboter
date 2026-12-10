"""Example of passing validated application configuration to a backend."""

from __future__ import annotations

from control.config import AppConfig, get_config
from control.hardware.camera import Camera, CameraConfig
from control.hardware.microphone import AudioConfig, LedConfig, Microphone, ReSpeakerUsbDevice, SounddeviceBackend
from control.hardware.servos import ServoController
from control.hardware.speaker import Speaker


def _configured_speaker(config: AppConfig) -> Speaker:
    """Build the speaker using the validated speech settings."""
    speech_config = config.speech
    tts_config = speech_config["tts"]
    piper_config = speech_config["piper"]
    speaker_config = speech_config["speaker"]
    language = str(tts_config["language"])
    model_name_key = "german_model_name" if language == "de" else "english_model_name"
    speaker = Speaker(
        source=str(tts_config["source"]),
        language=language,
        model_dir=str(piper_config["model_directory"]),
        model=str(piper_config[model_name_key]).strip() or None,
        max_text_length=int(speaker_config["max_text_length"]),
        synthesis_timeout_s=float(speaker_config["synthesis_timeout_s"]),
    )
    speaker.set_volume(int(speaker_config["default_volume_percent"]))
    return speaker


def _configured_servos(config: AppConfig) -> ServoController:
    """Build the servo adapter using the validated motor settings."""
    ros_config = config.motors["ros"]
    limits = {
        name: (float(limit.min_deg), float(limit.max_deg)) for name, limit in config.servo_limits.items() if name in config.configured_servo_names
    }
    return ServoController(
        servo_names=config.servo_names,
        configured_servo_names=config.configured_servo_names,
        limits=limits,
        timeout_s=float(ros_config["servo_timeout_s"]),
        max_age_s=float(ros_config["feedback_max_age_s"]),
    )


def _configured_camera(config: AppConfig) -> Camera:
    """Build the camera using the validated capture and output settings."""
    settings = config.camera["camera"]
    device_id_value = settings["device_id"]
    camera_config = CameraConfig(
        width=int(settings["width"]),
        height=int(settings["height"]),
        fps=float(settings["fps"]),
        jpeg_quality=int(settings["jpeg_quality"]),
        keyframe_interval=int(settings["keyframe_interval"]),
        device_id=None if device_id_value is None else str(device_id_value),
    )
    return Camera(
        config=camera_config,
        snapshot_directory=str(settings["snapshot_directory"]),
        recording_directory=str(settings["recording_directory"]),
        snapshot_timeout_s=float(settings["snapshot_timeout_s"]),
        usb_restart_timeout_s=float(settings["usb_restart_timeout_s"]),
    )


def _configured_microphone(config: AppConfig) -> Microphone:
    """Build the microphone adapters from validated capture, USB, and LED settings."""
    settings = config.microphone
    capture = settings["capture"]
    usb = settings["usb"]
    led = settings["led"]
    audio_config = AudioConfig(
        sample_rate_hz=int(capture["sample_rate_hz"]),
        channel_count=int(capture["channel_count"]),
        block_size_frames=int(capture["block_size_frames"]),
        device_name=str(capture["device_name"]),
    )
    led_config = LedConfig(
        zero_deg_led_index=int(led["zero_deg_led_index"]),
        clockwise=bool(led["clockwise"]),
        wakeup_color=(
            int(led["wakeup_red"]),
            int(led["wakeup_green"]),
            int(led["wakeup_blue"]),
        ),
    )
    return Microphone(
        backend=SounddeviceBackend(audio_config),
        usb_device=ReSpeakerUsbDevice(str(usb["device_path"])),
        led_config=led_config,
    )


class RobotController:
    """Pass validated application settings to hardware adapters."""

    def __init__(self) -> None:
        """Load validated settings and create configured hardware adapters."""
        self._config: AppConfig = get_config()
        self._speaker = _configured_speaker(self._config)
        self._camera = _configured_camera(self._config)
        self._microphone = _configured_microphone(self._config)
        self._servos = _configured_servos(self._config)

    @property
    def config(self) -> AppConfig:
        """Return the validated configuration currently held by this example."""
        return self._config

    @property
    def servos(self) -> ServoController:
        """Return the configured ROS servo adapter."""
        return self._servos

    @property
    def speaker(self) -> Speaker:
        """Return the speaker configured from the validated application settings."""
        return self._speaker

    @property
    def camera(self) -> Camera:
        """Return the camera configured from the validated application settings."""
        return self._camera

    @property
    def microphone(self) -> Microphone:
        """Return the microphone configured from the validated application settings."""
        return self._microphone

    def close(self) -> None:
        """Stop speech, release camera and microphone resources, and close the servo adapter."""
        self._speaker.stop()
        self._camera.off()
        self._microphone.close()
        self._servos.close()

    def __enter__(self) -> RobotController:
        """Return this controller for use in a with statement."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the servo adapter when leaving a with statement."""
        self.close()
