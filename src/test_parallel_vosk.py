"""Hardware-free tests for segmented, multiprocess microphone recognition."""

# ruff: noqa: E402, PLR0915

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
import types
import unittest
from multiprocessing.queues import Queue
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np

if sys.platform == "win32":
    sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

from control.hardware.microphone import AudioBackend, AudioConfig, CapturedAudio, Microphone, MicrophoneError, ReSpeakerUsbDevice
from control.hardware.stt import _vosk_worker
from control.hardware.stt._vosk_worker import RecognitionTask, WorkerMessage, _send
from control.hardware.stt.parallel_vosk import ParallelVoskSession, _RecognitionPool, _UtteranceSegmenter
from control.hardware.stt.vosk_speech_to_text import VoskSpeechToText


def _test_worker(_path: str, _sample_rate: int, tasks: Queue[RecognitionTask], output: Queue[WorkerMessage]) -> None:
    _send(output, "ready", os.getpid())
    while True:
        task = tasks.get()
        marker = int.from_bytes(task.audio, "little")
        time.sleep(0.2 if marker == 0 else 0.01)
        _send(output, "result", task.identifier, f"{marker}:{os.getpid()}")


def _failing_worker(_path: str, _sample_rate: int, _tasks: Queue[RecognitionTask], output: Queue[WorkerMessage]) -> None:
    _send(output, "error", -1, "model load failed")


class ParallelVoskTests(unittest.TestCase):
    """Cover segmentation, ordering, overload, errors, and process ownership."""

    def _pool(self, max_results: int = 256) -> _RecognitionPool:
        with patch.object(_RecognitionPool, "_start_workers"):
            pool = _RecognitionPool(Path("unused"), 16000, max_results)
        pool._tasks.close()
        pool._tasks = MagicMock(spec=Queue)
        self.addCleanup(pool.close)
        return pool

    def _engine(self) -> VoskSpeechToText:
        with patch("control.hardware.stt.vosk_speech_to_text._load_model"):
            return VoskSpeechToText(Path("en"), Path("de"))

    def test_silence_does_not_create_utterances(self) -> None:
        """Only speech starts a segment; silence alone never submits work."""
        segmenter = _UtteranceSegmenter(100)
        self.assertEqual(segmenter.accept(np.zeros(1000, dtype=np.int16), False), [])
        self.assertEqual(segmenter.finish(), [])

    def test_speech_ends_after_one_second_of_silence_with_pre_roll(self) -> None:
        """Preserve pre-roll and include trailing silence through the endpoint."""
        segmenter = _UtteranceSegmenter(100)
        segmenter.accept(np.full(50, 1, dtype=np.int16), False)
        segmenter.accept(np.full(50, 2, dtype=np.int16), True)
        self.assertEqual(segmenter.accept(np.zeros(99, dtype=np.int16), False), [])
        segments = segmenter.accept(np.zeros(1, dtype=np.int16), False)
        expected = np.array([1] * 20 + [2] * 50 + [0] * 100, dtype="<i2")
        self.assertEqual(segments, [expected.tobytes()])
        self.assertEqual(segmenter.finish(), [])

    def test_ten_second_limit_preserves_all_frames(self) -> None:
        """Split even oversized blocks at exactly ten seconds without losing samples."""
        segmenter = _UtteranceSegmenter(100)
        audio = np.arange(2500, dtype=np.int16)
        segments = segmenter.accept(audio, True)
        self.assertEqual([len(segment) for segment in segments], [2000, 2000])
        self.assertEqual(b"".join(segments + segmenter.finish()), audio.astype("<i2").tobytes())

    def test_results_wait_for_earlier_utterances(self) -> None:
        """A faster later task must not be published before the first task."""
        pool = self._pool()
        pool.submit(b"first")
        pool.submit(b"second")
        pool._handle_message(WorkerMessage("result", 1, time.monotonic(), "two"))
        self.assertEqual(pool.pop_results(), [])
        pool._handle_message(WorkerMessage("result", 0, time.monotonic(), "one"))
        self.assertEqual(pool.pop_results(), ["one", "two"])

    def test_detected_language_does_not_consume_pending_text(self) -> None:
        """Language queries must work before the caller retrieves a transcript."""
        pool = self._pool()
        with patch("control.hardware.stt.parallel_vosk._RecognitionPool", return_value=pool):
            session = ParallelVoskSession(Path("de"), 16000, "de", lambda: True, 256)
        self.assertIsNone(session.detected_language)
        pool.submit(b"audio")
        pool._handle_message(WorkerMessage("result", 0, time.monotonic(), "hello"))
        self.assertEqual(session.detected_language, "de")
        self.assertEqual([utterance.text for utterance in session.pop_utterances()], ["hello"])

    def test_full_backlog_is_cleared_after_one_second(self) -> None:
        """Clear pending segments without dropping running tasks or blocking result order."""
        pool = self._pool()
        for _ in range(6):
            pool.submit(b"audio")
        with patch("control.hardware.stt.parallel_vosk.time.monotonic", return_value=10.0):
            with self.assertLogs("control.hardware.stt.parallel_vosk", level="WARNING"):
                pool.submit(b"dropped")
        with patch("control.hardware.stt.parallel_vosk.time.monotonic", return_value=11.0):
            with self.assertLogs("control.hardware.stt.parallel_vosk", level="WARNING"):
                pool.submit(b"fresh")
        self.assertEqual([task.identifier for task in pool._pending], [6])
        self.assertEqual(list(pool._order), [0, 1, 6])
        self.assertEqual(pool._running, {0, 1})

    def test_worker_progress_resets_five_second_drain_timeout(self) -> None:
        """Chunk progress, not only complete utterances, prevents a false timeout."""
        pool = self._pool()
        pool._running.add(0)
        pool._last_progress = 10.0
        pool._handle_message(WorkerMessage("progress", 0, 14.0))
        with patch("control.hardware.stt.parallel_vosk.time.monotonic", return_value=18.99):
            pool._check_drain_timeout()
        with patch("control.hardware.stt.parallel_vosk.time.monotonic", return_value=19.0):
            with self.assertRaisesRegex(MicrophoneError, "no progress for 5.0 s"):
                pool._check_drain_timeout()

    def test_worker_failure_is_not_returned_as_empty_success(self) -> None:
        """Surface failed recognition explicitly instead of pretending there was no speech."""
        pool = self._pool()
        with self.assertRaisesRegex(MicrophoneError, "recognizer failed"):
            pool._handle_message(WorkerMessage("error", 0, time.monotonic(), "recognizer failed"))

    def test_worker_joins_vosk_endpoints_and_reports_chunk_progress(self) -> None:
        """One segment can contain several Vosk endpoints without losing their text."""
        recognizer = MagicMock()
        recognizer.AcceptWaveform.side_effect = [True, False]
        recognizer.Result.return_value = '{"text": "first"}'
        recognizer.FinalResult.return_value = '{"text": "second"}'
        output = MagicMock()
        with patch.object(_vosk_worker, "KaldiRecognizer", return_value=recognizer):
            text = _vosk_worker._recognize(MagicMock(), 16000, RecognitionTask(7, bytes(4096)), output)
        self.assertEqual(text, "first second")
        self.assertEqual([call.args[0].kind for call in output.put.call_args_list], ["progress", "progress"])

    def test_two_spawned_workers_return_ordered_results_and_exit(self) -> None:
        """Drain a full backlog plus the final segment through two real processes."""
        with patch("control.hardware.stt.parallel_vosk.run_worker", _test_worker):
            pool = _RecognitionPool(Path("unused"), 16000, 256)
        workers = [worker.pid for worker in pool._workers]
        try:
            for marker in range(6):
                pool.submit(marker.to_bytes(2, "little"))
            results = pool.finish([(6).to_bytes(2, "little")])
            self.assertEqual([int(text.split(":")[0]) for text in results], list(range(7)))
            self.assertEqual(len({text.split(":")[1] for text in results}), 2)
        finally:
            pool.close()
        self.assertFalse(any(child.pid in workers for child in multiprocessing.active_children()))

    def test_cancel_stops_busy_processes(self) -> None:
        """Cancelling active work releases both processes rather than leaving them in the background."""
        with patch("control.hardware.stt.parallel_vosk.run_worker", _test_worker):
            pool = _RecognitionPool(Path("unused"), 16000, 256)
        workers = [worker.pid for worker in pool._workers]
        pool.submit((0).to_bytes(2, "little"))
        pool.close()
        self.assertFalse(any(child.pid in workers for child in multiprocessing.active_children()))

    def test_completed_results_are_bounded_behind_a_slow_first_task(self) -> None:
        """Stop dispatching more work when buffered results reach their configured bound."""
        pool = self._pool(max_results=2)
        pool.submit(b"first")
        pool.submit(b"second")
        pool._handle_message(WorkerMessage("result", 1, time.monotonic(), "two"))
        pool.submit(b"third")
        self.assertEqual(pool._running, {0})
        self.assertEqual(len(pool._pending), 1)
        pool._handle_message(WorkerMessage("result", 0, time.monotonic(), "one"))
        self.assertEqual(pool.pop_results(), ["one", "two"])
        pool.poll()
        self.assertEqual(pool._running, {2})

    def test_startup_failure_cleans_up_processes(self) -> None:
        """Failed model loading must not leave the second worker running."""
        before = {child.pid for child in multiprocessing.active_children()}
        with patch("control.hardware.stt.parallel_vosk.run_worker", _failing_worker):
            with self.assertRaises(MicrophoneError):
                _RecognitionPool(Path("missing"), 16000, 256)
        self.assertEqual({child.pid for child in multiprocessing.active_children()}, before)

    def test_real_vosk_worker_reports_invalid_model_and_exits(self) -> None:
        """The production worker entry point must surface a model load error over IPC."""
        before = {child.pid for child in multiprocessing.active_children()}
        with TemporaryDirectory() as directory:
            with self.assertRaises(MicrophoneError):
                _RecognitionPool(Path(directory), 16000, 256)
        self.assertEqual({child.pid for child in multiprocessing.active_children()}, before)

    def test_finish_flushes_last_segment_and_always_closes_pool(self) -> None:
        """A final utterance needs no trailing silence to be transcribed at finish."""
        with patch("control.hardware.stt.parallel_vosk._RecognitionPool") as pool_class:
            session = ParallelVoskSession(Path("de"), 100, "de", lambda: True, 256)
            session.accept_audio(np.ones(50, dtype=np.int16), True)
            pool_class.return_value.finish.return_value = ["last words"]
            self.assertEqual(session.finish(), "last words")
        pool_class.return_value.finish.assert_called_once_with([np.ones(50, dtype="<i2").tobytes()])
        pool_class.return_value.close.assert_called_once()

    def test_finish_failure_releases_process_pool(self) -> None:
        """A stalled or failed recognition drain must still stop its workers."""
        with patch("control.hardware.stt.parallel_vosk._RecognitionPool") as pool_class:
            session = ParallelVoskSession(Path("de"), 100, "de", lambda: True, 256)
            pool_class.return_value.finish.side_effect = MicrophoneError("no progress")
            with self.assertRaisesRegex(MicrophoneError, "no progress"):
                session.finish()
        pool_class.return_value.close.assert_called_once()

    def test_microphone_uses_parallel_session_and_capture_time_vad(self) -> None:
        """Existing public calls select parallel Vosk and attach VAD before queueing."""
        engine = self._engine()
        backend = MagicMock(spec=AudioBackend)
        backend.config = AudioConfig()
        mic = Microphone(backend=backend, speech_to_text=engine, usb_device=MagicMock(spec=ReSpeakerUsbDevice))
        mic._tuning = MagicMock()
        mic._tuning.is_voice_active.return_value = True
        with patch("control.hardware.stt.parallel_vosk.ParallelVoskSession") as parallel:
            parallel.return_value.is_voice_active.return_value = True
            mic.open()
            try:
                with patch.object(mic, "start_listening"):
                    mic.start_live_transcription(language="de")
                captured = engine.capture_audio(np.ones(10, dtype=np.int16))
                self.assertTrue(captured.voice_active)
                engine.accept_captured_audio(CapturedAudio(captured.samples, False))
                parallel.return_value.accept_audio.assert_called_once_with(captured.samples, False)
                self.assertEqual(parallel.call_args.args[0], Path("de"))
                self.assertEqual(backend.open.call_count, 2)
                with self.assertRaisesRegex(MicrophoneError, "Partial transcripts are unavailable"):
                    engine.get_partial_text()
            finally:
                mic.close()
        parallel.return_value.cancel.assert_called_once()

    def test_direct_streaming_and_one_shot_session_guard_are_preserved(self) -> None:
        """Direct streaming remains sequential; one-shot calls cannot disrupt microphone recognition."""
        engine = self._engine()
        with patch("control.hardware.stt.vosk_speech_to_text._create_recognizer") as recognizer:
            engine.start_session(16000, "de")
            recognizer.assert_called_once()
            engine.cancel_session()
        with patch("control.hardware.stt.parallel_vosk.ParallelVoskSession"):
            engine.start_microphone_session(16000, "de", lambda: True)
            with self.assertRaisesRegex(MicrophoneError, "already active"):
                engine.transcribe(np.zeros(10, dtype=np.int16), 16000)
            engine.cancel_session()

    def test_microphone_streaming_mode_recognizes_blocks_without_processes(self) -> None:
        """Streaming microphone sessions pass blocks to one recognizer and expose partials."""
        with patch("control.hardware.stt.vosk_speech_to_text._load_model"):
            engine = VoskSpeechToText(Path("en"), Path("de"), mode="streaming")
        recognizer = MagicMock()
        recognizer.AcceptWaveform.side_effect = [False, True]
        recognizer.PartialResult.return_value = '{"partial": "hello"}'
        recognizer.Result.return_value = '{"text": "hello there"}'
        recognizer.FinalResult.return_value = '{"text": "goodbye"}'
        with (
            patch("control.hardware.stt.vosk_speech_to_text._create_recognizer", return_value=recognizer) as create,
            patch("control.hardware.stt.parallel_vosk.ParallelVoskSession") as parallel,
        ):
            self.assertFalse(engine.start_microphone_session(16000, "de", lambda: False))
            block = np.array([1, 2], dtype=np.int16)
            engine.accept_captured_audio(engine.capture_audio(block))
            self.assertEqual(engine.get_partial_text(), "hello")
            engine.accept_captured_audio(engine.capture_audio(block))
            self.assertEqual([utterance.text for utterance in engine.pop_final_utterances()], ["hello there"])
            self.assertEqual(engine.finish_session(), "goodbye")
            self.assertEqual(recognizer.AcceptWaveform.call_count, 2)
            create.assert_called_once()
            parallel.assert_not_called()

    def test_invalid_microphone_mode_is_rejected_before_models_load(self) -> None:
        """Reject invalid mode values without loading large models."""
        with patch("control.hardware.stt.vosk_speech_to_text._load_model") as load:
            with self.assertRaisesRegex(ValueError, "Unsupported microphone recognition mode"):
                VoskSpeechToText(Path("en"), Path("de"), mode="invalid")  # type: ignore[arg-type]
        load.assert_not_called()

    def test_microphone_facade_streams_and_finishes_recognition(self) -> None:
        """Public microphone calls use streaming mode without sampling VAD or starting a pool."""
        with patch("control.hardware.stt.vosk_speech_to_text._load_model"):
            engine = VoskSpeechToText(Path("en"), Path("de"), mode="streaming")
        recognizer = MagicMock()
        recognizer.AcceptWaveform.return_value = True
        recognizer.Result.return_value = '{"text": "hello"}'
        recognizer.FinalResult.return_value = '{"text": ""}'
        backend = MagicMock(spec=AudioBackend)
        backend.config = AudioConfig(channel_count=1)
        release_read = threading.Event()
        read_started = threading.Event()
        self.addCleanup(release_read.set)

        def read(_frames: int) -> np.ndarray:
            read_started.set()
            release_read.wait(2)
            time.sleep(0.01)
            return np.ones((1, 1), dtype=np.int16)

        backend.read.side_effect = read
        microphone = Microphone(backend=backend, speech_to_text=engine, usb_device=MagicMock(spec=ReSpeakerUsbDevice))
        microphone._tuning = MagicMock()
        with (
            patch("control.hardware.stt.vosk_speech_to_text._create_recognizer", return_value=recognizer),
            patch("control.hardware.stt.parallel_vosk.ParallelVoskSession") as parallel,
        ):
            microphone.open()
            try:
                microphone.start_live_transcription(language="de")
                self.assertTrue(read_started.wait(1))
                release_read.set()
                deadline = time.monotonic() + 2
                utterances = []
                while not utterances and time.monotonic() < deadline:
                    utterances = microphone.pop_live_utterances()
                    time.sleep(0.01)
                self.assertTrue(utterances)
                self.assertTrue(all(utterance.text == "hello" for utterance in utterances))
                microphone.finish_live_transcription()
                parallel.assert_not_called()
                microphone._tuning.is_voice_active.assert_not_called()
            finally:
                microphone.close()


if __name__ == "__main__":
    unittest.main()
