"""Silence-delimited, ordered Vosk recognition across two spawned processes."""

from __future__ import annotations

import logging
import multiprocessing
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from pathlib import Path
from queue import Empty

import numpy as np

from control.hardware.microphone import Language, MicrophoneError, Utterance
from control.hardware.stt._vosk_worker import RecognitionTask, WorkerMessage, run_worker

_logger: logging.Logger = logging.getLogger(__name__)
_WORKER_COUNT: int = 2
_MAX_PENDING_SEGMENTS: int = 4
_NO_PROGRESS_TIMEOUT_S: float = 5.0
_STARTUP_TIMEOUT_S: float = 120.0


class _UtteranceSegmenter:
    """Keep 200 ms of pre-roll and split speech at silence or exactly ten seconds."""

    def __init__(self, sample_rate_hz: int) -> None:
        self._max_bytes = sample_rate_hz * 10 * 2
        self._silence_frames = sample_rate_hz
        self._pre_roll_bytes = round(sample_rate_hz * 0.2) * 2
        self._pre_roll = bytearray()
        self._audio = bytearray()
        self._silent_frames = 0

    def accept(self, audio: np.ndarray, voice_active: bool) -> list[bytes]:
        frames = np.ascontiguousarray(audio, dtype="<i2").tobytes()
        if not voice_active and not self._audio:
            self._pre_roll.extend(frames)
            del self._pre_roll[: max(0, len(self._pre_roll) - self._pre_roll_bytes)]
            return []
        self._silent_frames = 0 if voice_active else self._silent_frames + len(audio)
        self._audio.extend(self._pre_roll)
        self._pre_roll.clear()
        self._audio.extend(frames)
        segments = self._split_full_segments()
        if self._silent_frames >= self._silence_frames:
            segments.extend(self.finish())
        return segments

    def _split_full_segments(self) -> list[bytes]:
        segments: list[bytes] = []
        while len(self._audio) >= self._max_bytes:
            segments.append(bytes(self._audio[: self._max_bytes]))
            del self._audio[: self._max_bytes]
        return segments

    def finish(self) -> list[bytes]:
        segments = [bytes(self._audio)] if self._audio else []
        self._audio.clear()
        self._silent_frames = 0
        return segments


class _RecognitionPool:
    """Bound work, track worker progress, and publish results in capture order."""

    def __init__(self, model_path: Path, sample_rate_hz: int, max_results: int) -> None:  # noqa: PLR0915
        context = multiprocessing.get_context("spawn")
        self._tasks: Queue[RecognitionTask] = context.Queue(maxsize=_WORKER_COUNT)
        self._output: Queue[WorkerMessage] = context.Queue()
        self._workers: list[BaseProcess] = []
        self._pending: deque[RecognitionTask] = deque()
        self._running: set[int] = set()
        self._order: deque[int] = deque()
        self._results: dict[int, str] = {}
        self.recognized_text: bool = False
        self._max_results = max_results
        self._next_identifier = 0
        self._full_since: float | None = None
        self._last_progress = time.monotonic()
        try:
            self._start_workers(context, model_path, sample_rate_hz)
        except BaseException:
            self.close()
            raise

    def _start_workers(self, context: BaseContext, model_path: Path, sample_rate_hz: int) -> None:
        for _ in range(_WORKER_COUNT):
            worker = context.Process(target=run_worker, args=(str(model_path), sample_rate_hz, self._tasks, self._output), daemon=True)
            worker.start()
            self._workers.append(worker)
        self._wait_until_ready()

    def _wait_until_ready(self) -> None:
        ready: set[int] = set()
        deadline = time.monotonic() + _STARTUP_TIMEOUT_S
        while len(ready) < _WORKER_COUNT:
            self._check_workers()
            if time.monotonic() >= deadline:
                raise MicrophoneError("Parallel Vosk workers did not load their models within 120 seconds.")
            message = self._receive(timeout_s=0.1)
            if message is not None:
                self._check_message_error(message)
                if message.kind != "ready":
                    raise MicrophoneError(f"Unexpected worker startup message: {message.kind}.")
                ready.add(message.identifier)

    def submit(self, audio: bytes) -> None:
        self.poll()
        if not self._make_room():
            return
        identifier = self._next_identifier
        self._next_identifier += 1
        self._pending.append(RecognitionTask(identifier, audio))
        self._order.append(identifier)
        self._full_since = None
        self._dispatch()

    def _make_room(self) -> bool:
        if len(self._pending) < _MAX_PENDING_SEGMENTS:
            return True
        now = time.monotonic()
        if self._full_since is None:
            self._full_since = now
            _logger.warning("Parallel transcription backlog is full; dropping incoming utterance.")
            return False
        if now - self._full_since < 1.0:
            return False
        self._discard_pending()
        return True

    def _discard_pending(self) -> None:
        dropped = len(self._pending)
        for task in self._pending:
            self._order.remove(task.identifier)
        self._pending.clear()
        _logger.warning("Parallel transcription backlog remained full for one second; discarded %d pending utterances.", dropped)

    def _dispatch(self) -> None:
        while self._pending and self._can_dispatch():
            task = self._pending.popleft()
            self._tasks.put_nowait(task)
            self._running.add(task.identifier)
            self._full_since = None

    def _can_dispatch(self) -> bool:
        return len(self._running) < _WORKER_COUNT and len(self._running) + len(self._results) < self._max_results

    def _receive(self, timeout_s: float = 0.0) -> WorkerMessage | None:
        try:
            return self._output.get(timeout=timeout_s) if timeout_s else self._output.get_nowait()
        except Empty:
            return None

    def _check_workers(self) -> None:
        for worker in self._workers:
            if worker.exitcode is not None:
                raise MicrophoneError(f"Vosk worker {worker.pid} exited unexpectedly with code {worker.exitcode}.")

    @staticmethod
    def _check_message_error(message: WorkerMessage) -> None:
        if message.kind == "error":
            raise MicrophoneError(f"Parallel Vosk recognition failed:\n{message.text}")

    def _handle_message(self, message: WorkerMessage) -> None:
        self._check_message_error(message)
        if message.kind not in ("progress", "result") or message.identifier not in self._running:
            raise MicrophoneError(f"Unexpected parallel Vosk worker message: {message.kind}, {message.identifier}.")
        self._last_progress = max(self._last_progress, message.timestamp)
        if message.kind == "result":
            self._running.remove(message.identifier)
            self._results[message.identifier] = message.text
            self.recognized_text = self.recognized_text or bool(message.text)

    def poll(self) -> None:
        message = self._receive()
        while message is not None:
            self._handle_message(message)
            message = self._receive()
        self._check_workers()
        self._dispatch()

    def pop_results(self) -> list[str]:
        self.poll()
        results: list[str] = []
        while self._order and self._order[0] in self._results:
            results.append(self._results.pop(self._order.popleft()))
        return results

    def finish(self, final_segments: list[bytes]) -> list[str]:
        self._last_progress = time.monotonic()
        next_warning = self._last_progress + 5.0
        results: list[str] = []
        while final_segments or self._pending or self._running:
            results.extend(self.pop_results())
            if final_segments and len(self._pending) < _MAX_PENDING_SEGMENTS:
                self.submit(final_segments.pop(0))
            self._check_drain_timeout()
            if time.monotonic() >= next_warning:
                _logger.warning("Waiting for parallel transcription; %d utterances unfinished.", len(self._pending) + len(self._running))
                next_warning = time.monotonic() + 5.0
            time.sleep(0.05)
        return results + self.pop_results()

    def _check_drain_timeout(self) -> None:
        if self._running and time.monotonic() - self._last_progress >= _NO_PROGRESS_TIMEOUT_S:
            raise MicrophoneError("Parallel transcription workers made no progress for 5.0 s.")

    def close(self) -> None:
        with ExitStack() as cleanup:
            for queue in (self._tasks, self._output):
                cleanup.callback(queue.close)
                cleanup.callback(queue.cancel_join_thread)
            for worker in self._workers:
                cleanup.callback(self._stop_worker, worker)
        self._workers.clear()

    @staticmethod
    def _stop_worker(worker: BaseProcess) -> None:
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=2.0)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=2.0)
        if worker.is_alive():
            raise MicrophoneError(f"Could not stop Vosk worker {worker.pid}.")
        worker.close()


class ParallelVoskSession:
    """Segment microphone audio and recognize independent utterances in parallel."""

    def __init__(self, model_path: Path, sample_rate_hz: int, language: Language, is_voice_active: Callable[[], bool], max_results: int) -> None:
        """Start the worker pool for one microphone session and selected language."""
        self._segmenter = _UtteranceSegmenter(sample_rate_hz)
        self._language = language
        self._is_voice_active = is_voice_active
        self._pool = _RecognitionPool(model_path, sample_rate_hz, max_results)

    @property
    def detected_language(self) -> Language | None:
        """Report recognized speech without requiring callers to pop its transcript."""
        return self._language if self._pool.recognized_text else None

    def is_voice_active(self) -> bool:
        """Sample the ReSpeaker VAD on the capture thread."""
        return self._is_voice_active()

    def accept_audio(self, audio: np.ndarray, voice_active: bool | None = None) -> None:
        """Segment each captured block using the ReSpeaker's speech activity flag."""
        speech = self.is_voice_active() if voice_active is None else voice_active
        for segment in self._segmenter.accept(audio, speech):
            self._pool.submit(segment)
        self._pool.poll()

    def pop_utterances(self) -> list[Utterance]:
        """Return finished utterances in their original recording order."""
        return self._utterances(self._pool.pop_results())

    def finish(self) -> str:
        """Submit the unfinished segment, drain workers, and release all processes."""
        try:
            results = self._pool.finish(self._segmenter.finish())
            return " ".join(utterance.text for utterance in self._utterances(results))
        finally:
            self._pool.close()

    def cancel(self) -> None:
        """Discard unfinished work and stop all recognition processes."""
        self._pool.close()

    def _utterances(self, results: list[str]) -> list[Utterance]:
        return [Utterance(text, self._language) for text in results if text]
