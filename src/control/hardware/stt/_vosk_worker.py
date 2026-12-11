"""Spawn-safe Vosk worker; no microphone or USB devices are imported here."""

from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass
from multiprocessing.queues import Queue

from vosk import KaldiRecognizer, Model

_CHUNK_BYTES: int = 2048


@dataclass(frozen=True)
class RecognitionTask:
    """One bounded mono int16 recording to recognize."""

    identifier: int
    audio: bytes


@dataclass(frozen=True)
class WorkerMessage:
    """Worker readiness, progress, final text, or an explicit failure."""

    kind: str
    identifier: int
    timestamp: float
    text: str = ""


def _send(output: Queue[WorkerMessage], kind: str, identifier: int, text: str = "") -> None:
    output.put(WorkerMessage(kind, identifier, time.monotonic(), text))


def _result_text(payload: str) -> str:
    result = json.loads(payload)
    if not isinstance(result, dict):
        raise ValueError("Vosk returned an invalid recognition result.")
    text = result.get("text", "")
    return text.strip() if isinstance(text, str) else ""


def _recognize(model: Model, sample_rate_hz: int, task: RecognitionTask, output: Queue[WorkerMessage]) -> str:
    recognizer = KaldiRecognizer(model, sample_rate_hz)
    parts: list[str] = []
    for offset in range(0, len(task.audio), _CHUNK_BYTES):
        if recognizer.AcceptWaveform(task.audio[offset : offset + _CHUNK_BYTES]):
            parts.append(_result_text(recognizer.Result()))
        _send(output, "progress", task.identifier)
    parts.append(_result_text(recognizer.FinalResult()))
    return " ".join(part for part in parts if part)


def run_worker(model_path: str, sample_rate_hz: int, tasks: Queue[RecognitionTask], output: Queue[WorkerMessage]) -> None:
    """Load one selected-language model and recognize tasks until terminated."""
    identifier = -1
    try:
        model = Model(model_path)
        _send(output, "ready", os.getpid())
        while True:
            task = tasks.get()
            identifier = task.identifier
            text = _recognize(model, sample_rate_hz, task, output)
            _send(output, "result", identifier, text)
    except Exception:
        _send(output, "error", identifier, traceback.format_exc())
