#!/usr/bin/env python3
"""Warm full-screen DramaBox chat UI."""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from prompt_toolkit import Application
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame, TextArea

@dataclass
class SessionSettings:
    voice_ref: str | None
    cfg_scale: float
    stg_scale: float
    duration_multiplier: float
    ref_duration: float
    seed: int
    watermark: bool
    autoplay: bool
    output_dir: str


@dataclass
class SessionState:
    transcript: list[str] = field(default_factory=list)
    busy: bool = True
    warming: bool = True
    status_message: str = "Warming models..."
    progress_completed: int = 0
    progress_total: int = 0
    last_output: str | None = None
    player_process: subprocess.Popen[bytes] | None = None
    server: Any | None = None
    auto_rescale_for_cfg: Any | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class TranscriptLogHandler(logging.Handler):
    def __init__(self, app: "InteractiveChatApp"):
        super().__init__()
        self._app = app
        self._last_message = ""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record).strip()
        except Exception:
            message = record.getMessage().strip()
        if not message or message == self._last_message:
            return
        self._last_message = message
        self._app._append_stream("stderr", message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive warm DramaBox session")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--gemma-backend", default=None, choices=["auto", "torch", "mlx"])
    parser.add_argument("--voice-sample", default=None, help="Optional voice reference used for each prompt.")
    parser.add_argument("--cfg-scale", type=float, default=2.5)
    parser.add_argument("--stg-scale", type=float, default=1.5)
    parser.add_argument("--duration-multiplier", type=float, default=1.1)
    parser.add_argument("--ref-duration", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="output/interactive")
    parser.add_argument("--play", dest="play", action="store_true", help="Auto-play generated audio (default).")
    parser.add_argument("--no-play", dest="play", action="store_false", help="Disable auto-play.")
    parser.add_argument("--no-watermark", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--bnb-4bit", dest="bnb_4bit", action="store_true")
    parser.add_argument("--no-bnb-4bit", dest="bnb_4bit", action="store_false")
    parser.set_defaults(play=True, bnb_4bit=None)
    return parser.parse_args()


def detect_player() -> list[str] | None:
    if shutil.which("afplay"):
        return ["afplay"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    if shutil.which("paplay"):
        return ["paplay"]
    if shutil.which("aplay"):
        return ["aplay"]
    return None


def build_output_path(output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    fd, tmp_path = tempfile.mkstemp(prefix=f"dramabox-{timestamp}-", suffix=".wav", dir=output_dir)
    os.close(fd)
    return tmp_path


def format_settings(settings: SessionSettings) -> str:
    return "\n".join(
        [
            "Settings",
            f"  voice: {settings.voice_ref or 'none'}",
            f"  cfg/stg: {settings.cfg_scale} / {settings.stg_scale}",
            f"  duration x: {settings.duration_multiplier}",
            f"  seed: {settings.seed}",
            f"  watermark: {'on' if settings.watermark else 'off'}",
            f"  autoplay: {'on' if settings.autoplay else 'off'}",
            f"  output: {settings.output_dir}",
        ]
    )


def help_text() -> str:
    return "\n".join(
        [
            "Commands",
            "  /help                Show help",
            "  /show                Show current settings",
            "  /voice /path.wav     Set a reusable voice reference",
            "  /voice clear         Clear the current voice reference",
            "  /replay              Replay the last generated clip",
            "  /quit                Exit the session",
        ]
    )


class InteractiveChatApp:
    def __init__(self, args: argparse.Namespace, settings: SessionSettings):
        self.args = args
        self.settings = settings
        self.state = SessionState()
        self._previous_warning_hook = warnings.showwarning
        self._log_handler = TranscriptLogHandler(self)
        self._install_runtime_hooks()

        self.output_area = TextArea(
            text="",
            read_only=True,
            focusable=False,
            scrollbar=True,
            line_numbers=False,
            wrap_lines=True,
        )
        self.progress_control = FormattedTextControl(text=self._progress_text)
        self.progress_window = Window(
            content=self.progress_control,
            wrap_lines=True,
            dont_extend_height=True,
            height=4,
        )
        self.input_area = TextArea(
            height=3,
            prompt="You > ",
            multiline=False,
            wrap_lines=True,
            scrollbar=False,
        )

        self.kb = self._build_key_bindings()
        self.application = Application(
            layout=Layout(
                HSplit(
                    [
                        Frame(self.output_area, title="DramaBox"),
                        Frame(self.progress_window, title="Progress", height=5),
                        Frame(self.input_area, title="Chat"),
                    ]
                )
            ),
            key_bindings=self.kb,
            full_screen=True,
            mouse_support=True,
            style=self._style(),
        )
        self.application.layout.focus(self.input_area)

        self._append_system("DramaBox interactive session")
        self._append_system("The input box stays fixed at the bottom while output streams above it.")
        self._append_system(format_settings(self.settings))
        self._append_system(help_text())
        self.application.invalidate()

    def _style(self) -> Style:
        return Style.from_dict(
            {
                "frame.border": "#5f87ff",
                "frame.label": "bold #ff5fd7",
            }
        )

    def _build_key_bindings(self) -> KeyBindings:
        kb = KeyBindings()

        @kb.add("enter")
        def _submit(_event) -> None:
            self._handle_submit()

        @kb.add("c-c")
        @kb.add("c-q")
        def _quit(_event) -> None:
            self._shutdown_player()
            self.application.exit()

        return kb

    def _install_runtime_hooks(self) -> None:
        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        self._log_handler.setFormatter(logging.Formatter("%(message)s"))
        root_logger.addHandler(self._log_handler)
        root_logger.setLevel(logging.WARNING)

        for name in ("transformers", "huggingface_hub", "torch", "urllib3"):
            logging.getLogger(name).setLevel(logging.WARNING)

        def _showwarning(
            message: warnings.WarningMessage | str,
            category: type[Warning],
            filename: str,
            lineno: int,
            file: Any | None = None,
            line: str | None = None,
        ) -> None:
            self._append_stream("stderr", warnings.formatwarning(message, category, filename, lineno, line).strip())

        warnings.showwarning = _showwarning

    def _timestamp(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _append_message(self, speaker: str, body: str) -> None:
        with self.state.lock:
            self.state.transcript.append(f"[{self._timestamp()}] {speaker}\n{body}")
            text = "\n\n".join(self.state.transcript)
        self.output_area.buffer.set_document(Document(text=text, cursor_position=len(text)), bypass_readonly=True)
        self.application.layout.focus(self.input_area)
        self.application.invalidate()

    def _append_system(self, body: str) -> None:
        self._append_message("DramaBox", body)

    def _append_user(self, body: str) -> None:
        self._append_message("You", body)

    def _append_stream(self, source: str, body: str) -> None:
        label = "Log" if source == "stdout" else "Warning"
        self._append_message(label, body)

    def _progress_bar(self, completed: int, total: int, width: int = 24) -> str:
        if total <= 0:
            return "░" * width
        filled = min(width, int(width * completed / max(total, 1)))
        return "█" * filled + "░" * (width - filled)

    def _progress_text(self) -> str:
        with self.state.lock:
            message = self.state.status_message
            completed = self.state.progress_completed
            total = self.state.progress_total
            warming = self.state.warming
            busy = self.state.busy
            last_output = self.state.last_output

        lines = [message]
        if total > 0:
            lines.append(f"[{self._progress_bar(completed, total)}] {completed}/{total}")
        else:
            lines.append("[Ready]" if not busy else "[Working]")

        if warming:
            lines.append("Loading Gemma, transformer, conditioner, decoder, and vocoder...")
        elif busy:
            lines.append("Generation is running. Logs stay in the transcript above.")
        else:
            lines.append("Ready. Enter sends. Use /help for commands.")

        if last_output:
            lines.append(f"Last output: {last_output}")

        return "\n".join(lines)

    def _set_status(self, message: str, completed: int = 0, total: int = 0) -> None:
        with self.state.lock:
            self.state.status_message = message
            self.state.progress_completed = completed
            self.state.progress_total = total
        self.application.layout.focus(self.input_area)
        self.application.invalidate()

    def _handle_submit(self) -> None:
        raw = self.input_area.text.strip()
        if not raw:
            return

        if self.state.busy and not raw.startswith("/"):
            self._append_system("Still busy with the current generation. Wait until the progress panel returns to Ready.")
            return

        self.input_area.buffer.set_document(Document(text="", cursor_position=0), bypass_readonly=True)

        if raw.startswith("/"):
            self._handle_command(raw)
            return

        self._append_user(raw)
        self._start_generation(raw)

    def _handle_command(self, raw: str) -> None:
        parts = shlex.split(raw)
        if not parts:
            return

        cmd = parts[0].lower()
        if cmd in {"/quit", "/exit"}:
            self._shutdown_player()
            self.application.exit()
            return
        if cmd == "/help":
            self._append_system(help_text())
            return
        if cmd == "/show":
            self._append_system(format_settings(self.settings))
            return
        if cmd == "/voice":
            if len(parts) < 2 or parts[1].lower() in {"clear", "none", "off"}:
                self.settings.voice_ref = None
                self._append_system("Voice reference cleared.")
                return
            voice_path = os.path.expanduser(parts[1])
            if not os.path.exists(voice_path):
                self._append_system(f"Voice reference not found: {voice_path}")
                return
            self.settings.voice_ref = voice_path
            self._append_system(f"Voice reference set: {voice_path}")
            return
        if cmd == "/replay":
            if not self.state.last_output or not os.path.exists(self.state.last_output):
                self._append_system("No generated clip to replay yet.")
                return
            self._play_audio(self.state.last_output)
            return

        self._append_system(f"Unknown command: {cmd}\n\n{help_text()}")

    def _start_generation(self, prompt: str) -> None:
        with self.state.lock:
            self.state.busy = True
            self.state.status_message = "Preparing generation..."
            self.state.progress_completed = 0
            self.state.progress_total = 0
        self.application.layout.focus(self.input_area)
        self.application.invalidate()

        worker = threading.Thread(target=self._generation_worker, args=(prompt,), daemon=True)
        worker.start()

    def _on_progress(self, event: dict[str, object]) -> None:
        stage = str(event.get("stage", "working"))
        message = str(event.get("message", stage.replace("_", " ").title()))
        if stage == "denoise_step":
            completed = int(event.get("completed", 0))
            total = int(event.get("total", 30))
            self._set_status(f"{message}", completed=completed, total=total)
            return
        if stage == "denoise_start":
            total = int(event.get("total", 30))
            self._set_status(message, completed=0, total=total)
            return
        self._set_status(message)

    def _generation_worker(self, prompt: str) -> None:
        output_path = build_output_path(self.settings.output_dir)
        started = time.time()
        try:
            assert self.state.server is not None
            self.state.server.generate_to_file(
                prompt=prompt,
                output=output_path,
                voice_ref=self.settings.voice_ref,
                cfg_scale=self.settings.cfg_scale,
                stg_scale=self.settings.stg_scale,
                duration_multiplier=self.settings.duration_multiplier,
                ref_duration=self.settings.ref_duration,
                seed=self.settings.seed,
                watermark=self.settings.watermark,
                progress_callback=self._on_progress,
            )
            elapsed = time.time() - started
            with self.state.lock:
                self.state.last_output = output_path
                self.state.busy = False
                self.state.warming = False
            self._set_status("Ready.")
            auto_rescale = self.state.auto_rescale_for_cfg or (lambda _cfg: 0.0)
            self._append_system(
                "\n".join(
                    [
                        "Generation complete",
                        f"  saved: {output_path}",
                        f"  elapsed: {elapsed:.1f}s",
                        f"  rescale: {auto_rescale(self.settings.cfg_scale):.2f}",
                    ]
                )
            )
            if self.settings.autoplay:
                self._play_audio(output_path)
        except Exception as exc:
            with self.state.lock:
                self.state.busy = False
                self.state.warming = False
            self._set_status("Ready.")
            self._append_system(f"Generation failed: {exc}")

    def _shutdown_player(self) -> None:
        with self.state.lock:
            proc = self.state.player_process
            self.state.player_process = None
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def _play_audio(self, path: str) -> None:
        player = detect_player()
        if player is None:
            self._append_system(f"Generated audio at {path}. No system audio player was found.")
            return

        self._shutdown_player()
        proc = subprocess.Popen(
            [*player, path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self.state.lock:
            self.state.player_process = proc
        self._append_system(f"Playing {Path(path).name}")

    def _warm_server_worker(self) -> None:
        try:
            from huggingface_hub.utils import disable_progress_bars
            from inference_server import TTSServer, auto_rescale_for_cfg

            disable_progress_bars()
            server = TTSServer(
                device=self.args.device,
                dtype=self.args.dtype,
                compile_model=not self.args.no_compile,
                bnb_4bit=self.args.bnb_4bit,
                cache_dir=self.args.cache_dir,
                gemma_backend=self.args.gemma_backend,
            )
            with self.state.lock:
                self.state.server = server
                self.state.auto_rescale_for_cfg = auto_rescale_for_cfg
                self.state.busy = False
                self.state.warming = False
            self._set_status("Ready.")
            self._append_system(
                f"Ready. device={server.device} dtype={server.dtype} gemma_backend={server.gemma_backend}"
            )
        except Exception as exc:
            with self.state.lock:
                self.state.busy = False
                self.state.warming = False
            self._set_status("Warmup failed.")
            self._append_system(f"Warmup failed: {exc}")

    def run(self) -> None:
        warm_thread = threading.Thread(target=self._warm_server_worker, daemon=True)
        warm_thread.start()
        self.application.run()


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    args = parse_args()
    logging.getLogger().setLevel(logging.WARNING)

    settings = SessionSettings(
        voice_ref=os.path.expanduser(args.voice_sample) if args.voice_sample else None,
        cfg_scale=args.cfg_scale,
        stg_scale=args.stg_scale,
        duration_multiplier=args.duration_multiplier,
        ref_duration=args.ref_duration,
        seed=args.seed,
        watermark=not args.no_watermark,
        autoplay=args.play,
        output_dir=args.output_dir,
    )

    if settings.voice_ref and not os.path.exists(settings.voice_ref):
        raise FileNotFoundError(f"Voice reference not found: {settings.voice_ref}")

    app = InteractiveChatApp(args=args, settings=settings)
    app.run()


if __name__ == "__main__":
    main()
