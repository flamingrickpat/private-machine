"""Keep process diagnostics in the agent home and record stalled threads.

One process owns one UTF-8 log file with a formatter that names the UTC time,
the process, and the Python thread. Native crash traces and unhandled thread or
process exceptions go into the same file, so a stopped session leaves one
artifact to read.

:func:`configure_logging` installs the handler and hooks that had to be
replaced, and :func:`close_logging` restores them. The module keeps that state,
so call it once per process, at startup and after every worker stopped.
:func:`join_thread` reports a stuck thread's stack instead of waiting silently,
and :func:`exit_after_repeated_signal` dumps and exits when a second stop signal
arrives during a wedged shutdown.
"""
from __future__ import annotations

from pm.utils.operating_system import OperatingSystem
from pm.utils.llm_validation import ErrorFormatter
from collections.abc import Callable
import faulthandler
import logging
from pathlib import Path
import sys
import threading
import traceback
from datetime import datetime, timezone
from types import TracebackType

#: The owned log handler, the hooks it replaced, and the levels it changed.
#: The hooks return ``object`` because the interpreter ignores a hook's result.
_HANDLER: logging.FileHandler | None = None
_THREAD_HOOK: Callable[[threading.ExceptHookArgs], object] | None = None
_EXCEPTION_HOOK: Callable[[type[BaseException], BaseException, TracebackType | None], object] | None = None
_FAULTS_WERE_ENABLED = False
_LEVELS: dict[str, int] = {}


def configure_logging(home: Path) -> Path:
    """Open one UTF-8 log per process under ``home/logs``.

    Each line includes UTC time, process ID, Python thread ID, and thread name.
    Native crash traces use the same file. File errors stop startup.
    """
    global _HANDLER, _THREAD_HOOK, _EXCEPTION_HOOK, _FAULTS_WERE_ENABLED
    if _HANDLER is not None:
        close_logging()
    directory = Path(home) / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"runtime_{stamp}_{OperatingSystem.process_id()}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    formatter = ErrorFormatter(
        "%(asctime)s.%(msecs)03dZ %(levelname)s pid=%(process)d thread=%(thread)d "
        "[%(threadName)s] %(name)s: %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    import time
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    logging.getLogger().addHandler(handler)
    for name in ("pm", "workflows"):
        _LEVELS[name] = logging.getLogger(name).level
        logging.getLogger(name).setLevel(logging.DEBUG)
    _HANDLER = handler
    _THREAD_HOOK = threading.excepthook
    _EXCEPTION_HOOK = sys.excepthook

    def thread_error(args: threading.ExceptHookArgs) -> None:
        """Record an unhandled thread exception, then run the previous hook."""
        logging.getLogger(__name__).error("Unhandled thread error thread=%s", args.thread.name,
                                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        if _THREAD_HOOK is not None:
            _THREAD_HOOK(args)

    def process_error(kind: type[BaseException], error: BaseException,
                      trace: TracebackType | None) -> None:
        """Record an unhandled main-thread exception, then run the previous hook."""
        logging.getLogger(__name__).error("Unhandled process error", exc_info=(kind, error, trace))
        if _EXCEPTION_HOOK is not None:
            _EXCEPTION_HOOK(kind, error, trace)

    threading.excepthook = thread_error
    sys.excepthook = process_error
    _FAULTS_WERE_ENABLED = faulthandler.is_enabled()
    faulthandler.enable(file=handler.stream, all_threads=True)
    logging.getLogger(__name__).info("Process started log=%s native_thread=%s", path, threading.get_native_id())
    return path


def close_logging() -> None:
    """Flush and close the owned handler after all application workers stop."""
    global _HANDLER, _THREAD_HOOK, _EXCEPTION_HOOK
    if _HANDLER is None:
        return
    global _STALL_STOP
    if _STALL_STOP is not None:
        _STALL_STOP.set()
        _STALL_STOP = None
    logging.getLogger(__name__).info("Process diagnostics closed")
    faulthandler.disable()
    if _FAULTS_WERE_ENABLED:
        faulthandler.enable(all_threads=True)
    logging.getLogger().removeHandler(_HANDLER)
    _HANDLER.close()
    _HANDLER = None
    for name, level in _LEVELS.items():
        logging.getLogger(name).setLevel(level)
    _LEVELS.clear()
    if _THREAD_HOOK is not None:
        threading.excepthook = _THREAD_HOOK
        _THREAD_HOOK = None
    if _EXCEPTION_HOOK is not None:
        sys.excepthook = _EXCEPTION_HOOK
        _EXCEPTION_HOOK = None


_STALL_STOP: threading.Event | None = None


def start_stall_watchdog(interval_seconds: float) -> threading.Thread:
    """Record every thread's stack every ``interval_seconds`` until the process ends.

    A wedged session leaves no evidence on its own: the log stops, the process
    stays alive, and nothing says where each module thread stopped. Repeated
    samples make a stack that never moves obvious without a debugger, and show
    whether the process is spinning on one operation or waiting for a lock.
    A thread parked in its mailbox wait is summarized, not dumped, to keep the
    samples readable.
    """
    global _STALL_STOP
    stop = threading.Event()
    _STALL_STOP = stop

    def sample() -> None:
        logger = logging.getLogger(__name__)
        while not stop.wait(interval_seconds):
            frames = sys._current_frames()
            for ident, frame in frames.items():
                name = next((thread.name for thread in threading.enumerate() if thread.ident == ident), "?")
                if frame.f_code.co_name in {"wait_for_items", "wait", "select", "poll", "read"}:
                    logger.warning("Stall sample thread=%s ident=%s parked in %s",
                                   name, ident, frame.f_code.co_name)
                    continue
                logger.warning("Stall sample thread=%s ident=%s stack=\n%s",
                               name, ident, "".join(traceback.format_stack(frame)))

    thread = threading.Thread(target=sample, name="stall_watchdog", daemon=True)
    thread.start()
    logging.getLogger(__name__).info("Stall watchdog started interval_seconds=%s", interval_seconds)
    return thread


def exit_after_repeated_signal() -> None:
    """Record all thread stacks and exit with code 130 after a second signal.

    This path avoids logging locks during a stuck shutdown. Windows closes
    the process job at exit, which also removes remaining owned children.
    """
    stream = _HANDLER.stream if _HANDLER is not None else sys.stderr
    OperatingSystem.write_descriptor(stream.fileno(), b"Repeated stop signal: forced exit after thread dump.\n")
    faulthandler.dump_traceback(file=stream, all_threads=True)
    OperatingSystem.exit_immediately(130)


def join_thread(thread: threading.Thread) -> None:
    """Join a worker. Record its stack every five seconds until it stops."""
    logger = logging.getLogger(__name__)
    logger.info("Thread join start name=%s ident=%s native_id=%s", thread.name, thread.ident, thread.native_id)
    while thread.is_alive():
        thread.join(timeout=5)
        if thread.is_alive():
            frame = sys._current_frames().get(thread.ident)
            logger.warning("Thread still active name=%s ident=%s stack=\n%s", thread.name, thread.ident,
                           "".join(traceback.format_stack(frame)) if frame is not None else "unavailable")
    logger.info("Thread join end name=%s", thread.name)
