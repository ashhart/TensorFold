"""Python binding for include/tensorfold.h, using only the standard library."""
from __future__ import annotations

import codecs
import ctypes
import os
import queue
import sys
import threading
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Callable, Iterator, NamedTuple, Optional, Sequence, Union

ABI_VERSION = 1

_U8, _U32, _U64, _I32 = ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32
_F32, _F64 = ctypes.c_float, ctypes.c_double
_SIZE, _TEXT, _POINTER = ctypes.c_size_t, ctypes.c_char_p, ctypes.c_void_p


class _Options(ctypes.Structure):
    _fields_ = [
        ("max_tokens", _U32),
        ("temperature", _F32),
        ("top_p", _F32),
        ("top_k", _U32),
        ("min_p", _F32),
        ("seed", _U64),
        ("enable_thinking", _U8),
        ("use_chat_template", _U8),
        ("stop_on_eos", _U8),
        ("_pad", _U8),
        ("repetition_penalty", _F32),
        ("frequency_penalty", _F32),
        ("presence_penalty", _F32),
        ("_reserved", _U32),
    ]


class _Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", _U32),
        ("completion_tokens", _U32),
        ("rounds", _U32),
        ("drafts_accepted", _U32),
        ("drafts_proposed", _U32),
        ("cached_tokens", _U32),
        ("prefill_ms", _F64),
        ("decode_ms", _F64),
        ("total_ms", _F64),
        ("tok_per_sec", _F64),
    ]


# A c_char_p argument would end each piece at its first NUL, so the callback takes the address.
_TokenCallback = ctypes.CFUNCTYPE(_U8, _POINTER, _U32, _POINTER, _SIZE)

# Each function's result type, then its argument types.
_FUNCTIONS = {
    "tensorfold_abi_version": (_U32,),
    "tensorfold_version": (_TEXT,),
    "tensorfold_backend": (_TEXT,),
    "tensorfold_error_text": (_TEXT, _I32),
    "tensorfold_open": (_POINTER, _TEXT, _TEXT, _U32, ctypes.POINTER(_TEXT)),
    "tensorfold_close": (None, _POINTER),
    "tensorfold_device_name": (_TEXT, _POINTER),
    "tensorfold_arch_name": (_TEXT, _POINTER),
    "tensorfold_has_vision": (_U8, _POINTER),
    "tensorfold_generate": (
        _I32, _POINTER, _TEXT, _SIZE, ctypes.POINTER(_TEXT), _U32,
        ctypes.POINTER(_Options), _TokenCallback, _POINTER, ctypes.POINTER(_Stats),
    ),
}


class TensorfoldError(RuntimeError):
    """The library refused or failed; `code` is generate's result, or None when nothing was generated."""

    def __init__(self, message: str, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Options:
    """How to generate; the defaults are TENSORFOLD_OPTIONS_DEFAULT."""

    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int = 42
    enable_thinking: bool = False
    use_chat_template: bool = False
    stop_on_eos: bool = True
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    def _native(self) -> _Options:
        for name, bits in (("max_tokens", 32), ("top_k", 32), ("seed", 64)):
            _in_range(name, getattr(self, name), bits)
        values = astuple(self)
        return _Options(*values[:6], *map(bool, values[6:9]), 0, *values[9:], 0)


class Token(NamedTuple):
    """One token: its exact bytes, and the characters those bytes completed (none while one is still split)."""

    id: int
    data: bytes
    text: str


class Stats(NamedTuple):
    prompt_tokens: int
    completion_tokens: int
    rounds: int
    drafts_accepted: int
    drafts_proposed: int
    cached_tokens: int
    prefill_ms: float
    decode_ms: float
    total_ms: float
    tok_per_sec: float


class Reply(NamedTuple):
    """A whole reply. A character cut off by the end of the reply is in `data` but not in `text`."""

    text: str
    data: bytes
    ids: list
    stats: Stats


StrPath = Union[str, "os.PathLike[str]"]
OnToken = Callable[[Token], object]


def _in_range(name: str, value: int, bits: int) -> int:
    """ctypes would store -1 as the largest value without a word."""
    if not isinstance(value, int) or not 0 <= value < 1 << bits:
        raise ValueError(f"{name} must be a whole number from 0 to 2**{bits} - 1, not {value!r}")
    return value


def _path(value: StrPath) -> bytes:
    raw = os.fsencode(value)
    if b"\0" in raw:
        raise ValueError(f"a path cannot hold a NUL: {value!r}")
    return raw


def _text(raw: Optional[bytes]) -> str:
    return (raw or b"").decode("utf-8", "replace")


def library_path() -> Path:
    """What Engine loads: TENSORFOLD_LIB, else this checkout's build output. Never a file of the current directory."""
    chosen = os.environ.get("TENSORFOLD_LIB")
    if chosen:
        return Path(os.path.abspath(os.path.expanduser(chosen)))
    built = {"darwin": "mlx_tf/zig-out/lib/libmlxtf.dylib", "win32": "vulkan_tf/zig-out/bin/vulkantf.dll"}
    name = built.get(sys.platform, "vulkan_tf/zig-out/lib/libvulkantf.so")
    return Path(__file__).resolve().parents[2] / "engines" / name


def load_library(path: Optional[StrPath] = None):
    """Load libmlxtf or libvulkantf and check that it speaks this file's ABI version."""
    found = library_path() if path is None else Path(os.path.abspath(os.path.expanduser(path)))
    if not found.is_file():
        raise FileNotFoundError(f"no TensorFold library at {found}; build an engine or set TENSORFOLD_LIB")
    return _bind(ctypes.CDLL(str(found)))


def _bind(library):
    try:
        version = library.tensorfold_abi_version
    except AttributeError:
        raise TensorfoldError("this library does not export the TensorFold C ABI") from None
    version.restype, version.argtypes = _U32, ()
    if version() != ABI_VERSION:
        raise TensorfoldError(f"this library speaks TensorFold ABI {version()}, not {ABI_VERSION}")
    for name, (result, *arguments) in _FUNCTIONS.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return library


def _keeping_lost(failure: list, call):
    """Return call(), keeping what a signal handler raises before `receive` enters its try: ctypes only prints it."""
    if threading.current_thread() is not threading.main_thread():
        return call()  # Python runs signal handlers on the main thread only
    report = sys.unraisablehook

    def keep(lost):
        frame = lost.exc_traceback.tb_frame if lost.exc_traceback else None
        if frame is not None and frame.f_locals.get("failure") is failure:
            failure.append(lost.exc_value)
        else:
            report(lost)

    try:
        sys.unraisablehook = keep
        return call()
    finally:
        sys.unraisablehook = report


class Engine:
    """One loaded model. Calls from several threads wait their turn; on_token cannot call its own engine."""

    _handles = ()  # one native handle while the model is open

    def __init__(self, model: StrPath, draft: Optional[StrPath] = None, *, max_context: int = 0, library=None):
        self._turn_lock = threading.Lock()
        self._owner: Optional[int] = None
        if library is None or isinstance(library, (str, os.PathLike)):
            library = load_library(library)
        self._library, self._handles, reason = library, [], _TEXT()
        model_path, draft_path = _path(model), None if draft is None else _path(draft)
        context = _in_range("max_context", max_context, 32)
        try:
            # Ctrl-C raises as soon as a C call returns, so C code stores the handle: `=` would come too late.
            opened = map(library.tensorfold_open, [model_path], [draft_path], [context], [ctypes.byref(reason)])
            self._handles.extend(filter(None, opened))
            if not self._handles:
                raise TensorfoldError(f"could not open {os.fspath(model)}: {_text(reason.value) or 'no reason given'}")
            self.backend = _text(library.tensorfold_backend())
            self.device = _text(library.tensorfold_device_name(self._handles[0]))
            self.arch = _text(library.tensorfold_arch_name(self._handles[0]))
            self.has_vision = bool(library.tensorfold_has_vision(self._handles[0]))
        except BaseException:
            self.close()
            raise

    def _refuse_own_callback(self) -> None:
        if self._owner == threading.get_ident():
            raise RuntimeError("on_token cannot call the engine that is calling it")

    def _in_turn(self, call):
        """Return call(), made while no other thread is in the engine. A @contextmanager would leave gaps for Ctrl-C."""
        self._refuse_own_callback()
        with self._turn_lock:
            self._owner = threading.get_ident()
            try:
                return call()
            finally:
                self._owner = None

    def close(self) -> None:
        """Free the model, after any reply still running. Closing twice is fine."""
        def free():
            # Python looks for Ctrl-C after a call, and none comes between taking the handle and freeing it.
            handles, self._handles = self._handles, ()
            if handles:
                self._library.tensorfold_close(handles[0])

        self._in_turn(free)

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        if self._handles:
            self.close()

    def generate(
        self, prompt: Union[str, bytes], on_token: Optional[OnToken] = None, *,
        images: Sequence[StrPath] = (), **options,
    ) -> Reply:
        """Write one reply, giving on_token each Token as it comes. It returns False to stop, or raises."""
        return self._run(_Request(prompt, images, options), on_token)

    def stream(
        self, prompt: Union[str, bytes], *, images: Sequence[StrPath] = (), **options,
    ) -> Iterator[Token]:
        """Yield Tokens as a thread writes them, then return the Reply. Leaving the loop stops it and waits for that."""
        return self._stream(_Request(prompt, images, options))

    def _run(self, request: "_Request", on_token: Optional[OnToken]) -> Reply:
        tokens, failure = [], []
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        def receive(_user_data, token_id, address, length):
            # An exception cannot cross the C frames, so it waits here and stops the reply.
            try:
                if failure:
                    return 0
                data = ctypes.string_at(address, length) if length else b""
                token = Token(token_id, data, decoder.decode(data))
                tokens.append(token)
                return 0 if on_token is not None and on_token(token) is False else 1
            except BaseException as error:
                failure.append(error)
                return 0

        def call():
            if not self._handles:
                raise ValueError("the engine is closed")
            return self._library.tensorfold_generate(
                self._handles[0], request.prompt, len(request.prompt), request.images, request.num_images,
                ctypes.byref(request.options), callback, None, ctypes.byref(stats),
            )

        callback, stats = _TokenCallback(receive), _Stats()
        code = self._in_turn(lambda: _keeping_lost(failure, call))
        if failure:
            raise failure.pop()
        if code != 0:
            raise TensorfoldError(_text(self._library.tensorfold_error_text(code)), code)
        if stats.completion_tokens != len(tokens):
            raise TensorfoldError(f"the library sent {stats.completion_tokens} tokens but {len(tokens)} arrived")
        return Reply(
            "".join(token.text for token in tokens), b"".join(token.data for token in tokens),
            [token.id for token in tokens], Stats(*(getattr(stats, name) for name in Stats._fields)),
        )

    def _stream(self, request: "_Request") -> Iterator[Token]:
        self._refuse_own_callback()  # checked here because the worker is another thread and would wait forever
        items: queue.SimpleQueue = queue.SimpleQueue()
        left = False

        def forward(token):
            items.put(token)
            return not left

        def work():
            try:
                items.put(self._run(request, forward))
            except BaseException as error:
                items.put(error)

        # Not a daemon: the interpreter must not exit under a thread that is still inside the engine.
        worker = threading.Thread(target=work, name="tensorfold-stream")
        try:
            worker.start()
            while isinstance(item := items.get(), Token):
                yield item
        finally:
            left = True
            if worker.is_alive() and worker is not threading.current_thread():
                worker.join()
        if isinstance(item, BaseException):
            raise item
        return item


class _Request:
    """Arguments checked and converted once, before any thread or engine sees them."""

    def __init__(self, prompt: Union[str, bytes], images: Sequence[StrPath], options: dict):
        self.prompt = prompt.encode("utf-8") if isinstance(prompt, str) else bytes(memoryview(prompt))
        paths = [_path(image) for image in ([images] if isinstance(images, (str, os.PathLike)) else images)]
        self.num_images = len(paths)
        self.images = (_TEXT * len(paths))(*paths) if paths else None
        self.options = Options(**options)._native()
