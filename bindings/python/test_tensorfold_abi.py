"""Streaming tests for tensorfold_abi.py against a scripted engine reached through real C function pointers."""
from __future__ import annotations

import _thread
import ctypes
import os
import signal
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensorfold_abi as tf

# A smiley split across two tokens, an empty piece, a NUL, and an accented letter split across the last two.
SCRIPT = (
    (101, b"Hello"), (4294967295, b", "), (7, b"\xf0\x9f"), (8, b"\x98\x80"),
    (9, b""), (10, b"\0"), (11, b" w\xc3"), (12, b"\xb6rld"),
)
WHOLE = b"".join(data for _, data in SCRIPT)
TEXTS = ["Hello", ", ", "", "\U0001f600", "", "\0", " w", "\u00f6rld"]
HANDLE = 0x7F0000001000
WAIT = 10.0


def signalled(call):
    """Make `call` with a SIGINT pending, as when Ctrl-C arrives inside C code: no Python code runs in between."""
    *_, result = map(partial.__call__, [partial(_thread.interrupt_main), call])
    return result


@contextmanager
def first_join():
    """Yield an event that is set once a thread is waited for, so a test need not guess how soon that happens."""
    join, joining = threading.Thread.join, threading.Event()

    def joined(thread, timeout=None):
        joining.set()
        join(thread, timeout)
    with mock.patch.object(threading.Thread, "join", joined):
        yield joining


class FakeEngine:
    """Implements include/tensorfold.h in Python; every call crosses ctypes twice, as a real library's would."""

    def __init__(
        self, script=SCRIPT, *, abi=1, code=0, code_after=None, open_error=None, before_token=None,
        signal_open=False, signal_at=None, unsent=0,
    ):
        self.script, self.code, self.code_after = script, code, code_after
        self.open_error, self.before_token = open_error, before_token
        self.signal_open, self.signal_at, self.unsent = signal_open, signal_at, unsent
        self.abi, self.opened, self.closed, self.calls, self.answers = abi, [], [], [], []
        self.running, self.most_running = 0, 0
        self._guard = threading.Lock()
        self._kept = []
        self.library = types.SimpleNamespace()
        for name, (result, *arguments) in tf._FUNCTIONS.items():
            # As a callback's own type c_char_p would leak its result and cut an argument at a NUL.
            swap = {ctypes.c_char_p: ctypes.c_void_p}
            prototype = ctypes.CFUNCTYPE(swap.get(result, result), *(swap.get(a, a) for a in arguments))
            setattr(self.library, name, prototype(getattr(self, name)))

    def _address(self, text):
        self._kept.append(ctypes.create_string_buffer(text))
        return ctypes.addressof(self._kept[-1])

    def tensorfold_abi_version(self):
        return self.abi

    def tensorfold_version(self):
        return self._address(b"9.9.9")

    def tensorfold_backend(self):
        return self._address(b"fake")

    def tensorfold_error_text(self, code):
        return self._address(b"text for %d" % code)

    def tensorfold_open(self, model, draft, max_context, error):
        read = lambda address: None if address is None else ctypes.string_at(address)
        self.opened.append((read(model), read(draft), max_context))
        if self.open_error is None:
            return signalled(partial(int, HANDLE)) if self.signal_open else HANDLE
        error[0] = ctypes.cast(self._address(self.open_error), ctypes.c_char_p)
        return None

    def tensorfold_close(self, engine):
        self.closed.append(engine)

    def tensorfold_device_name(self, _engine):
        return self._address(b"Fake GPU")

    def tensorfold_arch_name(self, _engine):
        return self._address(b"script")

    def tensorfold_has_vision(self, _engine):
        return 1

    def tensorfold_generate(self, engine, prompt, size, images, num_images, options, on_token, user_data, stats):
        with self._guard:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        try:
            self.calls.append({
                "engine": engine, "prompt": ctypes.string_at(prompt, size),
                "images": [images[i] for i in range(num_images)],
                "options": ctypes.string_at(options, ctypes.sizeof(options.contents)),
            })
            if self.code and self.code_after is None:
                return self.code
            answers = []
            self.answers.append(answers)
            for at, (token_id, data) in enumerate(self.script):
                if at == self.code_after:
                    return self.code
                if at == options.contents.max_tokens:
                    break
                if self.before_token:
                    self.before_token(at)
                piece = ctypes.create_string_buffer(data, len(data)) if data else None
                call = partial(on_token, user_data, token_id, ctypes.addressof(piece) if piece else None, len(data))
                answers.append(signalled(call) if at == self.signal_at else call())
                if piece:
                    ctypes.memset(piece, 0x58, len(data))  # the bytes are only good during the call
                # ctypes answers for an interrupted call with whatever was in memory, so the engine may well go on.
                if answers[-1] == 0 and at != self.signal_at:
                    break
            stats.contents.prompt_tokens, stats.contents.completion_tokens = size, len(answers) + self.unsent
            stats.contents.prefill_ms, stats.contents.tok_per_sec = 1.5, 250.25
            return 0
        finally:
            with self._guard:
                self.running -= 1


def engine_on(fake, **kwargs):
    tf._bind(fake.library)
    return tf.Engine("/models/fake", library=fake.library, **kwargs)


class Streaming(unittest.TestCase):
    def test_every_token_arrives_in_order_with_its_exact_bytes(self):
        fake, seen = FakeEngine(), []
        with engine_on(fake) as engine:
            reply = engine.generate("Hi", seen.append)
        self.assertEqual([(t.id, t.data) for t in seen], list(SCRIPT))
        self.assertEqual([t.text for t in seen], TEXTS)
        self.assertEqual((reply.text, reply.data), (WHOLE.decode(), WHOLE))
        self.assertEqual(reply.ids, [i for i, _ in SCRIPT])
        self.assertEqual((reply.stats.prompt_tokens, reply.stats.completion_tokens), (2, 8))
        self.assertEqual((reply.stats.prefill_ms, reply.stats.tok_per_sec), (1.5, 250.25))
        self.assertEqual(fake.answers, [[1] * 8])

    def test_a_character_cut_off_by_the_end_stays_in_the_bytes_only(self):
        reply = engine_on(FakeEngine(SCRIPT[:3])).generate("Hi")
        self.assertEqual((reply.text, reply.data), ("Hello, ", b"Hello, \xf0\x9f"))

    def test_bytes_that_are_not_utf8_and_a_leading_bom_survive(self):
        odd = ((1, b"\xef\xbb"), (2, b"\xbfa"), (3, b"\xff"), (4, b"\xe2\x82"), (5, b"b"))
        reply = engine_on(FakeEngine(odd)).generate("Hi")
        self.assertEqual(reply.data, b"\xef\xbb\xbfa\xff\xe2\x82b")
        self.assertEqual(reply.text, "\ufeffa\ufffd\ufffdb")

    def test_only_false_stops_and_nothing_follows_it(self):
        fake, seen = FakeEngine(), []
        engine = engine_on(fake)
        reply = engine.generate("Hi", lambda token: seen.append(token.id) or len(seen) < 3)
        self.assertEqual((seen, fake.answers), ([101, 4294967295, 7], [[1, 1, 0]]))
        self.assertEqual((reply.ids, reply.stats.completion_tokens), (seen, 3))
        for harmless in (None, 0, ""):
            self.assertEqual(len(engine.generate("Hi", lambda token: harmless).ids), 8)

    def test_an_exception_in_on_token_stops_the_reply_and_comes_out_of_generate(self):
        fake = FakeEngine()
        engine = engine_on(fake)
        for error in (KeyError("mine"), KeyboardInterrupt(), SystemExit(3)):
            def fail(token, error=error):
                if token.id == 7:
                    raise error
            with self.assertRaises(type(error)) as caught:
                engine.generate("Hi", fail)
            self.assertIs(caught.exception, error)
            self.assertEqual(fake.answers.pop(), [1, 1, 0])
        self.assertEqual(len(engine.generate("Hi").ids), 8)

    def test_what_a_signal_handler_raises_inside_the_engine_comes_out_of_generate(self):
        def time_out(*_):
            raise TimeoutError("mine")
        fake, hook = FakeEngine(), sys.unraisablehook
        engine, other = engine_on(fake), engine_on(FakeEngine(signal_at=5))
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        for handler, error in ((signal.default_int_handler, KeyboardInterrupt), (time_out, TimeoutError)):
            signal.signal(signal.SIGINT, handler)
            for fake.signal_at in (0, 2, 7):
                seen = []
                with self.subTest(error=error, at=fake.signal_at), self.assertRaises(error):
                    engine.generate("Hi", seen.append)
                self.assertEqual([token.id for token in seen], [i for i, _ in SCRIPT[:fake.signal_at]])
                self.assertEqual(len(fake.answers.pop()), min(fake.signal_at + 2, len(SCRIPT)))
            fake.signal_at = None
            with self.assertRaises(error):
                engine.generate("Hi", lambda _: other.generate("Hi"))
            self.assertEqual(len(fake.answers.pop()), 1)
        self.assertIs(sys.unraisablehook, hook)
        self.assertEqual(len(engine.generate("Hi").ids), 8)

    def test_other_lost_exceptions_still_reach_the_hook(self):
        class Broken:
            def __del__(self):
                raise OSError("not from the reply")
        hooks = []
        with mock.patch.object(sys, "unraisablehook") as hook:
            engine_on(FakeEngine()).generate("Hi", lambda _: Broken() and None)
            list(engine_on(FakeEngine(before_token=lambda _: hooks.append(sys.unraisablehook))).stream("Hi"))
        self.assertEqual([call.args[0].exc_type for call in hook.call_args_list], [OSError] * len(SCRIPT))
        self.assertEqual(set(hooks), {hook})  # a reply on another thread leaves the hook alone

    def test_a_reply_with_a_token_missing_is_an_error(self):
        with self.assertRaisesRegex(tf.TensorfoldError, "sent 9 tokens but 8 arrived"):
            engine_on(FakeEngine(unsent=1)).generate("Hi")

    def test_stream_yields_a_token_before_the_engine_writes_the_next(self):
        got, late = [threading.Event() for _ in SCRIPT], []
        fake = FakeEngine(before_token=lambda at: at and (got[at - 1].wait(WAIT) or late.append(at)))
        tokens = []
        for at, token in enumerate(engine_on(fake).stream("Hi")):
            tokens.append((token.id, token.data))
            got[at].set()
        self.assertEqual((tokens, late), (list(SCRIPT), []))

    def test_stream_returns_the_reply(self):
        def collect(engine):
            replies.append((yield from engine.stream("Hi", max_tokens=2)))
        replies = []
        self.assertEqual([t.id for t in collect(engine_on(FakeEngine()))], [101, 4294967295])
        self.assertEqual((replies[0].text, replies[0].stats.completion_tokens), ("Hello, ", 2))

    def test_leaving_a_stream_stops_the_engine_before_the_next_line_runs(self):
        with first_join() as joining:
            fake = FakeEngine(before_token=lambda at: at == 2 and joining.wait(WAIT))
            engine = engine_on(fake)
            tokens = engine.stream("Hi")
            self.assertEqual([next(tokens).id, next(tokens).id], [101, 4294967295])
            tokens.close()
        self.assertEqual((fake.running, fake.answers), (0, [[1, 1, 0]]))
        self.assertFalse([t for t in threading.enumerate() if t.name == "tensorfold-stream"])
        self.assertEqual(len(engine.generate("Hi").ids), 8)

    def test_ctrl_c_as_a_stream_starts_stops_its_reply(self):
        start = threading.Thread.start

        def interrupted(thread):
            start(thread)
            raise KeyboardInterrupt
        with first_join() as joining, mock.patch.object(threading.Thread, "start", interrupted):
            fake = FakeEngine(before_token=lambda at: at == 1 and joining.wait(WAIT))
            with self.assertRaises(KeyboardInterrupt):
                next(engine_on(fake).stream("Hi"))
        self.assertEqual((fake.running, fake.answers.pop()[-1]), (0, 0))
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
            self.assertRaisesRegex(RuntimeError, "start new", next, engine_on(fake).stream("Hi"))

    def test_a_failure_after_some_tokens_raises_after_them(self):
        fake, seen = FakeEngine(code=-4, code_after=2), []
        engine = engine_on(fake)
        with self.assertRaises(tf.TensorfoldError) as caught:
            engine.generate("Hi", seen.append)
        self.assertEqual((caught.exception.code, len(seen)), (-4, 2))
        ids = []
        with self.assertRaises(tf.TensorfoldError):
            for token in engine.stream("Hi"):
                ids.append(token.id)
        self.assertEqual(ids, [101, 4294967295])


class Calls(unittest.TestCase):
    def test_options_reach_the_library_byte_for_byte(self):
        fake = FakeEngine()
        engine = engine_on(fake)
        layout = "<IffIf4xQ4BfffI4x"
        engine.generate("Hi")
        want = struct.pack(layout, 256, 0, 1, 0, 0, 42, 0, 0, 1, 0, 1, 0, 0, 0)
        self.assertEqual(fake.calls[-1]["options"][:52], want[:52])
        engine.generate(
            "Hi", max_tokens=2**32 - 1, temperature=0.5, top_p=0.25, top_k=7, min_p=0.125, seed=2**64 - 1,
            enable_thinking=True, use_chat_template=True, stop_on_eos=False, repetition_penalty=1.5,
            frequency_penalty=-2.0, presence_penalty=0.75,
        )
        want = struct.pack(layout, 2**32 - 1, 0.5, 0.25, 7, 0.125, 2**64 - 1, 1, 1, 0, 0, 1.5, -2.0, 0.75, 0)
        self.assertEqual((len(want), fake.calls[-1]["options"][:52]), (56, want[:52]))

    def test_numbers_that_do_not_fit_are_refused_not_wrapped(self):
        fake = FakeEngine()
        engine = engine_on(fake)
        for bad in ({"max_tokens": -1}, {"max_tokens": 2**32}, {"top_k": -1}, {"seed": 2**64}, {"max_tokens": 1.5}):
            with self.subTest(bad), self.assertRaises(ValueError):
                engine.generate("Hi", **bad)
        with self.assertRaises(ValueError):
            engine_on(fake, max_context=-1)
        for call in (lambda: engine.stream("Hi", max_token=5), lambda: engine.generate(5)):
            self.assertRaises(TypeError, call)
        self.assertEqual(fake.calls, [])

    def test_prompts_and_paths(self):
        fake = FakeEngine()
        engine = engine_on(fake, draft=Path("/models/draft"), max_context=4096)
        self.assertEqual(fake.opened, [(b"/models/fake", b"/models/draft", 4096)])
        self.assertEqual((engine.backend, engine.device, engine.arch), ("fake", "Fake GPU", "script"))
        self.assertIs(engine.has_vision, True)
        engine.generate(b"a\0b\xff", images=["one.png", Path("/two.png")])
        self.assertEqual((fake.calls[-1]["prompt"], fake.calls[-1]["images"]), (b"a\0b\xff", [b"one.png", b"/two.png"]))
        engine.generate("\u00e9", images="one.png")
        self.assertEqual((fake.calls[-1]["prompt"], fake.calls[-1]["images"]), (b"\xc3\xa9", [b"one.png"]))
        for call in (lambda: engine.generate("Hi", images=["a\0b"]), lambda: tf.Engine("a\0b", library=fake.library)):
            self.assertRaises(ValueError, call)

    def test_every_code_raises_with_the_library_s_words(self):
        for code in (-1, -2, -3, -4, -5, -6, -7, -8, -10):
            with self.subTest(code), self.assertRaisesRegex(tf.TensorfoldError, f"text for {code}") as caught:
                engine_on(FakeEngine(code=code)).generate("Hi")
            self.assertEqual(caught.exception.code, code)

    def test_a_model_that_does_not_open_says_why(self):
        fake = FakeEngine(open_error=b"FileNotFound")
        with self.assertRaisesRegex(tf.TensorfoldError, "/models/fake: FileNotFound"):
            engine_on(fake)
        self.assertEqual(fake.closed, [])


class Lifetime(unittest.TestCase):
    def test_on_token_cannot_call_or_close_its_own_engine(self):
        fake = FakeEngine()
        engine = engine_on(fake)
        made_before = engine.stream("started inside")
        for inside in (
            lambda _: engine.generate("again"), lambda _: engine.close(),
            lambda _: next(engine.stream("again")), lambda _: next(made_before),
        ):
            # A stream's thread would wait for this reply while this reply waits for it, so none may start.
            with mock.patch.object(threading, "Thread", side_effect=AssertionError("a thread was started")):
                with self.assertRaisesRegex(RuntimeError, "on_token cannot call"):
                    engine.generate("Hi", inside)
        self.assertEqual((len(fake.calls), fake.closed), (4, []))

    def test_threads_take_turns(self):
        fake = FakeEngine(before_token=lambda at: time.sleep(0.002))
        engine = engine_on(fake)
        threads = [threading.Thread(target=engine.generate, args=("Hi",)) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual((fake.most_running, len(fake.calls)), (1, 6))

    def test_close_waits_for_the_reply_and_happens_once(self):
        first, order = threading.Event(), []
        fake = FakeEngine(before_token=lambda at: (first.set(), time.sleep(0.01), order.append(at)))
        engine = engine_on(fake)
        thread = threading.Thread(target=engine.generate, args=("Hi",))
        thread.start()
        self.assertTrue(first.wait(WAIT))
        engine.close()
        self.assertEqual((order, fake.running, fake.closed), (list(range(8)), 0, [HANDLE]))
        thread.join()
        engine.close()
        self.assertEqual(fake.closed, [HANDLE])
        self.assertRaisesRegex(ValueError, "closed", engine.generate, "Hi")

    def test_ctrl_c_while_a_model_opens_frees_the_model(self):
        fake, closed = FakeEngine(signal_open=True), None
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        try:
            engine_on(fake)
        except KeyboardInterrupt:
            closed = list(fake.closed)  # read while the traceback still holds the engine, as at a Python prompt
        self.assertEqual((len(fake.opened), closed), (1, [HANDLE]))

    def test_a_dropped_engine_is_freed(self):
        fake = FakeEngine()
        engine_on(fake)
        self.assertEqual(fake.closed, [HANDLE])


class Library(unittest.TestCase):
    def test_another_abi_version_or_library_is_refused(self):
        with self.assertRaisesRegex(tf.TensorfoldError, "ABI 2, not 1"):
            tf._bind(FakeEngine(abi=2).library)
        with self.assertRaisesRegex(tf.TensorfoldError, "does not export"):
            tf._bind(types.SimpleNamespace())

    def test_lookup_never_uses_the_current_directory(self):
        saved, here = os.environ.pop("TENSORFOLD_LIB", None), os.getcwd()
        with tempfile.TemporaryDirectory() as trap:
            try:
                os.chdir(trap)
                for platform in ("linux", "darwin", "win32"):
                    with mock.patch.object(sys, "platform", platform):
                        self.assertEqual(tf.library_path().parents[4], Path(tf.__file__).resolve().parents[2])
                os.environ["TENSORFOLD_LIB"] = os.path.join(trap, "mine.so")
                self.assertEqual(tf.library_path(), Path(trap, "mine.so"))
                self.assertRaisesRegex(FileNotFoundError, "mine.so", tf.load_library)
            finally:
                os.chdir(here)
                os.environ.pop("TENSORFOLD_LIB", None)
                if saved is not None:
                    os.environ["TENSORFOLD_LIB"] = saved


if __name__ == "__main__":
    unittest.main()
