// Streaming tests for tensorfold.mjs: a scripted engine behind stand-ins for the FFI of Bun, Deno and Node.js.
import assert from "node:assert/strict";
import { test } from "node:test";
import { resolve } from "node:path";
import process from "node:process";
import { ADAPTERS, checked, Engine, FUNCTIONS, libraryPath, open, TensorfoldError } from "./tensorfold.mjs";

// A smiley split across two tokens, an empty piece, a NUL, and an accented letter split across the last two.
const SCRIPT = [
  [101, "Hello"], [4294967295, ", "], [7, "\xf0\x9f"], [8, "\x98\x80"],
  [9, ""], [10, "\0"], [11, " w\xc3"], [12, "\xb6rld"],
].map(([id, piece]) => [id, Uint8Array.from(piece, (c) => c.charCodeAt(0))]);
const IDS = SCRIPT.map(([id]) => id);
const TEXTS = ["Hello", ", ", "", "\u{1f600}", "", "\0", " w", "\u00f6rld"];
const HANDLE = 0x7f0000001000n;

/** Native memory and the library in it. Addresses are BigInts; each stand-in converts them as its runtime does. */
class FakeLibrary {
  constructor({ script = SCRIPT, code = 0, codeAfter = null, openError = null, abi = 1 } = {}) {
    Object.assign(this, { script, code, codeAfter, openError, abi });
    this.memory = new Map();
    this.next = 0x10000n;
    this.callbacks = new Map();
    this.opened = [];
    this.closed = [];
    this.calls = [];
    this.answers = [];
    this.unloaded = 0;
  }

  place(view) {
    const at = this.next;
    this.next += BigInt(view.byteLength) + 16n;
    this.memory.set(at, new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
    return at;
  }

  /** The bytes themselves, not a copy, as a C pointer would see them. */
  at(address, length) {
    const bytes = this.memory.get(address);
    assert.ok(bytes, `no memory at ${address}`);
    assert.ok(length === undefined || length <= bytes.length, "read past the end");
    return length === undefined ? bytes : bytes.subarray(0, length);
  }

  cString(address) {
    if (address === 0n) return null;
    const bytes = this.at(address);
    assert.ok(bytes.includes(0), "a C string needs its NUL");
    return Buffer.from(bytes.subarray(0, bytes.indexOf(0))).toString();
  }

  words(text) {
    return this.place(new TextEncoder().encode(`${text}\0`));
  }

  addCallback(fn) {
    const at = this.next;
    this.next += 16n;
    this.callbacks.set(at, fn);
    return at;
  }

  tensorfold_abi_version() { return this.abi; }
  tensorfold_version() { return this.words("9.9.9"); }
  tensorfold_backend() { return this.words("fake"); }
  tensorfold_error_text(code) { return this.words(`text for ${code}`); }
  tensorfold_device_name() { return this.words("Fake GPU"); }
  tensorfold_arch_name() { return this.words("script"); }
  tensorfold_has_vision() { return 1; }
  tensorfold_close(engine) { this.closed.push(engine); }

  tensorfold_open(model, draft, maxContext, error) {
    this.opened.push([this.cString(model), this.cString(draft), maxContext]);
    if (this.openError === null) return HANDLE;
    new DataView(this.at(error, 8).buffer).setBigUint64(0, this.words(this.openError), true);
    return 0n;
  }

  tensorfold_generate(engine, prompt, size, images, numImages, options, onToken, userData, stats) {
    const table = numImages ? new BigUint64Array(this.at(images, 8 * numImages).slice().buffer) : [];
    this.calls.push({
      engine, prompt: prompt === 0n ? null : [...this.at(prompt, Number(size))],
      images: [...table].map((address) => this.cString(address)), options: this.at(options, 56).slice(),
    });
    if (this.code && this.codeAfter === null) return this.code;
    const answers = [];
    this.answers.push(answers);
    for (const [index, [id, piece]] of this.script.entries()) {
      if (index === this.codeAfter) return this.code;
      const scratch = piece.slice();
      const address = scratch.length ? this.place(scratch) : 0n;
      const answer = this.callbacks.get(onToken)(userData, id, address, scratch.length);
      answers.push(answer);
      scratch.fill(0x58); // the bytes are only good during the call
      if (answer === 0) break;
    }
    const view = new DataView(this.at(stats, 56).buffer);
    view.setUint32(0, Number(size), true);
    view.setUint32(4, answers.length, true);
    view.setFloat64(24, 1.5, true);
    view.setFloat64(48, 250.25, true);
    return 0;
  }
}

/** One runtime's FFI over the fake: its names, how it writes a pointer, and which values it takes for one. */
function symbols(fake, spec, runtime) {
  return Object.fromEntries(Object.entries(spec).map(([name, one]) => {
    const [result, args] = runtime.keys.map((key) => one[key]);
    assert.deepEqual([result, ...args], FUNCTIONS[name].map((type) => runtime.names[type] ?? type), name);
    return [name, (...values) => {
      assert.equal(values.length, args.length, name);
      const native = values.map((value, i) => {
        if (args[i] === "u32" || args[i] === "i32") return assert.equal(typeof value, "number") ?? value;
        if (args[i] === runtime.names.usize) return assert.equal(typeof value, "bigint") ?? value;
        if (value === null) return 0n;
        if (ArrayBuffer.isView(value)) return assert.ok(value.byteLength > 0) ?? fake.place(value);
        return runtime.toAddress(value);
      });
      const out = fake[name](...native);
      return result === runtime.names.pointer ? runtime.fromAddress(out) : out;
    }];
  }));
}

const RUNTIMES = {
  bun: (fake) => {
    const names = { pointer: "ptr", buffer: "ptr", function: "ptr", usize: "u64" };
    const fromAddress = (address) => (address === 0n ? null : Number(address));
    const runtime = { keys: ["returns", "args"], names, toAddress: (p) => BigInt(p), fromAddress };
    return {
      dlopen: (_path, spec) => ({
        symbols: symbols(fake, spec, runtime),
        close: () => fake.unloaded++,
      }),
      CString: class { constructor(p) { this.text = fake.cString(BigInt(p)); } toString() { return this.text; } },
      JSCallback: class {
        constructor(fn, { args, returns }) {
          assert.deepEqual([returns, ...args], ["u8", "ptr", "u32", "ptr", "u64"]);
          const pointer = (address) => (address === 0n ? null : Number(address));
          this.ptr = Number(fake.addCallback((user, id, at, n) => fn(pointer(user), id, pointer(at), BigInt(n))));
        }
        close() { fake.callbacks.delete(BigInt(this.ptr)); }
      },
      toArrayBuffer: (p, offset, length) => {
        assert.ok(typeof p === "number" && offset === 0 && length > 0);
        return fake.at(BigInt(p), length).buffer;
      },
      ptr: (view) => Number(fake.place(view)),
    };
  },
  deno: (fake) => {
    const names = { pointer: "pointer", usize: "usize" };
    const pointer = (address) => (address === 0n ? null : { address });
    const runtime = { keys: ["result", "parameters"], names, toAddress: (p) => p.address, fromAddress: pointer };
    return {
      dlopen: (_path, spec) => {
        assert.deepEqual(Object.keys(spec).filter((name) => spec[name].callback), ["tensorfold_generate"]);
        return { symbols: symbols(fake, spec, runtime), close: () => fake.unloaded++ };
      },
      UnsafePointer: { create: pointer, of: (view) => pointer(fake.place(view)), value: (p) => p.address },
      UnsafePointerView: class {
        constructor(p) { this.p = p; }
        getCString() { return fake.cString(this.p.address); }
        getArrayBuffer(length) { return fake.at(this.p.address, length).buffer; }
      },
      UnsafeCallback: class {
        constructor({ parameters, result }, fn) {
          assert.deepEqual([result, ...parameters], ["u8", "pointer", "u32", "pointer", "usize"]);
          this.pointer = pointer(fake.addCallback((user, id, at, n) => fn(pointer(user), id, pointer(at), BigInt(n))));
        }
        close() { fake.callbacks.delete(this.pointer.address); }
      },
    };
  },
  node: (fake) => {
    const names = { pointer: "pointer", buffer: "pointer", usize: "u64" };
    const runtime = { keys: ["return", "arguments"], names, toAddress: (p) => p, fromAddress: (a) => a };
    return {
      dlopen: (_path, spec) => ({
        functions: symbols(fake, spec, runtime),
        lib: {
          close: () => fake.unloaded++,
          registerCallback(signature, fn) {
            assert.deepEqual(signature, { arguments: ["pointer", "u32", "pointer", "u64"], return: "u8" });
            return fake.addCallback((user, id, at, n) => fn(user, id, at, BigInt(n)));
          },
          unregisterCallback: (p) => fake.callbacks.delete(p),
        },
      }),
      toString: (p) => fake.cString(p),
      toBuffer: (p, length) => Buffer.from(fake.at(p, length)),
      getRawPointer: (buffer) => fake.place(new Uint8Array(buffer)),
    };
  },
};

for (const [runtime, module] of Object.entries(RUNTIMES)) {
  const load = (fake) => checked(ADAPTERS[runtime](module(fake), "/lib/fake"));
  const engineOn = (fake, settings) => new Engine(load(fake), "/models/fake", settings);

  test(`${runtime}: every token arrives in order with its exact bytes`, () => {
    const fake = new FakeLibrary();
    const engine = engineOn(fake);
    const seen = [];
    const reply = engine.generate("Hi", { onToken: (token) => void seen.push(token) });
    assert.deepEqual(seen.map(({ id, bytes }) => [id, bytes]), SCRIPT);
    assert.deepEqual(seen.map(({ text }) => text), TEXTS);
    assert.equal(reply.text, TEXTS.join(""));
    assert.deepEqual([reply.bytes, reply.ids], [Uint8Array.from(SCRIPT.flatMap(([, bytes]) => [...bytes])), IDS]);
    const { promptTokens, completionTokens, prefillMs, tokPerSec } = reply.stats;
    assert.deepEqual([promptTokens, completionTokens, prefillMs, tokPerSec], [2, 8, 1.5, 250.25]);
    assert.deepEqual([engine.backend, engine.device, engine.arch], ["fake", "Fake GPU", "script"]);
    assert.equal(engine.hasVision, true);
    assert.equal(fake.callbacks.size, 0);
  });

  test(`${runtime}: only false stops, nothing follows it, and the engine still works`, () => {
    const fake = new FakeLibrary();
    const engine = engineOn(fake);
    const seen = [];
    const reply = engine.generate("Hi", { onToken: ({ id }) => seen.push(id) < 3 });
    assert.deepEqual([seen, reply.ids], [IDS.slice(0, 3), IDS.slice(0, 3)]);
    assert.deepEqual([reply.stats.completionTokens, fake.answers], [3, [[1, 1, 0]]]);
    for (const harmless of [undefined, null, 0, ""]) {
      assert.equal(engine.generate("Hi", { onToken: () => harmless }).ids.length, 8);
    }
  });

  test(`${runtime}: an exception in onToken stops the reply and comes out of generate`, () => {
    const fake = new FakeLibrary();
    const engine = engineOn(fake);
    for (const thrown of [new Error("mine"), undefined]) {
      let caught = "nothing";
      try {
        engine.generate("Hi", { onToken: ({ id }) => { if (id === 7) throw thrown; } });
      } catch (error) {
        caught = error;
      }
      assert.equal(caught, thrown);
      assert.deepEqual([fake.answers.pop(), fake.callbacks.size], [[1, 1, 0], 0]);
    }
    assert.equal(engine.generate("Hi").ids.length, 8);
  });

  test(`${runtime}: onToken can neither call nor close its own engine`, () => {
    const fake = new FakeLibrary();
    const engine = engineOn(fake);
    for (const inside of [() => engine.generate("again"), () => engine.close()]) {
      assert.throws(() => engine.generate("Hi", { onToken: inside }), /onToken cannot/);
    }
    assert.deepEqual([fake.calls.length, fake.closed], [2, []]);
  });

  test(`${runtime}: a failure after some tokens still throws, with its code and words`, () => {
    const seen = [];
    const late = engineOn(new FakeLibrary({ code: -4, codeAfter: 2 }));
    const onToken = ({ id }) => void seen.push(id);
    assert.throws(() => late.generate("Hi", { onToken }), { name: "TensorfoldError", code: -4 });
    assert.deepEqual(seen, IDS.slice(0, 2));
    for (const code of [-1, -2, -3, -4, -5, -6, -7, -8, -10]) {
      assert.throws(() => engineOn(new FakeLibrary({ code })).generate("Hi"), { code, message: `text for ${code}` });
    }
  });

  test(`${runtime}: options, prompts, paths and images reach the library byte for byte`, () => {
    const fake = new FakeLibrary();
    const engine = engineOn(fake, { draft: "/models/draft", maxContext: 4096 });
    assert.deepEqual(fake.opened, [["/models/fake", "/models/draft", 4096]]);
    const packed = (ints, floats, seed, flags) => {
      const view = new DataView(new ArrayBuffer(56));
      for (const [at, value] of ints) view.setUint32(at, value, true);
      for (const [at, value] of floats) view.setFloat32(at, value, true);
      view.setBigUint64(24, seed, true);
      flags.forEach((flag, i) => view.setUint8(32 + i, flag));
      return new Uint8Array(view.buffer);
    };
    engine.generate("\u00e9");
    assert.deepEqual(fake.calls.at(-1).options, packed([[0, 256]], [[8, 1], [36, 1]], 42n, [0, 0, 1]));
    assert.deepEqual(fake.calls.at(-1).prompt, [0xc3, 0xa9]);
    engine.generate(Uint8Array.of(97, 0, 255), {
      images: ["one.png", new URL("file:///two.png")], maxTokens: 2 ** 32 - 1, temperature: 0.5, topP: 0.25, topK: 7,
      minP: 0.125, seed: 2n ** 64n - 1n, enableThinking: true, useChatTemplate: true, stopOnEos: false,
      repetitionPenalty: 1.5, frequencyPenalty: -2, presencePenalty: 0.75,
    });
    const last = fake.calls.at(-1);
    const floats = [[4, 0.5], [8, 0.25], [16, 0.125], [36, 1.5], [40, -2], [44, 0.75]];
    assert.deepEqual(last.options, packed([[0, 2 ** 32 - 1], [12, 7]], floats, 2n ** 64n - 1n, [1, 1, 0]));
    assert.deepEqual([last.prompt, last.images], [[97, 0, 255], ["one.png", "/two.png"]]);
    engine.generate("");
    assert.equal(fake.calls.at(-1).prompt, null);
  });

  test(`${runtime}: a value that does not fit is refused before the call`, () => {
    const fake = new FakeLibrary();
    const engine = engineOn(fake);
    const bad = [
      [{ maxTokens: -1 }, RangeError], [{ maxTokens: 2 ** 32 }, RangeError], [{ maxTokens: 1.5 }, RangeError],
      [{ topK: NaN }, RangeError], [{ seed: 2n ** 64n }, RangeError], [{ seed: 2 ** 60 }, RangeError],
      [{ temperature: "0" }, TypeError], [{ stopOnEos: "false" }, TypeError], [{ max_tokens: 5 }, TypeError],
      [{ images: ["a\0b"] }, TypeError],
    ];
    for (const [options, kind] of bad) {
      assert.throws(() => engine.generate("Hi", options), kind, Object.keys(options)[0]);
    }
    assert.throws(() => engine.generate(5), TypeError);
    assert.throws(() => engineOn(fake, { maxContext: -1 }), RangeError);
    assert.deepEqual(fake.calls, []);
  });

  test(`${runtime}: open explains a failure, and close happens once`, () => {
    const failing = new FakeLibrary({ openError: "FileNotFound" });
    const message = "could not open /models/fake: FileNotFound";
    assert.throws(() => engineOn(failing), { name: "TensorfoldError", message });
    const fake = new FakeLibrary();
    const engine = engineOn(fake);
    engine.close();
    engine[Symbol.dispose]();
    assert.deepEqual(fake.closed, [HANDLE]);
    assert.throws(() => engine.generate("Hi"), /closed/);
    const old = new FakeLibrary({ abi: 2 });
    assert.throws(() => load(old), /ABI 2, not 1/);
    assert.equal(old.unloaded, 1);
  });

  test(`${runtime}: a cut-off character stays in the bytes, and a leading BOM or a bad byte survives`, () => {
    const cut = engineOn(new FakeLibrary({ script: SCRIPT.slice(0, 3) })).generate("Hi");
    assert.deepEqual([cut.text, cut.bytes.length], ["Hello, ", 9]);
    const odd = [[0xef, 0xbb], [0xbf, 97], [0xff], [0xe2, 0x82], [98]];
    const script = odd.map((bytes, id) => [id, Uint8Array.from(bytes)]);
    const reply = engineOn(new FakeLibrary({ script })).generate("Hi");
    assert.equal(reply.text, "\ufeffa\ufffd\ufffdb");
  });
}

test("the library path is absolute, and a missing file or a runtime without FFI is named", async () => {
  const saved = process.env.TENSORFOLD_LIB;
  try {
    delete process.env.TENSORFOLD_LIB;
    assert.equal(libraryPath(), resolve(import.meta.dirname, "../../engines", libraryPath().split(/engines[\\/]/)[1]));
    process.env.TENSORFOLD_LIB = resolve("missing.so");
    await assert.rejects(open("/models/fake"), /no TensorFold library at .*missing\.so/);
  } finally {
    if (saved === undefined) delete process.env.TENSORFOLD_LIB;
    else process.env.TENSORFOLD_LIB = saved;
  }
  if (!process.versions.bun && !globalThis.Deno && !process.execArgv.includes("--experimental-ffi")) {
    const opened = open("/models/fake", { library: import.meta.filename });
    await assert.rejects(opened, (error) => !(error instanceof TensorfoldError));
  }
});
