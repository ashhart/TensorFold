// JavaScript binding for include/tensorfold.h on Bun, Deno and Node.js 26.1 or newer. No packages.
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

export const ABI_VERSION = 1;

// Each function's result type, then its argument types.
export const FUNCTIONS = {
  tensorfold_abi_version: ["u32"],
  tensorfold_version: ["pointer"],
  tensorfold_backend: ["pointer"],
  tensorfold_error_text: ["pointer", "i32"],
  tensorfold_open: ["pointer", "buffer", "buffer", "u32", "buffer"],
  tensorfold_close: ["void", "pointer"],
  tensorfold_device_name: ["pointer", "pointer"],
  tensorfold_arch_name: ["pointer", "pointer"],
  tensorfold_has_vision: ["u8", "pointer"],
  tensorfold_generate: [
    "i32", "pointer", "buffer", "usize", "buffer", "u32", "buffer", "function", "pointer", "buffer",
  ],
};
export const TOKEN_CALLBACK = ["u8", "pointer", "u32", "pointer", "usize"];

// Name, type, byte offset and default. The defaults are TENSORFOLD_OPTIONS_DEFAULT.
export const OPTIONS = [
  ["maxTokens", "u32", 0, 256],
  ["temperature", "f32", 4, 0],
  ["topP", "f32", 8, 1],
  ["topK", "u32", 12, 0],
  ["minP", "f32", 16, 0],
  ["seed", "u64", 24, 42n],
  ["enableThinking", "bool", 32, false],
  ["useChatTemplate", "bool", 33, false],
  ["stopOnEos", "bool", 34, true],
  ["repetitionPenalty", "f32", 36, 1],
  ["frequencyPenalty", "f32", 40, 0],
  ["presencePenalty", "f32", 44, 0],
];
export const OPTIONS_SIZE = 56;

export const STATS = [
  ["promptTokens", "u32", 0],
  ["completionTokens", "u32", 4],
  ["rounds", "u32", 8],
  ["draftsAccepted", "u32", 12],
  ["draftsProposed", "u32", 16],
  ["cachedTokens", "u32", 20],
  ["prefillMs", "f64", 24],
  ["decodeMs", "f64", 32],
  ["totalMs", "f64", 40],
  ["tokPerSec", "f64", 48],
];
export const STATS_SIZE = 56;

/** The library refused or failed. `code` is generate's result, or null when nothing was generated. */
export class TensorfoldError extends Error {
  constructor(message, code = null) {
    super(message);
    this.name = "TensorfoldError";
    this.code = code;
  }
}

/** DataView setters wrap a number that does not fit, so check it first. */
function wholeNumber(name, value, bits) {
  const whole = typeof value === "bigint" || Number.isSafeInteger(value) ? BigInt(value) : -1n;
  if (whole < 0n || whole >= 1n << BigInt(bits)) {
    throw new RangeError(`${name} must be a whole number from 0 to 2**${bits} - 1, not ${String(value)}`);
  }
  return whole;
}

function encodeOptions(given) {
  const known = OPTIONS.map(([name]) => name);
  const unknown = Object.keys(given).find((name) => !known.includes(name));
  if (unknown !== undefined) throw new TypeError(`unknown option ${unknown}; the options are ${known.join(", ")}`);
  const view = new DataView(new ArrayBuffer(OPTIONS_SIZE));
  for (const [name, type, offset, standard] of OPTIONS) {
    const value = given[name] ?? standard;
    if (type === "u32") view.setUint32(offset, Number(wholeNumber(name, value, 32)), true);
    else if (type === "u64") view.setBigUint64(offset, wholeNumber(name, value, 64), true);
    else if (type === "f32" && typeof value === "number") view.setFloat32(offset, value, true);
    else if (type === "bool" && typeof value === "boolean") view.setUint8(offset, value ? 1 : 0);
    else throw new TypeError(`${name} cannot be ${String(value)}`);
  }
  return new Uint8Array(view.buffer);
}

function decodeStats(bytes) {
  const view = new DataView(bytes.buffer);
  const read = (type, offset) => (type === "u32" ? view.getUint32(offset, true) : view.getFloat64(offset, true));
  return Object.fromEntries(STATS.map(([name, type, offset]) => [name, read(type, offset)]));
}

/** Bytes in their own ArrayBuffer, which no garbage collector moves while the library reads it. */
function pinned(source) {
  const bytes = new Uint8Array(new ArrayBuffer(source.length));
  bytes.set(source);
  return bytes;
}

function cPath(value) {
  const path = value instanceof URL ? fileURLToPath(value) : value;
  if (typeof path !== "string" || path.includes("\0")) throw new TypeError(`not a usable path: ${String(value)}`);
  return pinned(new TextEncoder().encode(`${path}\0`));
}

/** One loaded model. Call close() when done, or declare it with `using`. */
export class Engine {
  #native;
  #handle;
  #busy = false;

  constructor(native, model, { draft = null, maxContext = 0 } = {}) {
    const reason = new BigUint64Array(new ArrayBuffer(8));
    const context = Number(wholeNumber("maxContext", maxContext, 32));
    const { symbols } = native;
    const handle = symbols.tensorfold_open(cPath(model), draft === null ? null : cPath(draft), context, reason);
    if (!handle) {
      const why = reason[0] === 0n ? "no reason given" : native.text(native.pointer(reason[0]));
      throw new TensorfoldError(`could not open ${String(model)}: ${why}`);
    }
    this.#native = native;
    this.#handle = handle;
    this.backend = native.text(symbols.tensorfold_backend());
    this.device = native.text(symbols.tensorfold_device_name(handle));
    this.arch = native.text(symbols.tensorfold_arch_name(handle));
    this.hasVision = symbols.tensorfold_has_vision(handle) !== 0;
  }

  /** Write one reply, giving onToken each { id, bytes, text }; false stops it. Blocks this thread meanwhile. */
  generate(prompt, { onToken = null, images = [], ...options } = {}) {
    if (this.#busy) throw new Error("onToken cannot call the engine that is calling it");
    if (!this.#handle) throw new Error("the engine is closed");
    const native = this.#native;
    const given = typeof prompt === "string" ? new TextEncoder().encode(prompt) : prompt;
    if (!(given instanceof Uint8Array)) throw new TypeError("a prompt is a string or a Uint8Array");
    const text = pinned(given);
    const settings = encodeOptions(options);
    const paths = images.map(cPath);
    const table = paths.length ? new BigUint64Array(new ArrayBuffer(8 * paths.length)) : null;
    paths.forEach((path, i) => (table[i] = native.address(path)));
    const stats = new Uint8Array(new ArrayBuffer(STATS_SIZE));

    // ignoreBOM keeps a leading U+FEFF: it is a character of the reply, not a marker on it.
    const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
    const tokens = [];
    let failure = null;
    const callback = native.callback((_userData, id, address, length) => {
      // An exception cannot cross the C frames, so it waits here and stops the reply.
      try {
        const size = Number(length);
        const bytes = size ? native.bytes(address, size) : new Uint8Array(0);
        const token = { id, bytes, text: decoder.decode(bytes, { stream: true }) };
        tokens.push(token);
        return onToken !== null && onToken(token) === false ? 0 : 1;
      } catch (error) {
        failure = { error };
        return 0;
      }
    });
    let code;
    this.#busy = true;
    try {
      code = native.symbols.tensorfold_generate(
        this.#handle, text.length ? text : null, BigInt(text.length), table, paths.length, settings,
        callback.pointer, null, stats,
      );
    } finally {
      this.#busy = false;
      callback.close();
      paths.length = 0; // still in use until here: table holds only their addresses
    }
    if (failure) throw failure.error;
    if (code !== 0) throw new TensorfoldError(native.text(native.symbols.tensorfold_error_text(code)), code);
    return {
      text: tokens.map((token) => token.text).join(""),
      bytes: joined(tokens.map((token) => token.bytes)),
      ids: tokens.map((token) => token.id),
      stats: decodeStats(stats),
    };
  }

  /** Free the model. Closing twice is fine. */
  close() {
    if (this.#busy) throw new Error("onToken cannot close the engine that is calling it");
    const handle = this.#handle;
    this.#handle = null;
    if (handle) this.#native.symbols.tensorfold_close(handle);
  }

  [Symbol.dispose]() {
    this.close();
  }
}

function joined(parts) {
  const whole = new Uint8Array(parts.reduce((size, part) => size + part.length, 0));
  let at = 0;
  for (const part of parts) {
    whole.set(part, at);
    at += part.length;
  }
  return whole;
}

function types(names, build) {
  const convert = (name) => names[name] ?? name;
  return ([result, ...args]) => build(args.map(convert), convert(result));
}

function signatures(convert) {
  return Object.fromEntries(Object.entries(FUNCTIONS).map(([name, signature]) => [name, convert(signature)]));
}

/** Each adapter hides one runtime's FFI module; `pointer` turns a 64-bit address into that runtime's pointer. */
export const ADAPTERS = {
  bun(ffi, path) {
    const names = { pointer: "ptr", buffer: "ptr", function: "ptr", usize: "u64" };
    const convert = types(names, (args, returns) => ({ args, returns }));
    const { symbols, close } = ffi.dlopen(path, signatures(convert));
    return {
      symbols,
      close,
      pointer: Number,
      text: (pointer) => new ffi.CString(pointer).toString(),
      bytes: (pointer, length) => new Uint8Array(ffi.toArrayBuffer(pointer, 0, length)).slice(),
      address: (bytes) => BigInt(ffi.ptr(bytes)),
      callback(fn) {
        const made = new ffi.JSCallback(fn, convert(TOKEN_CALLBACK));
        return { pointer: made.ptr, close: () => made.close() };
      },
    };
  },

  deno(ffi, path) {
    // `callback` tells the Deno versions that have this flag which function calls back into JavaScript.
    const reenters = (parameters) => parameters.includes("function");
    const convert = types({}, (parameters, result) => ({ parameters, result, callback: reenters(parameters) }));
    const library = ffi.dlopen(path, signatures(convert));
    return {
      symbols: library.symbols,
      close: () => library.close(),
      pointer: (address) => ffi.UnsafePointer.create(address),
      text: (pointer) => new ffi.UnsafePointerView(pointer).getCString(),
      bytes: (pointer, length) => new Uint8Array(new ffi.UnsafePointerView(pointer).getArrayBuffer(length)).slice(),
      address: (bytes) => BigInt(ffi.UnsafePointer.value(ffi.UnsafePointer.of(bytes))),
      callback(fn) {
        const made = new ffi.UnsafeCallback(convert(TOKEN_CALLBACK), fn);
        return { pointer: made.pointer, close: () => made.close() };
      },
    };
  },

  node(ffi, path) {
    // Node.js 26.1 also took `parameters` and `result`; later versions document these two names only.
    const convert = types({ buffer: "pointer", usize: "u64" }, (args, result) => ({ arguments: args, return: result }));
    const { lib, functions } = ffi.dlopen(path, signatures(convert));
    return {
      symbols: functions,
      close: () => lib.close(),
      pointer: (address) => address,
      text: (pointer) => ffi.toString(pointer),
      bytes: (pointer, length) => new Uint8Array(ffi.toBuffer(pointer, length)),
      address: (bytes) => ffi.getRawPointer(bytes.buffer),
      callback(fn) {
        const pointer = lib.registerCallback(convert(TOKEN_CALLBACK), fn);
        return { pointer, close: () => lib.unregisterCallback(pointer) };
      },
    };
  },
};

async function thisRuntime() {
  if (globalThis.Bun) return [ADAPTERS.bun, await import("bun:ffi")];
  if (globalThis.Deno) return [ADAPTERS.deno, globalThis.Deno];
  try {
    return [ADAPTERS.node, await import("node:ffi")];
  } catch (cause) {
    const hint = "it came in 26.1, at first behind --experimental-ffi. Bun and Deno have their own";
    throw new Error(`Node.js ${process.versions.node} has no node:ffi module here: ${hint}`, { cause });
  }
}

/** What open() loads: TENSORFOLD_LIB, else this checkout's build output. Never a file of the current directory. */
export function libraryPath() {
  if (process.env.TENSORFOLD_LIB) return resolve(process.env.TENSORFOLD_LIB);
  const built = { darwin: "mlx_tf/zig-out/lib/libmlxtf.dylib", win32: "vulkan_tf/zig-out/bin/vulkantf.dll" };
  const name = built[process.platform] ?? "vulkan_tf/zig-out/lib/libvulkantf.so";
  return fileURLToPath(new URL(`../../engines/${name}`, import.meta.url));
}

/** Check that a loaded library speaks this file's ABI version. */
export function checked(native) {
  const version = native.symbols.tensorfold_abi_version();
  if (version === ABI_VERSION) return native;
  native.close();
  throw new TensorfoldError(`this library speaks TensorFold ABI ${version}, not ${ABI_VERSION}`);
}

/** Load the library and open a model: `const engine = await open("/models/qwen", { maxContext: 8192 })`. */
export async function open(model, { library = null, ...settings } = {}) {
  const path = library === null ? libraryPath() : resolve(library);
  if (!existsSync(path)) throw new Error(`no TensorFold library at ${path}; build an engine or set TENSORFOLD_LIB`);
  const [adapter, ffi] = await thisRuntime();
  return new Engine(checked(adapter(ffi, path)), model, settings);
}
