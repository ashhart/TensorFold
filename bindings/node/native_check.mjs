// Streams from a compiled bindings/c/fake_engine.c through this runtime's own FFI: native_check.mjs LIBRARY.
import assert from "node:assert/strict";
import process from "node:process";
import { open, TensorfoldError } from "./tensorfold.mjs";

const library = process.argv[2];
const engine = await open("/model", { library });
assert.deepEqual([engine.backend, engine.device, engine.arch, engine.hasVision], ["fake", "Fake GPU", "script", false]);

const seen = [];
const reply = engine.generate("Hi", { onToken: (token) => void seen.push(token) });
assert.equal(reply.text, "Hello, \u{1f600}\0 w\u00f6rld");
assert.deepEqual(reply.bytes, new TextEncoder().encode(reply.text));
assert.deepEqual(reply.ids, [101, 4294967295, 7, 8, 9, 10, 11, 12]);
assert.deepEqual(seen.map(({ id }) => id), reply.ids);
assert.deepEqual([reply.stats.promptTokens, reply.stats.completionTokens, reply.stats.tokPerSec], [2, 8, 250.25]);

const stopped = engine.generate("Hi", { onToken: ({ id }) => id !== 7 });
assert.deepEqual([stopped.ids, stopped.stats.completionTokens], [[101, 4294967295, 7], 3]);
const mine = new Error("mine");
assert.throws(() => engine.generate("Hi", { onToken: () => { throw mine; } }), (error) => error === mine);
for (const [prompt, options, code] of [["", {}, -5], ["Hi", { topP: 0 }, -8], ["fail", {}, -4]]) {
  const refused = (error) => error instanceof TensorfoldError && error.code === code;
  assert.throws(() => engine.generate(prompt, options), refused);
}
assert.equal(engine.generate("Hi", { maxTokens: 2 }).text, "Hello, ");
engine.close();
await assert.rejects(open("/missing", { library }), /could not open \/missing: FileNotFound/);
console.log("the native check passed");
