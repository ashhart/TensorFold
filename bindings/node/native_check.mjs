// Streams from a compiled bindings/c/fake_engine.c through this runtime's own FFI: native_check.mjs LIBRARY.
import assert from "node:assert/strict";
import process from "node:process";
import { CODES, open, TensorfoldError } from "./tensorfold.mjs";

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
for (const [prompt, options, code] of [
  ["", {}, CODES.NO_PROMPT], ["fail", {}, CODES.ENGINE_FAILED], ["Hi", { topP: 0 }, CODES.BAD_OPTION],
  ["Hi", { images: ["/image.png", "/image.png"] }, CODES.NO_VISION],
  ["Hi", { images: ["/image.png", "/other.png"] }, CODES.BAD_IMAGE],
]) {
  const refused = (error) => error instanceof TensorfoldError && error.code === code;
  assert.throws(() => engine.generate(prompt, options), refused);
}
assert.equal(engine.generate("Hi", { maxTokens: 2 }).text, "Hello, ");

// The C side prints what it received, so a field at the wrong offset or of the wrong type shows here.
const set = {
  maxTokens: 11, temperature: 0.5, topP: 0.25, topK: 12, minP: 0.125, seed: 2n ** 64n - 1n, enableThinking: true,
  repetitionPenalty: 1.5, frequencyPenalty: -0.75, presencePenalty: 2,
};
const received = engine.generate("options", set);
assert.equal(received.text, "11 0.5 0.25 12 0.125 18446744073709551615 1 0 1 0 1.5 -0.75 2 0");
assert.deepEqual(Object.values(received.stats), [7, 1, 3, 4, 5, 6, 7.5, 8.5, 9.5, 250.25]);
assert.equal(engine.generate("options").text, "256 0 1 0 0 42 0 0 1 0 1 0 0 0");
engine.close();
await assert.rejects(open("/missing", { library }), /could not open \/missing: FileNotFound/);
console.log("the native check passed");
