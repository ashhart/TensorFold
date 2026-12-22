import { describe, it } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  FORBIDDEN_JSON_KEYS,
  JsonStrictError,
  isForbiddenKey,
  parseJsonStrict,
} from '../src/index.js';

describe('json-strict parser', () => {
  it('parses valid JSON strings and UTF-8 Uint8Arrays and exposes forbidden key helpers', () => {
    assert.equal(FORBIDDEN_JSON_KEYS.has('__proto__'), true);
    assert.equal(FORBIDDEN_JSON_KEYS.has('constructor'), true);
    assert.equal(FORBIDDEN_JSON_KEYS.has('prototype'), true);
    assert.equal(isForbiddenKey('__proto__'), true);
    assert.equal(isForbiddenKey('constructor'), true);
    assert.equal(isForbiddenKey('prototype'), true);
    assert.equal(isForbiddenKey('normalKey'), false);

    assert.deepEqual(parseJsonStrict('{"a":1,"b":[true,null,"ok"]}'), { a: 1, b: [true, null, 'ok'] });
    const bytes = new TextEncoder().encode('{"hello":"world","n":42}');
    assert.deepEqual(parseJsonStrict(bytes), { hello: 'world', n: 42 });
    assert.equal(parseJsonStrict('123'), 123);
    // Braces inside string literals must not count toward nesting depth
    assert.deepEqual(parseJsonStrict('{"s":"{{{{{[[[[["}', 1), { s: '{{{{{[[[[[' });
  });

  it('rejects invalid UTF-8, malformed JSON, prototype pollution keys, and excessive nesting', () => {
    assert.throws(
      () => parseJsonStrict(new Uint8Array([0xff, 0xfe, 0xfd])),
      (e: unknown) => e instanceof JsonStrictError && e.code === 'InvalidJson',
    );
    assert.throws(
      () => parseJsonStrict('{bad json'),
      (e: unknown) => e instanceof JsonStrictError && e.code === 'InvalidJson',
    );
    assert.throws(
      () => parseJsonStrict('{}', 0),
      (e: unknown) => e instanceof JsonStrictError && e.code === 'InvalidJson',
    );

    const pollutedPayloads = [
      '{"__proto__":{"polluted":true}}',
      '{"constructor":{"prototype":{"x":1}}}',
      '{"prototype":1}',
      '{"nested":[{"deep":{"__proto__":null}}]}',
      '{"\\u005f\\u005fproto\\u005f\\u005f":{"escaped":1}}',
      '[{"constructor":123}]',
    ];
    for (const payload of pollutedPayloads) {
      assert.throws(
        () => parseJsonStrict(payload),
        (e: unknown) => e instanceof JsonStrictError && e.code === 'PrototypePollution',
        `expected PrototypePollution for ${payload}`,
      );
    }

    assert.deepEqual(parseJsonStrict('{"a":{"b":1}}', 2), { a: { b: 1 } });
    assert.throws(
      () => parseJsonStrict('{"a":{"b":{"c":1}}}', 2),
      (e: unknown) => e instanceof JsonStrictError && e.code === 'NestingTooDeep',
    );
    assert.throws(
      () => parseJsonStrict('[[[1]]]', 2),
      (e: unknown) => e instanceof JsonStrictError && e.code === 'NestingTooDeep',
    );
    assert.throws(
      () => parseJsonStrict('['.repeat(100) + ']'.repeat(100)),
      (e: unknown) => e instanceof JsonStrictError && e.code === 'NestingTooDeep',
    );
  });
});
