import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const page = readFileSync(new URL('../../zig/src/server/dashboard.html', import.meta.url), 'utf8');

function dashboard() {
  const labels = [], elements = {};
  const canvas = new Proxy({ fillText: text => labels.push(String(text)) }, { get: (o, k) => o[k] ?? (() => {}) });
  const document = { hidden: true, getElementById: id => elements[id] ??= {
    style: {}, parentElement: { style: {} }, getContext: () => canvas, getBoundingClientRect: () => ({ width: 400, height: 100 }),
  } };
  let ms = 0;
  const { apply, draw } = runInNewContext(page.split('<script>')[1].split('</script>')[0] + '\n;({apply, draw})', {
    document, window: {}, location: { pathname: '/dashboard' }, Date: { now: () => ms },
    getComputedStyle: () => ({ getPropertyValue: key => key }), requestAnimationFrame() {}, setInterval() {},
  });
  const poll = (seconds, stats) => {
    ms = seconds * 1000;
    apply(stats);
    for (let i = 0; i < 100; i++) { labels.length = 0; draw(); }
    return labels.slice(0, 2);
  };
  return Object.assign(poll, { elements, labels });
}

const fill = (left, run = 1) => ({ fill_run: run, fill_prompt_tokens: 5000, fill_tokens_left: left, prefill_tokens_per_second: 0 });

test('the dial follows chunk progress, then ignores a late prefill rate during decode', () => {
  const poll = dashboard();
  poll(0, fill(5000));
  poll(1, fill(5000));
  assert.deepEqual(poll(4, fill(3400)), ['400', 'tok/s prefill']);
  assert.deepEqual(poll(5, fill(3400)), ['400', 'tok/s prefill']);
  assert.deepEqual(poll(6, { prefill_tokens_per_second: 420, decode_tokens_per_second: 60 }), ['60.0', 'tok/s decode']);
});

test('cache restores do not inflate speed; changed runs, restarts and idle reset the dial', () => {
  const poll = dashboard();
  const sample = (left, n) => ({ ...fill(left), prefill_reuse: { prefill_compute: n } });
  poll(0, sample(5000, 100));
  assert.deepEqual(poll(1, sample(3000, 100)), ['1 s', 'prefilling']);
  assert.deepEqual(poll(3, sample(1500, 1300)), ['400', 'tok/s prefill']);
  assert.deepEqual(poll(4, fill(1400, 2)), ['0 s', 'prefilling']);
  assert.deepEqual(poll(5, fill(1000, 2)), ['400', 'tok/s prefill']);
  assert.deepEqual(poll(6, fill(2000, 2)), ['0 s', 'prefilling']);
  assert.deepEqual(poll(7, { prefill_tokens_per_second: 500 }), ['0.0', 'tok/s decode']);
});

test('a new fill with unknown progress ignores the completed prefill rate', () => {
  const poll = dashboard();
  const decode = { fill_run: 1, decode_tokens_per_second: 60, prefill_tokens_per_second: 420 };
  const unknown = { fill_run: 2, fill_unknown: true, prefill_tokens_per_second: 420 };
  assert.deepEqual(poll(0, decode), ['60.0', 'tok/s decode']);
  assert.deepEqual(poll(1, unknown), ['0 s', 'prefilling']);
});

test('unknown progress is distinct from idle and the dial follows recent chunks', () => {
  const poll = dashboard();
  assert.deepEqual(poll(0, { fill_unknown: true }), ['0 s', 'prefilling']);
  for (let i = 0; i <= 4; i++) poll(i, fill(5000 - i * 100));
  for (let i = 1; i <= 3; i++) poll(4 + i, fill(4600 - i * 500));
  assert.deepEqual(poll(8, fill(2600)), ['500', 'tok/s prefill']);
});

test('a single large chunk gives immediate feedback without inventing a speed', () => {
  const poll = dashboard();
  poll(0, fill(5000));
  poll(12, fill(5000));
  assert.equal(poll.labels[0], '12 s');
  assert.equal(poll.labels[1], 'prefilling');
  assert.equal(poll.elements.pavg.innerHTML, '—');
  assert.deepEqual(poll(13, { ...fill(1100), decode_tokens_per_second: 50 }), ['300', 'tok/s prefill']);
  assert.ok(poll.labels.includes('50.0 tok/s decode'));
  assert.match(poll.elements.fillcap.textContent, /~4 s$/);
});

test('Avg prefill accepts the same completed rate after a polling gap', () => {
  const poll = dashboard();
  const done = { prefill_tokens_per_second: 420, decode_tokens_per_second: 60 };
  poll(0, done);
  assert.match(poll.elements.pavg.innerHTML, /^420 /);
  poll(301, done);
  assert.match(poll.elements.pavg.innerHTML, /^420 /);
});

test('Avg prefill counts each observed completed rate once and expires after five minutes', () => {
  const poll = dashboard();
  const done = rate => ({ prefill_tokens_per_second: rate, decode_tokens_per_second: 60 });
  poll(0, fill(5000));
  poll(4, fill(3400));
  assert.match(poll.elements.pavg.innerHTML, /^400 /);
  poll(5, done(420));
  poll(6, done(420));
  poll(9, {});
  assert.match(poll.elements.pavg.innerHTML, /^420 /);
  poll(10, fill(5000, 2));
  poll(20, done(380));
  assert.match(poll.elements.pavg.innerHTML, /^400 /);
  poll(306, {});
  assert.match(poll.elements.pavg.innerHTML, /^380 /);
  poll(321, {});
  assert.equal(poll.elements.pavg.innerHTML, '—');
});
