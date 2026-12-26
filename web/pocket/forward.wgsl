// One llama token step in 32-bit integers. A double is vec2u(low, high), since WGSL has no f64.

struct Op {
  count: u32, cols: u32, weight: u32, weight2: u32,
  src: u32, dst: u32, stride: u32, residual: u32,
  heads: u32, group: u32, width: u32, capacity: u32,
  scores: u32, spare: u32, trig: u32, eps_low: u32,
  eps_high: u32, by_low: u32, by_high: u32, size_low: u32,
  size_high: u32, bits: u32, span: u32, scales: u32,
  biases: u32,
}

struct Now { position: u32 }

struct Parts { negative: u32, exponent: i32, words: vec2u }

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read_write> state: array<u32>;
@group(0) @binding(2) var<uniform> op: Op;
@group(1) @binding(0) var<uniform> now: Now;

const SIGN = 0x80000000u;
const ZERO = vec2u(0u, 0u);
const HALF = vec2u(0u, 0x3fe00000u);
const ONE = vec2u(0u, 0x3ff00000u);
const TWO = vec2u(0u, 0x40000000u);
const INFINITE = vec2u(0u, 0x7ff00000u);
const NOT_A_NUMBER = vec2u(0u, 0x7ff80000u);

fn add_words(a: vec2u, b: vec2u) -> vec2u {
  let low = a.x + b.x;
  return vec2u(low, a.y + b.y + u32(low < a.x));
}

fn sub_words(a: vec2u, b: vec2u) -> vec2u {
  return vec2u(a.x - b.x, a.y - b.y - u32(a.x < b.x));
}

fn less_words(a: vec2u, b: vec2u) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// Shifts left by 0 to 63 bits.
fn shift_left(a: vec2u, n: u32) -> vec2u {
  if (n == 0u) { return a; }
  if (n >= 32u) { return vec2u(0u, a.x << (n - 32u)); }
  return vec2u(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}

// Shifts right by any count and keeps every lost bit in bit 0, so a later rounding still sees it.
fn shift_right_sticky(a: vec2u, n: u32) -> vec2u {
  if (n == 0u) { return a; }
  if (n < 32u) {
    let lost = u32((a.x << (32u - n)) != 0u);
    return vec2u((a.x >> n) | (a.y << (32u - n)) | lost, a.y >> n);
  }
  if (n == 32u) { return vec2u(a.y | u32(a.x != 0u), 0u); }
  if (n < 64u) {
    let lost = u32(((a.y << (64u - n)) | a.x) != 0u);
    return vec2u((a.y >> (n - 32u)) | lost, 0u);
  }
  return vec2u(u32((a.x | a.y) != 0u), 0u);
}

fn leading_zeros(a: vec2u) -> u32 {
  if (a.y == 0u) { return 32u + countLeadingZeros(a.x); }
  return countLeadingZeros(a.y);
}

fn mul_words(a: u32, b: u32) -> vec2u {
  let a0 = a & 0xffffu;
  let a1 = a >> 16u;
  let b0 = b & 0xffffu;
  let b1 = b >> 16u;
  let low = a0 * b0;
  let middle = a1 * b0 + (low >> 16u);
  let carry = a0 * b1 + (middle & 0xffffu);
  return vec2u((carry << 16u) | (low & 0xffffu), a1 * b1 + (middle >> 16u) + (carry >> 16u));
}

fn field_of(a: vec2u) -> u32 {
  return (a.y >> 20u) & 0x7ffu;
}

fn is_zero(a: vec2u) -> bool {
  return (a.x | (a.y & 0x7fffffffu)) == 0u;
}

fn is_nan(a: vec2u) -> bool {
  return field_of(a) == 0x7ffu && (a.x | (a.y & 0xfffffu)) != 0u;
}

// Rounds to nearest even. `words` has its leading 1 at bit 62, so 10 bits lie below the fraction.
fn pack(negative: u32, exponent: i32, words: vec2u) -> vec2u {
  if (exponent >= 2047) { return vec2u(0u, negative | 0x7ff00000u); }
  var e = exponent;
  var m = words;
  if (e < 1) {
    m = shift_right_sticky(m, u32(1 - e));
    e = 1;
  }
  let tie = (m.x & 0x3ffu) == 0x200u;
  m = add_words(m, vec2u(0x200u, 0u));
  let low = (m.x >> 10u) | (m.y << 22u);
  return vec2u(select(low, low & 0xfffffffeu, tie), (negative | (u32(e - 1) << 20u)) + (m.y >> 10u));
}

// A nonzero finite double as a 53-bit integer with its leading 1 at bit 52.
fn unpack(a: vec2u) -> Parts {
  let negative = a.y & SIGN;
  let field = field_of(a);
  let words = vec2u(a.x, a.y & 0xfffffu);
  if (field != 0u) { return Parts(negative, i32(field), vec2u(words.x, words.y | 0x100000u)); }
  let shift = leading_zeros(words) - 11u;
  return Parts(negative, 1 - i32(shift), shift_left(words, shift));
}

fn f64_add(a: vec2u, b: vec2u) -> vec2u {
  let swapped = less_words(vec2u(a.x, a.y & 0x7fffffffu), vec2u(b.x, b.y & 0x7fffffffu));
  let big = select(a, b, swapped);
  let small = select(b, a, swapped);
  let differ = ((a.y ^ b.y) & SIGN) != 0u;
  let big_field = field_of(big);
  let small_field = field_of(small);
  if (big_field == 0x7ffu) {
    if (is_nan(big) || (differ && small_field == 0x7ffu)) { return NOT_A_NUMBER; }
    return big;
  }
  let big_lead = select(0u, 0x100000u, big_field != 0u);
  let small_lead = select(0u, 0x100000u, small_field != 0u);
  var e = max(big_field, 1u);
  var m = shift_left(vec2u(big.x, (big.y & 0xfffffu) | big_lead), 10u);
  let aligned = shift_left(vec2u(small.x, (small.y & 0xfffffu) | small_lead), 10u);
  let other = shift_right_sticky(aligned, e - max(small_field, 1u));
  if (differ) {
    m = sub_words(m, other);
    if ((m.x | m.y) == 0u) { return ZERO; }
  } else {
    m = add_words(m, other);
    if ((m.x | m.y) == 0u) { return a; }
    if (m.y >= SIGN) {
      m = shift_right_sticky(m, 1u);
      e += 1u;
    }
  }
  let shift = leading_zeros(m) - 1u;
  return pack(big.y & SIGN, i32(e) - i32(shift), shift_left(m, shift));
}

fn f64_sub(a: vec2u, b: vec2u) -> vec2u {
  return f64_add(a, vec2u(b.x, b.y ^ SIGN));
}

fn f64_mul(a: vec2u, b: vec2u) -> vec2u {
  let negative = (a.y ^ b.y) & SIGN;
  if (field_of(a) == 0x7ffu || field_of(b) == 0x7ffu) {
    if (is_nan(a) || is_nan(b) || is_zero(a) || is_zero(b)) { return NOT_A_NUMBER; }
    return vec2u(0u, negative | 0x7ff00000u);
  }
  if (is_zero(a) || is_zero(b)) { return vec2u(0u, negative); }
  let p = unpack(a);
  let q = unpack(b);
  let x = shift_left(p.words, 10u);
  let y = shift_left(q.words, 11u);
  let low = mul_words(x.x, y.x);
  let left = mul_words(x.x, y.y);
  let right = mul_words(x.y, y.x);
  let first = low.y + left.x;
  let second = first + right.x;
  let carry = u32(first < low.y) + u32(second < first);
  var top = add_words(mul_words(x.y, y.y), vec2u(left.y, 0u));
  top = add_words(add_words(top, vec2u(right.y, 0u)), vec2u(carry, 0u));
  top.x |= u32((second | low.x) != 0u);
  var e = p.exponent + q.exponent - 1022;
  if (top.y < 0x40000000u) {
    top = shift_left(top, 1u);
    e -= 1;
  }
  return pack(negative, e, top);
}

fn f64_div(a: vec2u, b: vec2u) -> vec2u {
  let negative = (a.y ^ b.y) & SIGN;
  if (is_nan(a) || is_nan(b)) { return NOT_A_NUMBER; }
  if (field_of(a) == 0x7ffu || is_zero(b)) {
    if (field_of(b) == 0x7ffu || is_zero(a)) { return NOT_A_NUMBER; }
    return vec2u(0u, negative | 0x7ff00000u);
  }
  if (field_of(b) == 0x7ffu || is_zero(a)) { return vec2u(0u, negative); }
  let p = unpack(a);
  let q = unpack(b);
  var e = p.exponent - q.exponent + 1023;
  var rest = p.words;
  if (less_words(rest, q.words)) {
    rest = shift_left(rest, 1u);
    e -= 1;
  }
  var quotient = ZERO;
  for (var i = 0u; i < 55u; i++) {
    quotient = shift_left(quotient, 1u);
    if (!less_words(rest, q.words)) {
      rest = sub_words(rest, q.words);
      quotient.x |= 1u;
    }
    rest = shift_left(rest, 1u);
  }
  quotient = shift_left(quotient, 8u);
  quotient.x |= u32((rest.x | rest.y) != 0u);
  return pack(negative, e, quotient);
}

fn f64_sqrt(a: vec2u) -> vec2u {
  if (is_zero(a)) { return a; }
  if (is_nan(a) || a.y >= SIGN) { return NOT_A_NUMBER; }
  if (field_of(a) == 0x7ffu) { return a; }
  let p = unpack(a);
  let odd = u32(p.exponent + 1) & 1u;
  var digits = shift_left(p.words, 10u + odd);
  var rest = ZERO;
  var root = ZERO;
  for (var i = 0u; i < 55u; i++) {
    rest = shift_left(rest, 2u);
    rest.x |= digits.y >> 30u;
    digits = shift_left(digits, 2u);
    var trial = shift_left(root, 2u);
    trial.x |= 1u;
    root = shift_left(root, 1u);
    if (!less_words(rest, trial)) {
      rest = sub_words(rest, trial);
      root.x |= 1u;
    }
  }
  root = shift_left(root, 8u);
  root.x |= u32((rest.x | rest.y) != 0u);
  return pack(0u, (p.exponent - 1075 - i32(odd)) / 2 + 1049, root);
}

fn f64_from_f32(a: u32) -> vec2u {
  let negative = a & SIGN;
  let field = (a >> 23u) & 255u;
  let fraction = a & 0x7fffffu;
  if (field == 255u) { return select(vec2u(0u, negative | 0x7ff00000u), NOT_A_NUMBER, fraction != 0u); }
  if (field != 0u) { return vec2u(fraction << 29u, negative | ((field + 896u) << 20u) | (fraction >> 3u)); }
  if (fraction == 0u) { return vec2u(0u, negative); }
  let shift = countLeadingZeros(fraction) - 8u;
  let digits = (fraction << shift) & 0x7fffffu;
  return vec2u(digits << 29u, negative | ((897u - shift) << 20u) | (digits >> 3u));
}

fn f32_from_f64(a: vec2u) -> u32 {
  let negative = a.y & SIGN;
  let field = field_of(a);
  if (is_nan(a)) { return 0x7fc00000u; }
  if (field >= 1151u) { return negative | 0x7f800000u; }
  if (field < 873u) { return negative; }
  var m = vec2u((a.x >> 22u) | (((a.y & 0xfffffu) | 0x100000u) << 10u) | u32((a.x << 10u) != 0u), 0u);
  var e = i32(field) - 896;
  if (e < 1) {
    m = shift_right_sticky(m, u32(1 - e));
    e = 1;
  }
  let kept = (m.x + 0x40u) >> 7u;
  return (negative | (u32(e - 1) << 23u)) + select(kept, kept & 0xfffffffeu, (m.x & 0x7fu) == 0x40u);
}

// The product of two f32 values, which a double always holds exactly.
fn f32_product(a: u32, b: u32) -> vec2u {
  let negative = (a ^ b) & SIGN;
  var a_field = (a >> 23u) & 255u;
  var b_field = (b >> 23u) & 255u;
  if (a_field == 255u || b_field == 255u) { return f64_mul(f64_from_f32(a), f64_from_f32(b)); }
  var x = a & 0x7fffffu;
  var y = b & 0x7fffffu;
  if (a_field != 0u) {
    x |= 0x800000u;
  } else {
    if (x == 0u) { return vec2u(0u, negative); }
    let shift = countLeadingZeros(x) - 8u;
    x <<= shift;
    a_field = 1u - shift;
  }
  if (b_field != 0u) {
    y |= 0x800000u;
  } else {
    if (y == 0u) { return vec2u(0u, negative); }
    let shift = countLeadingZeros(y) - 8u;
    y <<= shift;
    b_field = 1u - shift;
  }
  let product = mul_words(x, y);
  let long = product.y >> 15u;
  let words = shift_left(product, 6u - long);
  return vec2u(words.x, negative | ((a_field + b_field + 769u + long) << 20u) | (words.y & 0xfffffu));
}

// Unsigned words in the order of the values, with -0 equal to +0.
fn order_of(a: vec2u) -> vec2u {
  if (is_zero(a)) { return vec2u(0u, SIGN); }
  if (a.y >= SIGN) { return vec2u(~a.x, ~a.y); }
  return vec2u(a.x, a.y | SIGN);
}

fn f64_less(a: vec2u, b: vec2u) -> bool {
  return less_words(order_of(a), order_of(b));
}

// exp(x) as Zig 0.17's compiler_rt rounds it (from musl, MIT).
fn f64_exp(input: vec2u) -> vec2u {
  if (is_nan(input)) { return NOT_A_NUMBER; }
  if (f64_less(vec2u(0xfefa39efu, 0x40862e42u), input)) { return INFINITE; }
  if (f64_less(input, vec2u(0xd52d3051u, 0xc0874910u))) { return ZERO; }
  let high = input.y & 0x7fffffffu;
  var x = input;
  var upper = input;
  var lower = ZERO;
  var k = 0;
  if (high > 0x3fd62e42u) {
    k = select(1i, -1i, input.y >= SIGN);
    if (high > 0x3ff0a2b2u) {
      let near = f64_add(f64_mul(vec2u(0x652b82feu, 0x3ff71547u), input), vec2u(0u, HALF.y | (input.y & SIGN)));
      k *= i32(((near.y & 0xfffffu) | 0x100000u) >> (1043u - field_of(near)));
    }
    let size = u32(abs(k));
    let lead = 31u - countLeadingZeros(size);
    let turns = vec2u(0u, (input.y & SIGN) | ((1023u + lead) << 20u) | ((size << (20u - lead)) & 0xfffffu));
    upper = f64_sub(input, f64_mul(turns, vec2u(0xfee00000u, 0x3fe62e42u)));
    lower = f64_mul(turns, vec2u(0x35793c76u, 0x3dea39efu));
    x = f64_sub(upper, lower);
  } else if (high <= 0x3e300000u) {
    return f64_add(ONE, input);
  }
  let xx = f64_mul(x, x);
  var p = f64_add(vec2u(0xc5d26bf1u, 0xbebbbd41u), f64_mul(xx, vec2u(0x72bea4d0u, 0x3e663769u)));
  p = f64_add(vec2u(0xaf25de2cu, 0x3f11566au), f64_mul(xx, p));
  p = f64_add(vec2u(0x16bebd93u, 0xbf66c16cu), f64_mul(xx, p));
  p = f64_add(vec2u(0x5555553eu, 0x3fc55555u), f64_mul(xx, p));
  let c = f64_sub(x, f64_mul(xx, p));
  let ratio = f64_div(f64_mul(x, c), f64_sub(TWO, c));
  let y = unpack(f64_add(ONE, f64_add(f64_sub(ratio, lower), upper)));
  return pack(0u, y.exponent + k, shift_left(y.words, 10u));
}

fn load(at: u32) -> vec2u {
  return vec2u(state[at], state[at + 1u]);
}

fn store(at: u32, value: vec2u) {
  state[at] = value.x;
  state[at + 1u] = value.y;
}

// f32(sum of weights[first + c] * state[op.src + c]), added left to right.
fn row_sum(first: u32) -> u32 {
  var sum = ZERO;
  for (var c = 0u; c < op.cols; c++) {
    sum = f64_add(sum, f32_product(weights[first + c], state[op.src + c]));
  }
  return f32_from_f64(sum);
}

// Writes a row's product, or adds it to what is there when op.residual is set.
fn put_row(row: u32, value: u32) {
  let at = op.dst + now.position * op.stride + row;
  if (op.residual == 0u) {
    state[at] = value;
  } else {
    state[at] = f32_from_f64(f64_add(f64_from_f32(state[at]), f64_from_f32(value)));
  }
}

// f32(gate / (1 + exp(-gate)) * up)
fn gated(gate_bits: u32, up_bits: u32) -> u32 {
  let g = f64_from_f32(gate_bits);
  let silu = f64_div(g, f64_add(ONE, f64_exp(vec2u(g.x, g.y ^ SIGN))));
  return f32_from_f64(f64_mul(silu, f64_from_f32(up_bits)));
}

@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  state[op.dst + id.x] = weights[op.weight + state[op.src + now.position] * op.count + id.x];
}

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  put_row(id.x, row_sum(op.weight + id.x * op.cols));
}

@compute @workgroup_size(64)
fn gate(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  state[op.dst + id.x] = gated(row_sum(op.weight + id.x * op.cols), row_sum(op.weight2 + id.x * op.cols));
}

@compute @workgroup_size(1)
fn norm_inverse() {
  var sum = ZERO;
  for (var i = 0u; i < op.count; i++) {
    let v = state[op.src + i];
    sum = f64_add(sum, f32_product(v, v));
  }
  let mean = f64_div(sum, vec2u(op.size_low, op.size_high));
  store(op.spare, f64_div(ONE, f64_sqrt(f64_add(mean, vec2u(op.eps_low, op.eps_high)))));
}

@compute @workgroup_size(64)
fn norm_apply(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  let scaled = f64_mul(f64_from_f32(state[op.src + id.x]), load(op.spare));
  state[op.dst + id.x] = f32_from_f64(f64_mul(scaled, f64_from_f32(weights[op.weight + id.x])));
}

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.heads * op.count) { return; }
  let i = id.x % op.count;
  let at = op.dst + now.position * op.stride + (id.x / op.count) * op.width + 2u * i;
  let turn = op.trig + 4u * (now.position * op.count + i);
  let a = f64_from_f32(state[at]);
  let b = f64_from_f32(state[at + 1u]);
  let c = load(turn);
  let s = load(turn + 2u);
  state[at] = f32_from_f64(f64_sub(f64_mul(a, c), f64_mul(b, s)));
  state[at + 1u] = f32_from_f64(f64_add(f64_mul(a, s), f64_mul(b, c)));
}

fn score_at(head: u32, t: u32) -> u32 {
  return op.scores + 2u * (head * op.capacity + t);
}

@compute @workgroup_size(64)
fn attention_score(@builtin(global_invocation_id) id: vec3u) {
  let rows = now.position + 1u;
  if (id.x >= op.heads * rows) { return; }
  let head = id.x / rows;
  let t = id.x % rows;
  let query = op.src + head * op.width;
  let key = op.dst + t * op.stride + (head / op.group) * op.width;
  var sum = ZERO;
  for (var d = 0u; d < op.width; d++) {
    sum = f64_add(sum, f32_product(state[query + d], state[key + d]));
  }
  store(score_at(head, t), f64_mul(sum, vec2u(op.by_low, op.by_high)));
}

@compute @workgroup_size(1)
fn attention_top(@builtin(global_invocation_id) id: vec3u) {
  var top = vec2u(0u, 0xfff00000u);
  for (var t = 0u; t <= now.position; t++) {
    let value = load(score_at(id.x, t));
    if (f64_less(top, value)) { top = value; }
  }
  store(op.spare + 2u * id.x, top);
}

@compute @workgroup_size(64)
fn attention_exp(@builtin(global_invocation_id) id: vec3u) {
  let rows = now.position + 1u;
  if (id.x >= op.heads * rows) { return; }
  let head = id.x / rows;
  let at = score_at(head, id.x % rows);
  store(at, f64_exp(f64_sub(load(at), load(op.spare + 2u * head))));
}

@compute @workgroup_size(1)
fn attention_total(@builtin(global_invocation_id) id: vec3u) {
  var sum = ZERO;
  for (var t = 0u; t <= now.position; t++) {
    sum = f64_add(sum, load(score_at(id.x, t)));
  }
  store(op.spare + 2u * id.x, sum);
}

@compute @workgroup_size(64)
fn attention_share(@builtin(global_invocation_id) id: vec3u) {
  let rows = now.position + 1u;
  if (id.x >= op.heads * rows) { return; }
  let head = id.x / rows;
  let at = score_at(head, id.x % rows);
  store(at, f64_div(load(at), load(op.spare + 2u * head)));
}

@compute @workgroup_size(64)
fn attention_blend(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.heads * op.width) { return; }
  let head = id.x / op.width;
  let first = op.src + (head / op.group) * op.width + id.x % op.width;
  var sum = ZERO;
  for (var t = 0u; t <= now.position; t++) {
    sum = f64_add(sum, f64_mul(load(score_at(head, t)), f64_from_f32(state[first + t * op.stride])));
  }
  state[op.dst + id.x] = f32_from_f64(sum);
}

// The first index of the largest logit is the next token. `spare` keeps 1 + the first position with a bad logit.
@compute @workgroup_size(1)
fn choose() {
  var best = 0u;
  var top = order_of(f64_from_f32(state[op.src]));
  for (var i = 0u; i < op.count; i++) {
    let bits = state[op.src + i];
    if ((bits & 0x7f800000u) == 0x7f800000u && state[op.spare] == 0u) { state[op.spare] = now.position + 1u; }
    let value = order_of(f64_from_f32(bits));
    if (less_words(top, value)) {
      top = value;
      best = i;
    }
  }
  state[op.dst + now.position + 1u] = best;
}

// Runs one of the eight operations per invocation on two input doubles, for the check against WebAssembly.
@compute @workgroup_size(64)
fn self_test(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  let a = load(op.src + 4u * id.x);
  let b = load(op.src + 4u * id.x + 2u);
  var result = ZERO;
  switch (id.x & 7u) {
    case 0u: { result = f64_add(a, b); }
    case 1u: { result = f64_sub(a, b); }
    case 2u: { result = f64_mul(a, b); }
    case 3u: { result = f64_div(a, b); }
    case 4u: { result = f64_sqrt(a); }
    case 5u: { result = f64_exp(a); }
    case 6u: { result = f32_product(a.x, b.x); }
    default: { result = vec2u(f32_from_f64(a), 0u); }
  }
  store(op.dst + 2u * id.x, result);
}
