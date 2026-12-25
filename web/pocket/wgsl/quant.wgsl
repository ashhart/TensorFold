// Rows of quantized matrices. Compiled after the main forward shader and uses its doubles, bindings and Op.

// Code n: bits [n * op.bits, (n + 1) * op.bits) of the words at op.weight, low bit first, as native repacks them.
fn code_at(n: u32) -> u32 {
  let bit = (n & 31u) * op.bits;
  let at = op.weight + (n >> 5u) * op.bits + (bit >> 5u);
  let shift = bit & 31u;
  let mask = (1u << op.bits) - 1u;
  let low = weights[at] >> shift;
  if (shift + op.bits <= 32u) { return low & mask; }
  return (low | (weights[at + 1u] << (32u - shift))) & mask;
}

// A code from 0 to 255 as FP32 bits.
fn f32_from_code(code: u32) -> u32 {
  if (code == 0u) { return 0u; }
  let lead = 31u - countLeadingZeros(code);
  return ((lead + 127u) << 23u) | ((code << (23u - lead)) & 0x7fffffu);
}

// Value n of an affine matrix: f32(scale * code + bias).
fn affine_value(n: u32) -> u32 {
  let group = n / op.span;
  let scaled = f32_product(weights[op.scales + group], f32_from_code(code_at(n)));
  return f32_from_f64(f64_add(scaled, f64_from_f32(weights[op.biases + group])));
}

struct Sums { coded: vec2u, plain: vec2u }

// n * 2^(field - 150) as a double, for a signed n of at most 53 bits.
fn f64_from_sum(n: vec2u, field: u32) -> vec2u {
  if ((n.x | n.y) == 0u) { return ZERO; }
  let negative = n.y & SIGN;
  let size = select(n, sub_words(ZERO, n), negative != 0u);
  let zeros = leading_zeros(size);
  return pack(negative, i32(field + 936u) - i32(zeros), shift_left(size, zeros - 1u));
}

// The double sums of x * code and of x over one group, from left to right.
fn rounded_sums(x_at: u32, code: u32) -> Sums {
  var coded = ZERO;
  var plain = ZERO;
  for (var i = 0u; i < op.span; i++) {
    let x = state[x_at + i];
    coded = f64_add(coded, f32_product(x, f32_from_code(code_at(code + i))));
    plain = f64_add(plain, f64_from_f32(x));
  }
  return Sums(coded, plain);
}

// The same sums in 64-bit integers, for numbers whose exponents lie between `low` and `low` + reach().
fn whole_sums(x_at: u32, code: u32, low: u32) -> Sums {
  var coded = ZERO;
  var plain = ZERO;
  for (var i = 0u; i < op.span; i++) {
    let x = state[x_at + i];
    let field = (x >> 23u) & 255u;
    let digits = (x & 0x7fffffu) | select(0u, 0x800000u, field != 0u);
    if (digits != 0u) {
      let shift = max(field, 1u) - low;
      let part = shift_left(vec2u(digits * code_at(code + i), 0u), shift);
      let whole = shift_left(vec2u(digits, 0u), shift);
      if (x >= SIGN) {
        coded = sub_words(coded, part);
        plain = sub_words(plain, whole);
      } else {
        coded = add_words(coded, part);
        plain = add_words(plain, whole);
      }
    }
  }
  return Sums(f64_from_sum(coded, low), f64_from_sum(plain, low));
}

// How far exponents may spread so that op.span products of 24 and op.bits bits always add up below 2^53.
fn reach() -> u32 {
  return countLeadingZeros(op.span) - 2u - op.bits;
}

// Within that reach a double holds every partial sum exactly: nothing rounds, and integers give the same sums.
fn group_sums(x_at: u32, code: u32) -> Sums {
  var low = 255u;
  var high = 0u;
  for (var i = 0u; i < op.span; i++) {
    let x = state[x_at + i];
    if ((x & 0x7fffffffu) != 0u) {
      let field = max((x >> 23u) & 255u, 1u);
      low = select(low, field, field < low);
      high = max(high, field);
    }
  }
  if (high < 255u && high <= low + reach()) { return whole_sums(x_at, code, low); }
  return rounded_sums(x_at, code);
}

// One affine row times the vector at op.src: f32(sum over groups of scale * sum(x * code) + bias * sum(x)).
fn affine_row_sum(row: u32) -> u32 {
  let first = row * op.cols;
  var total = ZERO;
  for (var start = 0u; start < op.cols; start += op.span) {
    let sums = group_sums(op.src + start, first + start);
    let group = (first + start) / op.span;
    let scaled = f64_mul(f64_from_f32(weights[op.scales + group]), sums.coded);
    let shifted = f64_mul(f64_from_f32(weights[op.biases + group]), sums.plain);
    total = f64_add(total, f64_add(scaled, shifted));
  }
  return f32_from_f64(total);
}

// An e4m3 code as FP32 bits. 0x7f and 0xff are NaN, and there is no infinity.
fn f32_from_e4m3(code: u32) -> u32 {
  let negative = (code & 0x80u) << 24u;
  let field = (code >> 3u) & 15u;
  let fraction = code & 7u;
  if ((code & 0x7fu) == 0x7fu) { return 0x7fc00000u; }
  if (field != 0u) { return negative | ((field + 120u) << 23u) | (fraction << 20u); }
  if (fraction == 0u) { return negative; }
  let lead = 31u - countLeadingZeros(fraction);
  return negative | ((lead + 118u) << 23u) | ((fraction << (23u - lead)) & 0x7fffffu);
}

// An FP8 weight: its code times the scale of its block of op.span rows and columns, which a double holds exactly.
fn fp8_weight(row: u32, column: u32) -> vec2u {
  let across = (op.cols + op.span - 1u) / op.span;
  let scale = weights[op.scales + (row / op.span) * across + column / op.span];
  return f32_product(f32_from_e4m3(code_at(row * op.cols + column)), scale);
}

// One FP8 row times the vector at op.src. Every product is exact in a double, so only the additions round.
fn fp8_row_sum(row: u32) -> u32 {
  var sum = ZERO;
  for (var c = 0u; c < op.cols; c++) {
    sum = f64_add(sum, f64_mul(fp8_weight(row, c), f64_from_f32(state[op.src + c])));
  }
  return f32_from_f64(sum);
}

@compute @workgroup_size(64)
fn affine_embed(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  state[op.dst + id.x] = affine_value(state[op.src + now.position] * op.count + id.x);
}

@compute @workgroup_size(64)
fn affine_project(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  put_row(id.x, affine_row_sum(id.x));
}

// The FP8 weights themselves, as doubles.
@compute @workgroup_size(64)
fn fp8_values(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  store(op.dst + 2u * id.x, fp8_weight(id.x / op.cols, id.x % op.cols));
}

@compute @workgroup_size(64)
fn fp8_project(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  put_row(id.x, fp8_row_sum(id.x));
}

// The gate's activation when gate and up were projected one after the other.
@compute @workgroup_size(64)
fn activate(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= op.count) { return; }
  state[op.dst + id.x] = gated(state[op.dst + id.x], state[op.src + id.x]);
}
