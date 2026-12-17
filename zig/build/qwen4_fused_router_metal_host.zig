//! Executes the existing projection and fused router shader bodies under the same host Metal primitives.
const std = @import("std");
const translate_base = @import("qwen4_coupled_metal_host.zig").translate;
const old = @embedFile("../kernels/metal/qwen4/bf16_proj.metal");
const fused = @embedFile("../kernels/metal/qwen4/moe_exl3_router_fused.metal");
const head = @embedFile("../kernels/metal/qwen4/lm_head_argmax_p2.metal");

pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch |e| std.debug.panic("router Metal host translation: {t}", .{e});
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{
        .file = b.addWriteFiles().add("qwen4_fused_router_metal_host.cpp", text),
        .flags = &.{ "-std=c++20", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" },
    });
}

fn between(text: []const u8, start: []const u8, end: []const u8) ![]const u8 {
    const lo = std.mem.indexOf(u8, text, start) orelse return error.ShaderBody;
    const hi = std.mem.indexOfPos(u8, text, lo + start.len, end) orelse return error.ShaderBody;
    return text[lo..hi];
}

fn translate(a: std.mem.Allocator, source: []const u8) ![]const u8 {
    var text = try translate_base(a, source);
    text = try std.mem.replaceOwned(u8, a, text, "thread ", "");
    const prefix = "float4(as_type<bfloat4>(";
    while (std.mem.indexOf(u8, text, prefix)) |lo| {
        const hi = std.mem.indexOfPos(u8, text, lo, "))") orelse return error.VectorCast;
        text = try std.mem.concat(a, u8, &.{ text[0..lo], "unpack(", text[lo + prefix.len .. hi], ")", text[hi + 2 ..] });
    }
    return text;
}

fn generate(a: std.mem.Allocator) ![]const u8 {
    const header = old[0..std.mem.indexOf(u8, old, "// Decode single-row").?];
    const gemv = try between(old, "template <uint ROWS, bool FULL>\ninline void q4_bf16_gemv_chunk", "template <uint ROWS>\ninline void q4_bf16_gemv_multi");
    const split = try between(old, "template <uint ROWS, bool FULL>\ninline void q4_bf16_ksplit_chunk", "template <uint ROWS>\ninline void q4_bf16_ksplit_multi");
    const serial_site = try between(fused, "    float logit = -INFINITY;", "    q4_fused_router_bitonic32");
    const serial = try std.mem.replaceOwned(u8, a, fused, serial_site, serial_body);
    return std.mem.concat(a, u8, &.{
        "#include \"fused_router_metal_support.h\"\nnamespace q4cv_rt { namespace baseline {\n",
        try translate(a, try std.mem.concat(a, u8, &.{ header, gemv, split })),
        baseline_runner,
        "}\nnamespace candidate {\n",
        try translate(a, fused),
        "}\nnamespace serial {\n",
        try translate(a, serial),
        "}\nnamespace head {\n",
        try translate(a, head),
        "}\n}\n",
        runners,
        head_runner,
    });
}

const serial_body =
    \\    float logit = -INFINITY;
    \\    int eid = -1;
    \\    if (tid < a.num_experts) {
    \\        const uint4* wv = reinterpret_cast<const uint4*>(router_w + ulong(tid) * a.hidden);
    \\        float acc = 0.0f;
    \\        float shared = 0.0f;
    \\        for (uint v = 0; v < n_vec; ++v) {
    \\            acc += q4_fused_router_dot8(xs[v], wv[v]);
    \\            if (tid == 0 && a.has_shared) shared += q4_fused_router_dot8(xs[v], reinterpret_cast<const uint4*>(shared_router_w)[v]);
    \\        }
    \\        logit = float(bfloat(acc));
    \\        eid = int(tid);
    \\        if (tid == 0 && a.has_shared) shared_gate[row] = bfloat(shared);
    \\    }
    \\
;

const baseline_runner =
    \\template <uint R> void project(const bfloat* x, const bfloat* w, bfloat* y, uint rows, uint n, uint k) {
    \\  const Qwen4Bf16Args a{rows, n, k, n, 0, 0, 1, 0};
    \\  for (uint col = 0; col < n; ++col) run_group(k >= 1024 ? 128 : 32, [&](uint tid, uint lane, uint sg) {
    \\    auto& part = *reinterpret_cast<float (*)[4][R]>(tg_array<float>(4 * R));
    \\    for (uint base = 0; base < rows; base += R) {
    \\      if (base) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      const uint count = min(R, rows - base);
    \\      if (k >= 1024) {
    \\        if (count == R) q4_bf16_ksplit_chunk<R, true>(x, w + ulong(col) * k, a, y, col, sg, lane, tid, base, R, part);
    \\        else q4_bf16_ksplit_chunk<R, false>(x, w + ulong(col) * k, a, y, col, sg, lane, tid, base, count, part);
    \\      } else {
    \\        if (count == R) q4_bf16_gemv_chunk<R, true>(x, w + ulong(col) * k, a, y, col, lane, base, R);
    \\        else q4_bf16_gemv_chunk<R, false>(x, w + ulong(col) * k, a, y, col, lane, base, count);
    \\      }
    \\    }
    \\  });
    \\}
    \\
;

const runners =
    \\extern "C" void tf_fused_router_math(float (*e)(float)) { q4cv_rt::math_exp = e; }
    \\extern "C" void tf_fused_router_unfused(const uint16_t* x, const uint16_t* w, uint16_t* y, unsigned rows, unsigned n, unsigned k) {
    \\  using namespace q4cv_rt;
    \\  const auto X = reinterpret_cast<const bfloat*>(x), W = reinterpret_cast<const bfloat*>(w);
    \\  auto Y = reinterpret_cast<bfloat*>(y);
    \\  if (rows == 1) baseline::project<1>(X, W, Y, rows, n, k);
    \\  else if (rows <= 4) baseline::project<4>(X, W, Y, rows, n, k);
    \\  else if (rows <= 8) baseline::project<8>(X, W, Y, rows, n, k);
    \\  else baseline::project<16>(X, W, Y, rows, n, k);
    \\}
    \\extern "C" void tf_fused_router_router(int control, const uint16_t* x, const uint16_t* w, const uint16_t* sw,
    \\    int* picks, uint16_t* weights, uint16_t* gate, unsigned rows, unsigned n, unsigned k, unsigned top) {
    \\  using namespace q4cv_rt;
    \\  const auto X = reinterpret_cast<const bfloat*>(x), W = reinterpret_cast<const bfloat*>(w), S = reinterpret_cast<const bfloat*>(sw);
    \\  for (uint row = 0; row < rows; ++row) run_group(256, [&](uint tid, uint lane, uint sg) {
    \\    if (control) {
    \\      const serial::Qwen4FusedRouterArgs a{rows, k, n, top, 1, 0};
    \\      serial::qwen4_moe_exl3_fused_router_topk_m(X, W, S, picks, reinterpret_cast<bfloat*>(weights), reinterpret_cast<bfloat*>(gate), a, row, tid, sg, lane);
    \\    } else {
    \\      const candidate::Qwen4FusedRouterArgs a{rows, k, n, top, 1, 0};
    \\      if (rows == 1) candidate::qwen4_moe_exl3_fused_router_topk_r1(X, W, S, picks, reinterpret_cast<bfloat*>(weights), reinterpret_cast<bfloat*>(gate), a, tid, sg, lane);
    \\      else candidate::qwen4_moe_exl3_fused_router_topk_m(X, W, S, picks, reinterpret_cast<bfloat*>(weights), reinterpret_cast<bfloat*>(gate), a, row, tid, sg, lane);
    \\    }
    \\  });
    \\}
    \\
;

const head_runner =
    \\extern "C" void tf_fused_router_head(const uint16_t* x, const uint16_t* w, unsigned* out, unsigned rows,
    \\    unsigned vocab, unsigned hidden, unsigned aligned) {
    \\  using namespace q4cv_rt;
    \\  const unsigned count = (vocab + 255) / 256;
    \\  auto parts = static_cast<unsigned*>(calloc(rows * count * 2, sizeof(unsigned)));
    \\  const head::Qwen4LmHeadArgmaxArgs a{rows, vocab, hidden, 256, count, aligned};
    \\  for (unsigned row = 0; row < rows; ++row) {
    \\    for (unsigned g = 0; g < (count + 3) / 4; ++g) run_group(128, [&](uint, uint lane, uint sg) {
    \\      head::qwen4_lm_head_argmax_p2_m1(reinterpret_cast<const bfloat*>(x), reinterpret_cast<const bfloat*>(w),
    \\          parts, a, uint2{g, row}, sg, lane);
    \\    });
    \\    run_group(32, [&](uint, uint lane, uint) { head::qwen4_lm_head_argmax_p2_join(parts, out, a, row, lane); });
    \\  }
    \\  free(parts);
    \\}
    \\
;
