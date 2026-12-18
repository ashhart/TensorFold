//! Parameterized Day-0 quantized Metal kernel emitters (MLX 2/3/4/6/8-bit QMV, QMV Gate+Up, QMM).
const std = @import("std");
const open = @import("open_kernels.zig");

pub const QuantSpec = struct {
    bits: u8,
    group: u16,
    epb: u32, // elements per packed block (word for 2/4/8-bit, 3-word block for 3/6-bit)
    words_per_block: u32, // 1 for 2/4/8-bit, 3 for 3/6-bit
    bshift: u5, // log2(blocks per group)
    bmask: u32, // (1 << bshift) - 1
    g_step: u32, // 32 >> bshift
};

pub fn resolveQuant(key: open.OpenKey) ?QuantSpec {
    const bits: u8 = if (key.bits > 0) key.bits else if (key.xs) 4 else 8;
    const group: u16 = if (key.group > 0) key.group else 64;
    if (group != 32 and group != 64 and group != 128) return null;
    const epb: u32 = switch (bits) {
        2 => 16,
        3 => 32,
        4 => 8,
        6 => 16,
        8 => 4,
        else => return null,
    };
    const wpb: u32 = if (bits == 3 or bits == 6) 3 else 1;
    const bpg: u32 = @as(u32, group) / epb;
    if (bpg == 0 or bpg > 32 or (bpg & (bpg - 1)) != 0) return null;
    const bshift: u5 = @intCast(@ctz(bpg));
    return .{
        .bits = bits,
        .group = group,
        .epb = epb,
        .words_per_block = wpb,
        .bshift = bshift,
        .bmask = bpg - 1,
        .g_step = @as(u32, 32) >> bshift,
    };
}

pub fn emitQmv(o: anytype, key: open.OpenKey, g: anytype) !void {
    const q = resolveQuant(key) orelse return error.InvalidDay0Genome;
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tgem = g.tgemBytes(key);
    try o.print("// MYELIN_TG: {d}, 1, 1\n// MYELIN_COLS: {d}\n", .{ tg, g.cols_per_sg });
    if (tgem > 0) try o.print("// MYELIN_TGEM: {d}\n", .{tgem});
    try o.print(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct QmvArgs {{ uint n, k, bits, group, has_bias; }};
        \\struct bf8 {{ bfloat4 a, b; }};
        \\constant uint Q_BITS = {d}u;
        \\constant uint Q_GROUP = {d}u;
        \\kernel void day0_qmv_affine(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device uint* W [[buffer(1)]],
        \\    const device bfloat* S [[buffer(2)]],
        \\    const device bfloat* B [[buffer(3)]],
        \\    const device bfloat* BIAS [[buffer(4)]],
        \\    device bfloat* Y [[buffer(5)]],
        \\    constant QmvArgs& a [[buffer(6)]],
        \\
    , .{ q.bits, q.group });
    if (tgem > 0) {
        try o.writeAll(
            \\    threadgroup bfloat* x_sh [[threadgroup(0)]],
            \\    uint tid [[thread_index_in_threadgroup]],
            \\    uint3 tpg_v [[threads_per_threadgroup]],
            \\
        );
    }
    try o.writeAll(
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint nsg [[simdgroups_per_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {
        \\  (void)Q_BITS;
        \\
    );
    if (tgem > 0) {
        try o.print(
            \\  const uint tpg = tpg_v.x;
            \\  const uint k_sh = min(a.k, {d}u);
            \\  for (uint i = tid * 4u; i + 4u <= k_sh; i += tpg * 4u) {{
            \\    *(threadgroup bfloat4*)(x_sh + i) = *(const device bfloat4*)(X + i);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{key.k});
    }
    try o.print(
        \\  const uint base_row = (tgid.x * nsg + sg) * {d}u;
        \\  if (base_row >= a.n) return;
        \\  const uint ng = a.k / Q_GROUP;
        \\  const size_t nw = (size_t(a.k) * {d}u) / 32u;
        \\
    , .{ g.cols_per_sg, q.bits });
    for (0..g.cols_per_sg) |c| {
        try o.print("  const size_t r{d} = size_t(min(base_row + {d}u, a.n - 1u));\n", .{ c, c });
        try o.print("  const device uint* wr{d} = W + r{d} * nw;\n", .{ c, c });
        try o.print("  const device bfloat* sr{d} = S + r{d} * ng;\n  const device bfloat* br{d} = B + r{d} * ng;\n", .{ c, c, c, c });
        try o.print("  float acc{d} = 0.0f;\n", .{c});
    }
    try o.print(
        \\  const uint b_in_g = lane & {d}u;
        \\  uint g = lane >> {d}u;
        \\
    , .{ q.bmask, q.bshift });
    const x_as = if (tgem > 0) "threadgroup" else "device";
    const x_ptr = if (tgem > 0) "x_sh" else "X";
    if (g.unroll > 1) {
        try o.print("  for (; g + {d}u < ng; g += {d}u) {{\n", .{ q.g_step * (g.unroll - 1), q.g_step * g.unroll });
        for (0..g.unroll) |u| {
            try emitQuantDotStep(o, q, x_as, x_ptr, g.cols_per_sg, g.vec_load, q.g_step * @as(u32, @intCast(u)), false);
        }
        try o.writeAll("  }\n");
    }
    try o.print("  for (; g < ng; g += {d}u) {{\n", .{q.g_step});
    try emitQuantDotStep(o, q, x_as, x_ptr, g.cols_per_sg, g.vec_load, 0, false);
    try o.writeAll("  }\n");
    for (0..g.cols_per_sg) |c| {
        try o.print(
            \\  {{
            \\    float sum = simd_sum(acc{d});
            \\    const uint r = base_row + {d}u;
            \\    if (lane == 0u && r < a.n) {{
            \\      if (a.has_bias) sum += float(BIAS[r]);
            \\      Y[r] = bfloat(sum);
            \\    }}
            \\  }}
            \\
        , .{ c, c });
    }
    try o.writeAll("}\n");
}

pub fn emitQmvGateUp(o: anytype, key: open.OpenKey, g: anytype) !void {
    const q = resolveQuant(key) orelse return error.InvalidDay0Genome;
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tgem = g.tgemBytes(key);
    try o.print("// MYELIN_TG: {d}, 1, 1\n// MYELIN_COLS: {d}\n", .{ tg, g.cols_per_sg });
    if (tgem > 0) try o.print("// MYELIN_TGEM: {d}\n", .{tgem});
    try o.print(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct QmvArgs {{ uint n, k, bits, group, has_bias; }};
        \\struct bf8 {{ bfloat4 a, b; }};
        \\constant uint Q_BITS = {d}u;
        \\constant uint Q_GROUP = {d}u;
        \\kernel void day0_qmv_gate_up_silu(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device uint* WG [[buffer(1)]],
        \\    const device bfloat* SG [[buffer(2)]],
        \\    const device bfloat* BG [[buffer(3)]],
        \\    const device uint* WU [[buffer(4)]],
        \\    const device bfloat* SU [[buffer(5)]],
        \\    const device bfloat* BU [[buffer(6)]],
        \\    device bfloat* OUT [[buffer(7)]],
        \\    constant QmvArgs& a [[buffer(8)]],
        \\
    , .{ q.bits, q.group });
    if (tgem > 0) {
        try o.writeAll(
            \\    threadgroup bfloat* x_sh [[threadgroup(0)]],
            \\    uint tid [[thread_index_in_threadgroup]],
            \\    uint3 tpg_v [[threads_per_threadgroup]],
            \\
        );
    }
    try o.writeAll(
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint nsg [[simdgroups_per_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {
        \\  (void)Q_BITS;
        \\
    );
    if (tgem > 0) {
        try o.print(
            \\  const uint tpg = tpg_v.x;
            \\  const uint k_sh = min(a.k, {d}u);
            \\  for (uint i = tid * 4u; i + 4u <= k_sh; i += tpg * 4u) {{
            \\    *(threadgroup bfloat4*)(x_sh + i) = *(const device bfloat4*)(X + i);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{key.k});
    }
    try o.print(
        \\  const uint base_row = (tgid.x * nsg + sg) * {d}u;
        \\  if (base_row >= a.n) return;
        \\  const uint ng = a.k / Q_GROUP;
        \\  const size_t nw = (size_t(a.k) * {d}u) / 32u;
        \\
    , .{ g.cols_per_sg, q.bits });
    for (0..g.cols_per_sg) |c| {
        try o.print("  const size_t r{d} = size_t(min(base_row + {d}u, a.n - 1u));\n", .{ c, c });
        try o.print("  const device uint* wgr{d} = WG + r{d} * nw;\n  const device bfloat* sgr{d} = SG + r{d} * ng;\n  const device bfloat* bgr{d} = BG + r{d} * ng;\n", .{ c, c, c, c, c, c });
        try o.print("  const device uint* wur{d} = WU + r{d} * nw;\n  const device bfloat* sur{d} = SU + r{d} * ng;\n  const device bfloat* bur{d} = BU + r{d} * ng;\n", .{ c, c, c, c, c, c });
        try o.print("  float ag{d} = 0.0f, au{d} = 0.0f;\n", .{ c, c });
    }
    try o.print(
        \\  const uint b_in_g = lane & {d}u;
        \\  uint g = lane >> {d}u;
        \\
    , .{ q.bmask, q.bshift });
    const x_as = if (tgem > 0) "threadgroup" else "device";
    const x_ptr = if (tgem > 0) "x_sh" else "X";
    if (g.unroll > 1) {
        try o.print("  for (; g + {d}u < ng; g += {d}u) {{\n", .{ q.g_step * (g.unroll - 1), q.g_step * g.unroll });
        for (0..g.unroll) |u| {
            try emitQuantDotStep(o, q, x_as, x_ptr, g.cols_per_sg, g.vec_load, q.g_step * @as(u32, @intCast(u)), true);
        }
        try o.writeAll("  }\n");
    }
    try o.print("  for (; g < ng; g += {d}u) {{\n", .{q.g_step});
    try emitQuantDotStep(o, q, x_as, x_ptr, g.cols_per_sg, g.vec_load, 0, true);
    try o.writeAll("  }\n");
    for (0..g.cols_per_sg) |c| {
        try o.print(
            \\  {{
            \\    const float sg_g = float(bfloat(simd_sum(ag{d})));
            \\    const float sg_u = float(bfloat(simd_sum(au{d})));
            \\    const uint r = base_row + {d}u;
            \\    if (lane == 0u && r < a.n) OUT[r] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
            \\  }}
            \\
        , .{ c, c, c });
    }
    try o.writeAll("}\n");
}

fn emitLoadXBlock(o: anytype, epb: u32, x_as: []const u8, x_ptr: []const u8, vec_load: u8) !void {
    const use_bf8 = (vec_load == 2 and (epb % 8) == 0);
    if (use_bf8) {
        var j: u32 = 0;
        while (j * 4 < epb) : (j += 2) {
            try o.print("    const bf8 xv_{d} = *(const {s} bf8*)({s} + k0 + {d}u);\n", .{ j, x_as, x_ptr, j * 4 });
            try o.print("    const float4 x{d} = float4(xv_{d}.a);\n    const float4 x{d} = float4(xv_{d}.b);\n", .{ j, j, j + 1, j });
        }
    } else {
        var j: u32 = 0;
        while (j * 4 < epb) : (j += 1) {
            try o.print("    const float4 x{d} = float4(*(const {s} bfloat4*)({s} + k0 + {d}u));\n", .{ j, x_as, x_ptr, j * 4 });
        }
    }
}

fn emitCodeFloat(o: anytype, bits: u8, elem: u32) !void {
    switch (bits) {
        2 => {
            if (elem == 0) try o.writeAll("float(w & 3u)") else try o.print("float((w >> {d}u) & 3u)", .{elem * 2});
        },
        4 => {
            if (elem == 0) try o.writeAll("float(w & 0xFu)") else try o.print("float((w >> {d}u) & 0xFu)", .{elem * 4});
        },
        8 => {
            if (elem == 0) try o.writeAll("float(w & 0xFFu)") else try o.print("float((w >> {d}u) & 0xFFu)", .{elem * 8});
        },
        3 => {
            if (elem < 10) {
                try o.print("float((w0 >> {d}u) & 7u)", .{elem * 3});
            } else if (elem == 10) {
                try o.writeAll("float(((w0 >> 30u) | ((w1 & 1u) << 2u)) & 7u)");
            } else if (elem < 21) {
                try o.print("float((w1 >> {d}u) & 7u)", .{1 + (elem - 11) * 3});
            } else if (elem == 21) {
                try o.writeAll("float(((w1 >> 31u) | ((w2 & 3u) << 1u)) & 7u)");
            } else {
                try o.print("float((w2 >> {d}u) & 7u)", .{2 + (elem - 22) * 3});
            }
        },
        6 => {
            if (elem < 5) {
                try o.print("float((w0 >> {d}u) & 0x3Fu)", .{elem * 6});
            } else if (elem == 5) {
                try o.writeAll("float(((w0 >> 30u) | ((w1 & 0xFu) << 2u)) & 0x3Fu)");
            } else if (elem < 10) {
                try o.print("float((w1 >> {d}u) & 0x3Fu)", .{4 + (elem - 6) * 6});
            } else if (elem == 10) {
                try o.writeAll("float(((w1 >> 28u) | ((w2 & 0x3u) << 4u)) & 0x3Fu)");
            } else {
                try o.print("float((w2 >> {d}u) & 0x3Fu)", .{2 + (elem - 11) * 6});
            }
        },
        else => unreachable,
    }
}

fn emitCodeFloat4(o: anytype, bits: u8, vec_idx: u32) !void {
    try o.writeAll("float4(");
    for (0..4) |lane_i| {
        if (lane_i > 0) try o.writeAll(", ");
        try emitCodeFloat(o, bits, vec_idx * 4 + @as(u32, @intCast(lane_i)));
    }
    try o.writeByte(')');
}

fn emitQuantDotForRow(o: anytype, q: QuantSpec, w_name: []const u8, s_name: []const u8, b_name: []const u8, acc_name: []const u8, suffix: []const u8) !void {
    try o.print("    {{ const float s = float({s}[gu]), b = float({s}[gu]);\n", .{ s_name, b_name });
    if (q.words_per_block == 1) {
        try o.print("      const uint w = {s}[bi];\n", .{w_name});
    } else {
        try o.print("      const uint w0 = {s}[bi * 3u], w1 = {s}[bi * 3u + 1u], w2 = {s}[bi * 3u + 2u];\n", .{ w_name, w_name, w_name });
    }
    const n4 = q.epb / 4;
    for (0..n4) |vi| {
        try o.print("      const float4 q{d} = ", .{vi});
        try emitCodeFloat4(o, q.bits, @intCast(vi));
        try o.writeAll(";\n");
    }
    if (q.bits == 8) {
        try o.print("      {s}{s} = fma(s, dot(x0, q0), fma(b, xs, {s}{s}));\n    }}\n", .{ acc_name, suffix, acc_name, suffix });
    } else if (q.bits == 4) {
        try o.print("      {s}{s} = fma(s, dot(x0, q0) + dot(x1, q1), fma(b, xs, {s}{s}));\n    }}\n", .{ acc_name, suffix, acc_name, suffix });
    } else {
        try o.writeAll("      float d = 0.0f;\n");
        for (0..n4) |vi| try o.print("      d += dot(x{d}, q{d});\n", .{ vi, vi });
        try o.print("      {s}{s} = fma(s, d, fma(b, xs, {s}{s}));\n    }}\n", .{ acc_name, suffix, acc_name, suffix });
    }
}

fn emitQuantDotStep(o: anytype, q: QuantSpec, x_as: []const u8, x_ptr: []const u8, cols: u8, vec_load: u8, g_off: u32, is_gate_up: bool) !void {
    try o.print("  {{ const uint gu = g + {d}u;\n    const uint bi = (gu << {d}u) | b_in_g;\n    const uint k0 = bi * {d}u;\n", .{ g_off, q.bshift, q.epb });
    try emitLoadXBlock(o, q.epb, x_as, x_ptr, vec_load);
    // Preserve exact xs summation tree matching baseline day0_quant_kernels.zig for 0-ULP bit-identity
    const n4 = q.epb / 4;
    if (q.bits == 8) {
        try o.writeAll("    const float xs = x0.x + x0.y + x0.z + x0.w;\n");
    } else if (q.bits == 4) {
        try o.writeAll("    const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);\n");
    } else {
        try o.writeAll("    float xs = 0.0f;\n");
        for (0..n4) |vi| try o.print("    xs += x{d}.x + x{d}.y + x{d}.z + x{d}.w;\n", .{ vi, vi, vi, vi });
    }
    var nbuf: [16]u8 = undefined;
    var wbuf: [16]u8 = undefined;
    var sbuf: [16]u8 = undefined;
    var bbuf: [16]u8 = undefined;
    for (0..cols) |c| {
        const cs = std.fmt.bufPrint(&nbuf, "{d}", .{c}) catch unreachable;
        if (is_gate_up) {
            const wg = std.fmt.bufPrint(&wbuf, "wgr{d}", .{c}) catch unreachable;
            const sg = std.fmt.bufPrint(&sbuf, "sgr{d}", .{c}) catch unreachable;
            const bg = std.fmt.bufPrint(&bbuf, "bgr{d}", .{c}) catch unreachable;
            try emitQuantDotForRow(o, q, wg, sg, bg, "ag", cs);
            const wu = std.fmt.bufPrint(&wbuf, "wur{d}", .{c}) catch unreachable;
            const su = std.fmt.bufPrint(&sbuf, "sur{d}", .{c}) catch unreachable;
            const bu = std.fmt.bufPrint(&bbuf, "bur{d}", .{c}) catch unreachable;
            try emitQuantDotForRow(o, q, wu, su, bu, "au", cs);
        } else {
            const wr = std.fmt.bufPrint(&wbuf, "wr{d}", .{c}) catch unreachable;
            const sr = std.fmt.bufPrint(&sbuf, "sr{d}", .{c}) catch unreachable;
            const br = std.fmt.bufPrint(&bbuf, "br{d}", .{c}) catch unreachable;
            try emitQuantDotForRow(o, q, wr, sr, br, "acc", cs);
        }
    }
    try o.writeAll("  }\n");
}

pub fn emitQmm(o: anytype, key: open.OpenKey, g: anytype) !void {
    const q = resolveQuant(key) orelse return error.InvalidDay0Genome;
    const tg = @as(u32, g.sgs_per_tg) * 32;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\// MYELIN_COLS: {d}
        \\// MYELIN_TILE: {d},1
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct QmmArgs {{ uint m, n, k, bits, group, has_bias; }};
        \\constant uint Q_BITS = {d}u;
        \\constant uint Q_GROUP = {d}u;
        \\kernel void day0_qmm_affine(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device uint* W [[buffer(1)]],
        \\    const device bfloat* S [[buffer(2)]],
        \\    const device bfloat* B [[buffer(3)]],
        \\    const device bfloat* BIAS [[buffer(4)]],
        \\    device bfloat* Y [[buffer(5)]],
        \\    constant QmmArgs& a [[buffer(6)]],
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint nsg [[simdgroups_per_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  (void)Q_BITS;
        \\  const uint base_col = (tgid.x * nsg + sg) * {d}u;
        \\  const uint r0 = tgid.y * {d}u;
        \\  if (base_col >= a.n || r0 >= a.m) return;
        \\  const uint nr = min({d}u, a.m - r0);
        \\  const uint ng = a.k / Q_GROUP;
        \\  const size_t nw = (size_t(a.k) * {d}u) / 32u;
        \\
    , .{ tg, g.cols_per_sg, g.tile_m, q.bits, q.group, g.cols_per_sg, g.tile_m, g.tile_m, q.bits });
    for (0..g.cols_per_sg) |c| {
        try o.print("  const size_t c{d} = size_t(min(base_col + {d}u, a.n - 1u));\n", .{ c, c });
        try o.print("  const device uint* wr{d} = W + c{d} * nw;\n", .{ c, c });
        try o.print("  const device bfloat* sr{d} = S + c{d} * ng;\n  const device bfloat* br{d} = B + c{d} * ng;\n", .{ c, c, c, c });
        try o.print("  float acc{d}[{d}];\n  for (uint r = 0; r < {d}u; ++r) acc{d}[r] = 0.0f;\n", .{ c, g.tile_m, g.tile_m, c });
    }
    try o.print("  const uint b_in_g = lane & {d}u;\n  uint g = lane >> {d}u;\n", .{ q.bmask, q.bshift });
    if (g.unroll > 1) {
        try o.print("  for (; g + {d}u < ng; g += {d}u) {{\n", .{ q.g_step * (g.unroll - 1), q.g_step * g.unroll });
        for (0..g.unroll) |u| {
            try emitQmmStep(o, q, g.cols_per_sg, q.g_step * @as(u32, @intCast(u)));
        }
        try o.writeAll("  }\n");
    }
    try o.print("  for (; g < ng; g += {d}u) {{\n", .{q.g_step});
    try emitQmmStep(o, q, g.cols_per_sg, 0);
    try o.writeAll("  }\n");
    for (0..g.cols_per_sg) |c| {
        try o.print(
            \\  {{
            \\    const uint cur_col = base_col + {d}u;
            \\    const float bv = (a.has_bias && cur_col < a.n) ? float(BIAS[cur_col]) : 0.0f;
            \\    for (uint r = 0; r < nr; ++r) {{
            \\      const float sum = simd_sum(acc{d}[r]);
            \\      if (lane == 0u && cur_col < a.n) Y[size_t(r0 + r) * a.n + cur_col] = bfloat(sum + bv);
            \\    }}
            \\  }}
            \\
        , .{ c, c });
    }
    try o.writeAll("}\n");
}

fn emitQmmStep(o: anytype, q: QuantSpec, cols: u8, g_off: u32) !void {
    const n4 = q.epb / 4;
    try o.print("  {{ const uint gu = g + {d}u;\n    const uint bi = (gu << {d}u) | b_in_g;\n    const uint k0 = bi * {d}u;\n", .{ g_off, q.bshift, q.epb });
    for (0..cols) |c| {
        try o.print("    float4 wv{d}[{d}];\n    {{ const float s = float(sr{d}[gu]), b = float(br{d}[gu]);\n", .{ c, n4, c, c });
        if (q.words_per_block == 1) {
            try o.print("      const uint w = wr{d}[bi];\n", .{c});
        } else {
            try o.print("      const uint w0 = wr{d}[bi * 3u], w1 = wr{d}[bi * 3u + 1u], w2 = wr{d}[bi * 3u + 2u];\n", .{ c, c, c });
        }
        for (0..n4) |vi| {
            try o.print("      wv{d}[{d}] = fma(", .{ c, vi });
            try emitCodeFloat4(o, q.bits, @intCast(vi));
            try o.writeAll(", s, b);\n");
        }
        try o.writeAll("    }\n");
    }
    try o.writeAll("    for (uint r = 0; r < nr; ++r) {\n      const device bfloat* xr = X + size_t(r0 + r) * a.k + k0;\n");
    for (0..n4) |vi| {
        try o.print("      const float4 x{d} = float4(*(const device bfloat4*)(xr + {d}u));\n", .{ vi, vi * 4 });
    }
    for (0..cols) |c| {
        if (q.bits == 8) {
            try o.print("      acc{d}[r] += dot(x0, wv{d}[0]);\n", .{ c, c });
        } else if (q.bits == 4) {
            try o.print("      acc{d}[r] += dot(x0, wv{d}[0]) + dot(x1, wv{d}[1]);\n", .{ c, c, c });
        } else {
            try o.writeAll("      { float d = 0.0f;\n");
            for (0..n4) |vi| try o.print("        d += dot(x{d}, wv{d}[{d}]);\n", .{ vi, c, vi });
            try o.print("        acc{d}[r] += d;\n      }}\n", .{c});
        }
    }
    try o.writeAll("    }\n  }\n");
}
