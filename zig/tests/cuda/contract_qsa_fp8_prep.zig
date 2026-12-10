//! FP8 QSA query preparation against the unchanged BF16 attention producer.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const fp8_ref = @import("contract_qsa_fp8_reference.zig");
const flash = @import("flashnext");

const q_heads = flash.qwen4_shape.q_heads;
const kv_heads = flash.qwen4_shape.kv_heads;
const head_dim = flash.qwen4_shape.head_dim;
const index_heads = flash.qwen4_shape.index_heads;
const index_dim = flash.qwen4_shape.index_dim;
const half = flash.qwen4_shape.half;
const proj_n = flash.qwen4_shape.proj_n;
const row_kv = kv_heads * head_dim;
const eps: f32 = 1e-6;
const ptok = 512;
const page_count = 5;
const pages = [_]i32{ 3, 0, 4, 1, 2 };
const page_elems = ptok * row_kv;
const page_bytes = page_elems * 2;
const max_lanes = 32;

const Inputs = struct { proj: []u16, qw: []f32, kw: []f32, iw: []f32, inv: []f32 };
const Pointers = struct { proj: u64, qw: u64, kw: u64, iw: u64, inv: u64 };

fn bf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

fn makeInputs(a: std.mem.Allocator, rows: usize) !Inputs {
    const x = try a.alloc(u16, rows * proj_n);
    for (x, 0..) |*v, i| v.* = bf16(@as(f32, @floatFromInt(@as(isize, @intCast(i % 97)) - 48)) / 64.0);
    const qw = try a.alloc(f32, head_dim);
    const kw = try a.alloc(f32, head_dim);
    const iw = try a.alloc(f32, index_dim);
    const inv = try a.alloc(f32, half);
    for (qw, 0..) |*v, i| v.* = 0.5 + @as(f32, @floatFromInt(i % 17)) / 32.0;
    for (kw, 0..) |*v, i| v.* = 0.625 + @as(f32, @floatFromInt(i % 13)) / 32.0;
    for (iw, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i % 11)) / 32.0;
    for (inv, 0..) |*v, i| v.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / half));
    return .{ .proj = x, .qw = qw, .kw = kw, .iw = iw, .inv = inv };
}

fn uploadInputs(rig: *rig_.Rig, x: Inputs) !Pointers {
    return .{
        .proj = try rig.input(std.mem.sliceAsBytes(x.proj)),
        .qw = try rig.input(std.mem.sliceAsBytes(x.qw)),
        .kw = try rig.input(std.mem.sliceAsBytes(x.kw)),
        .iw = try rig.input(std.mem.sliceAsBytes(x.iw)),
        .inv = try rig.input(std.mem.sliceAsBytes(x.inv)),
    };
}

fn argsPrep(a: *cuda.Args, p: Pointers, pos: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, rows: usize) void {
    for ([_]u64{ p.proj, pos, p.qw, p.kw, p.iw, p.inv, q, kc, vc, iq, ikc }) |v| a.add(v);
    a.add(eps);
    for ([_]usize{ proj_n, q_heads, kv_heads, index_heads, index_dim, half }) |v| a.add(@as(c_int, @intCast(v)));
    _ = rows;
}

fn prep(f: cuda.Function, s: cuda.Stream, p: Pointers, pos: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, rows: usize, pg: ?flash.Pg) !void {
    var args: cuda.Args = .{};
    argsPrep(&args, p, pos, q, kc, vc, iq, ikc, rows);
    if (pg) |page| args.add(page);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = q_heads + kv_heads + index_heads + 1 }, .block = .{ .x = head_dim } }, s, &args);
}

fn copy(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, len: usize) ![]u8 {
    return a.dupe(u8, try rig.bytes(ptr, len));
}

fn same(actual: []const u8, expected: []const u8) !void {
    if (!std.mem.eql(u8, actual, expected)) return error.QsaPrepOutputDiffers;
}

fn comparePaged(a: std.mem.Allocator, actual: []const u8, expected: []const u8, pos0: usize, rows: usize, width: usize) !void {
    const row_bytes = width * 2;
    for (0..rows) |r| {
        const pos = pos0 + r;
        const physical: usize = @intCast(pages[pos / ptok]);
        const page_at = physical * page_bytes + (pos % ptok) * row_bytes;
        const expected_at = pos * row_bytes;
        const gathered = try a.dupe(u8, actual[page_at..][0..row_bytes]);
        defer a.free(gathered);
        try same(gathered, expected[expected_at..][0..row_bytes]);
    }
}

fn outputBytes(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, len: usize) ![]u8 {
    return copy(a, rig, ptr, len);
}

fn contiguousAndPaged(s: cuda.Stream, module: cuda.Module, p: Pointers, rig: *rig_.Rig) !void {
    const a = rig.gpu.gpa;
    const pos0: usize = 510;
    const rows: usize = 7;
    const cap = pos0 + rows + 1;
    const pos_host = [_]i32{@intCast(pos0)};
    const pos = try rig.input(std.mem.sliceAsBytes(&pos_host));
    const q_len = rows * q_heads * head_dim * 2;
    const iq_bf16_len = rows * index_heads * index_dim * 2;
    const iq_fp8_len = rows * index_heads * index_dim;
    const kv_len = cap * row_kv * 2;
    const ikc_len = cap * index_dim * 2;
    const q_bf16 = try rig.output(q_len);
    const q_fp8 = try rig.output(q_len);
    const q_paged = try rig.output(q_len);
    const iq_bf16 = try rig.output(iq_bf16_len);
    const iq_fp8 = try rig.output(iq_fp8_len);
    const iq_paged = try rig.output(iq_fp8_len);
    const kc_bf16 = try rig.output(kv_len);
    const vc_bf16 = try rig.output(kv_len);
    const ikc_bf16 = try rig.output(ikc_len);
    const kc_fp8 = try rig.output(kv_len);
    const vc_fp8 = try rig.output(kv_len);
    const ikc_fp8 = try rig.output(ikc_len);
    const pt = try rig.input(std.mem.sliceAsBytes(&pages));
    const pg: flash.Pg = .{ .pt = pt, .ps = page_elems, .ptok = ptok };
    const kc_pages = try rig.output(page_count * page_bytes);
    const vc_pages = try rig.output(page_count * page_bytes);
    const ikc_pages = try rig.output(page_count * page_bytes);

    const input_before = try rig.gpu.gpa.dupe(u8, try rig.inputBytes());
    defer rig.gpu.gpa.free(input_before);
    try prep(try module.function("fn_attn_prep"), s, p, pos, q_bf16, kc_bf16, vc_bf16, iq_bf16, ikc_bf16, rows, null);
    try prep(try module.function("fn_attn_prep_qsa_fp8"), s, p, pos, q_fp8, kc_fp8, vc_fp8, iq_fp8, ikc_fp8, rows, null);
    try prep(try module.function("fn_attn_prep_paged_qsa_fp8"), s, p, pos, q_paged, kc_pages, vc_pages, iq_paged, ikc_pages, rows, pg);

    const q0 = try copy(a, rig, q_bf16, q_len);
    defer a.free(q0);
    const q1 = try copy(a, rig, q_fp8, q_len);
    defer a.free(q1);
    const q2 = try copy(a, rig, q_paged, q_len);
    defer a.free(q2);
    try same(q1, q0);
    try same(q2, q0);
    const iq0 = try copy(a, rig, iq_bf16, iq_bf16_len);
    defer a.free(iq0);
    const iq1 = try copy(a, rig, iq_fp8, iq_fp8_len);
    defer a.free(iq1);
    const iq2 = try copy(a, rig, iq_paged, iq_fp8_len);
    defer a.free(iq2);
    try fp8_ref.expectBf16Encoding(iq0, iq1);
    try same(iq2, iq1);
    const kc0 = try copy(a, rig, kc_bf16, kv_len);
    defer a.free(kc0);
    const vc0 = try copy(a, rig, vc_bf16, kv_len);
    defer a.free(vc0);
    const ikc0 = try copy(a, rig, ikc_bf16, ikc_len);
    defer a.free(ikc0);
    const kc1 = try copy(a, rig, kc_fp8, kv_len);
    defer a.free(kc1);
    const vc1 = try copy(a, rig, vc_fp8, kv_len);
    defer a.free(vc1);
    const ikc1 = try copy(a, rig, ikc_fp8, ikc_len);
    defer a.free(ikc1);
    try same(kc1, kc0);
    try same(vc1, vc0);
    try same(ikc1, ikc0);
    const kc_page_bytes = try copy(a, rig, kc_pages, page_count * page_bytes);
    defer a.free(kc_page_bytes);
    const vc_page_bytes = try copy(a, rig, vc_pages, page_count * page_bytes);
    defer a.free(vc_page_bytes);
    const ikc_page_bytes = try copy(a, rig, ikc_pages, page_count * page_bytes);
    defer a.free(ikc_page_bytes);
    try comparePaged(a, kc_page_bytes, kc0, pos0, rows, row_kv);
    try comparePaged(a, vc_page_bytes, vc0, pos0, rows, row_kv);
    try comparePaged(a, ikc_page_bytes, ikc0, pos0, rows, index_dim);
    if (!std.mem.eql(u8, input_before, try rig.inputBytes())) return error.QsaPrepChangedInput;
}

// A complete group before and after the image boundary uses the three axes and then the decode delta.
fn media(s: cuda.Stream, module: cuda.Module, p: Pointers, rig: *rig_.Rig) !void {
    const a = rig.gpu.gpa;
    const n = 4;
    var axes: [3 * n]i32 = undefined;
    for (&axes, 0..) |*v, i| v.* = @intCast(i + 1);
    const rope = try rig.input(std.mem.sliceAsBytes(&axes));
    const start = [_]i32{0};
    const pos = try rig.input(std.mem.sliceAsBytes(&start));
    const table = [_]i32{ 1, 0 };
    const pt = try rig.input(std.mem.sliceAsBytes(&table));
    const stride = 4 * row_kv;
    const pg: flash.Qwen4Pg = .{ .pt = pt, .ps = stride, .ptok = 4 };
    var expected_iq: []u8 = &.{};
    defer a.free(expected_iq);
    var expected_pool: []u8 = &.{};
    defer a.free(expected_pool);
    const rows = 8;
    for (0..3) |mode| {
        const fp8 = mode != 0;
        const paged = mode == 2;
        const page: flash.Qwen4Pg = if (paged) pg else .{};
        const v: flash.Qwen4Media = .{
            .image = .{ .features = 0, .src = 0, .rope = rope, .n = n, .delta = -2, .width = flash.qwen4_shape.wide, .splice_fn = .{ .d = rig.gpu.d, .handle = null } },
            .prep = try module.function(if (fp8) "fn_attn_prep_media_qsa_fp8" else "fn_attn_prep_media"),
            .pool = try module.function(if (fp8) "fn_qsa_pool_media_fp8" else "fn_qsa_pool_media"),
            .prep_paged = try module.function("fn_attn_prep_media_paged_qsa_fp8"),
            .pool_paged = try module.function("fn_qsa_pool_media_paged_fp8"),
        };
        const q = try rig.output(rows * q_heads * head_dim * 2);
        const kc = try rig.output(rows * row_kv * 2);
        const vc = try rig.output(rows * row_kv * 2);
        const ikc = try rig.output(rows * row_kv * 2);
        const iq_len = rows * index_heads * index_dim;
        const iq = try rig.output(if (fp8) iq_len else 2 * iq_len);
        const out = try rig.output(if (paged) 4 * stride else if (fp8) 2 * index_dim else 4 * index_dim);
        try v.attn(s, p.proj, pos, p.qw, p.kw, p.iw, p.inv, q, kc, vc, iq, ikc, eps, rows, .full, page);
        try v.pooled(s, ikc, out, pos, p.iw, p.inv, eps, rows, page);
        if (!fp8) {
            expected_iq = try copy(a, rig, iq, 2 * iq_len);
            expected_pool = try copy(a, rig, out, 4 * index_dim);
        } else {
            try fp8_ref.expectBf16Encoding(expected_iq, try rig.bytes(iq, iq_len));
            for (0..2) |b| {
                const offset = if (paged) (1 - b) * stride * 2 else b * index_dim;
                try fp8_ref.expectBf16Encoding(expected_pool[b * 2 * index_dim ..][0 .. 2 * index_dim], try rig.bytes(out + offset, index_dim));
            }
        }
    }
}

fn multiLane(gpu: check.Gpu, s: cuda.Stream, module: cuda.Module, p: Pointers, rig: *rig_.Rig) !void {
    const lane_lens = [_]usize{ 510, 1022 };
    const lane_rows = [_]usize{ 3, 4 };
    const row0s = [_]usize{ 0, 3 };
    const rows = lane_rows[0] + lane_rows[1];
    const q_row_bytes = q_heads * head_dim * 2;
    const iq_bf16_row_bytes = index_heads * index_dim * 2;
    const iq_fp8_row_bytes = index_heads * index_dim;
    const q_lane = try rig.output(rows * q_row_bytes);
    const iq_lane = try rig.output(rows * iq_fp8_row_bytes);
    const q_ref = try rig.output(rows * q_row_bytes);
    const iq_ref = try rig.output(rows * iq_bf16_row_bytes);
    var lp: [max_lanes * 4]u64 = @splat(0);
    var lane_cache: [2][3]u64 = undefined;
    var ref_cache: [2][3]u64 = undefined;
    for (lane_lens, lane_rows, 0..) |len, count, lane| {
        const cap = len + count + 1;
        lane_cache[lane][0] = try rig.output(cap * row_kv * 2);
        lane_cache[lane][1] = try rig.output(cap * row_kv * 2);
        lane_cache[lane][2] = try rig.output(cap * index_dim * 2);
        ref_cache[lane][0] = try rig.output(cap * row_kv * 2);
        ref_cache[lane][1] = try rig.output(cap * row_kv * 2);
        ref_cache[lane][2] = try rig.output(cap * index_dim * 2);
        lp[lane * 4] = lane_cache[lane][0];
        lp[lane * 4 + 1] = lane_cache[lane][1];
        lp[lane * 4 + 2] = lane_cache[lane][2];
    }
    var li: [max_lanes * 5]i32 = @splat(0);
    for (lane_lens, lane_rows, row0s, 0..) |len, count, row0, lane| {
        li[lane] = @intCast(len - row0);
        li[max_lanes + lane] = @intCast(len);
        li[2 * max_lanes + lane] = @intCast(count);
        li[3 * max_lanes + lane] = @intCast(row0);
        for (row0..row0 + count) |row| li[4 * max_lanes + row] = @intCast(lane);
    }
    const lp_ptr = try rig.input(std.mem.sliceAsBytes(&lp));
    const li_ptr = try rig.input(std.mem.sliceAsBytes(&li));
    var lane_positions: [2]u64 = undefined;
    for (lane_lens, 0..) |len, lane| {
        const pos_host = [_]i32{@intCast(len)};
        lane_positions[lane] = try rig.input(std.mem.sliceAsBytes(&pos_host));
    }
    const input_before = try gpu.gpa.dupe(u8, try rig.inputBytes());
    defer gpu.gpa.free(input_before);
    var lane_args: cuda.Args = .{};
    for ([_]u64{ p.proj, lp_ptr, li_ptr, p.qw, p.kw, p.iw, p.inv, q_lane, iq_lane }) |v| lane_args.add(v);
    lane_args.add(eps);
    for ([_]usize{ proj_n, q_heads, kv_heads, index_heads, index_dim, half }) |v| lane_args.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(try module.function("fn_attn_prep_lanes_qsa_fp8"), .{ .grid = .{ .x = @intCast(rows), .y = q_heads + kv_heads + index_heads + 1 }, .block = .{ .x = head_dim } }, s, &lane_args);

    for (lane_rows, row0s, 0..) |count, row0, lane| {
        const p_off = p.proj + row0 * proj_n * 2;
        const q_off = q_ref + row0 * q_row_bytes;
        const iq_off = iq_ref + row0 * iq_bf16_row_bytes;
        try prep(try module.function("fn_attn_prep"), s, .{ .proj = p_off, .qw = p.qw, .kw = p.kw, .iw = p.iw, .inv = p.inv }, lane_positions[lane], q_off, ref_cache[lane][0], ref_cache[lane][1], iq_off, ref_cache[lane][2], count, null);
    }
    const q_lane_bytes = try copy(gpu.gpa, rig, q_lane, rows * q_row_bytes);
    defer gpu.gpa.free(q_lane_bytes);
    const q_ref_bytes = try copy(gpu.gpa, rig, q_ref, rows * q_row_bytes);
    defer gpu.gpa.free(q_ref_bytes);
    try same(q_lane_bytes, q_ref_bytes);
    const iq_lane_bytes = try copy(gpu.gpa, rig, iq_lane, rows * iq_fp8_row_bytes);
    defer gpu.gpa.free(iq_lane_bytes);
    const iq_ref_bytes = try copy(gpu.gpa, rig, iq_ref, rows * iq_bf16_row_bytes);
    defer gpu.gpa.free(iq_ref_bytes);
    try fp8_ref.expectBf16Encoding(iq_ref_bytes, iq_lane_bytes);
    for (0..2) |lane| for (0..3) |cache| {
        const width: usize = if (cache < 2) row_kv else index_dim;
        const cap = lane_lens[lane] + lane_rows[lane] + 1;
        const len = cap * width * 2;
        const actual = try copy(gpu.gpa, rig, lane_cache[lane][cache], len);
        defer gpu.gpa.free(actual);
        const expected = try copy(gpu.gpa, rig, ref_cache[lane][cache], len);
        defer gpu.gpa.free(expected);
        try same(actual, expected);
    };
    if (!std.mem.eql(u8, input_before, try rig.inputBytes())) return error.QsaPrepLanesChangedInput;
}

pub fn run(gpu: check.Gpu, s: cuda.Stream, module: cuda.Module) !void {
    var rig = rig_.Rig{ .gpu = gpu, .s = s };
    defer rig.deinit();
    const x = try makeInputs(gpu.gpa, 8);
    defer gpu.gpa.free(x.proj);
    defer gpu.gpa.free(x.qw);
    defer gpu.gpa.free(x.kw);
    defer gpu.gpa.free(x.iw);
    defer gpu.gpa.free(x.inv);
    const p = try uploadInputs(&rig, x);
    try contiguousAndPaged(s, module, p, &rig);
    try multiLane(gpu, s, module, p, &rig);
    try media(s, module, p, &rig);
    if (!try rig.intact()) return error.QsaPrepChangedCanary;
    std.debug.print("PASS FP8 QSA prep: contiguous, paged, and multi-lane queries match BF16 producer references\n", .{});
}
