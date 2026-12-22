//! Exact FITQ 2.0 Metal device probes share the host oracle and verify guards, immutable inputs and 5 repeats.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq2_plan");
const oracle = plan.oracle;
const sources = @import("kernel_sources");
const R = @import("rig.zig");

const options = M.CompileOptions{
    .language = M.types.languageVersion(3, 2),
    .math_functions = .precise,
};

fn equal(a: []const u8, b: []const u8) !void {
    if (!std.mem.eql(u8, a, b)) return error.Fitq2Bits;
}

fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

fn fillPrng(dst: []u8, seed: u32) void {
    var st = seed;
    for (dst) |*v| {
        st = st *% 1664525 +% 1013904223;
        v.* = @truncate(st >> 16);
    }
}

fn appendMatrix(
    a: std.mem.Allocator,
    weights: *std.ArrayList(u8),
    code: u32,
    n: u32,
    k: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    seed: u32,
) !plan.Desc {
    const p_off = align256(weights.items.len);
    const p_bytes = try plan.payloadBytes(code, n, k);
    const s_off = align256(p_off + p_bytes);
    const s_bytes = try plan.scaleBytes(n);
    const si_off = align256(s_off + s_bytes);
    const si_bytes: u64 = if (rot_in > 1) plan.signBytes(k) else 0;
    const so_off = align256(si_off + si_bytes);
    const so_bytes: u64 = if (rot_out > 1) plan.signBytes(n) else 0;
    const end = align256(so_off + so_bytes);
    const old_len = weights.items.len;
    try weights.resize(a, @intCast(end));
    @memset(weights.items[old_len..], 0);

    fillPrng(weights.items[@intCast(p_off)..][0..@intCast(p_bytes)], seed);
    for (0..n) |r| {
        const sr: f32 = 0.25 + @as(f32, @floatFromInt((r + seed) % 17)) * 0.03125;
        std.mem.writeInt(u32, weights.items[@intCast(s_off + r * 4)..][0..4], @bitCast(sr), .little);
    }
    if (rot_in > 1) fillPrng(weights.items[@intCast(si_off)..][0..@intCast(si_bytes)], seed +% 17);
    if (rot_out > 1) fillPrng(weights.items[@intCast(so_off)..][0..@intCast(so_bytes)], seed +% 31);

    return .{
        .payload_off = p_off,
        .s_row_off = s_off,
        .sign_in_off = si_off,
        .sign_out_off = so_off,
        .n = n,
        .k = k,
        .code = code,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .unit = if (code == plan.plain8_code) 1.0 else (0.03125 + @as(f32, @floatFromInt(code % 5)) * 0.0078125),
        .flags = flags,
        .pad = 0,
    };
}

fn fillBf16Input(dst: []u16, seed: u32) void {
    var st = seed;
    for (dst, 0..) |*v, i| {
        st = st *% 1664525 +% 1013904223;
        const mag = @as(f32, @floatFromInt(@as(i32, @intCast((st >> 16) % 29)) - 14)) * 0.0625;
        v.* = oracle.bf16(if (i % 31 == 0) -0.0 else mag);
    }
}

fn repeat(
    r: *R.Rig,
    pipe: M.Pipeline,
    bufs: []const R.Ref,
    args: anytype,
    arg_idx: u32,
    groups: [3]u32,
    want: []const u8,
) !void {
    const before = try r.a.dupe(u8, try r.inputBytes());
    defer r.a.free(before);
    for (0..5) |_| {
        const pass = r.begin();
        pass.e.setPipeline(pipe);
        for (bufs, 0..) |ref, i| pass.e.setBuffer(ref.buf, ref.off, @intCast(i));
        pass.e.setValue(args, arg_idx);
        pass.e.dispatchGroups(M.Size.of(groups[0], groups[1], groups[2]), M.Size.of(128, 1, 1));
        try r.finish(pass);
        if (!try r.intact()) return error.Fitq2Guard;
        try equal(before, try r.inputBytes());
        try equal(want, try r.outputBytes());
    }
}

fn probeDequant(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline) !void {
    var weights: std.ArrayList(u8) = .empty;
    defer weights.deinit(a);
    var descs: [plan.code_count]plan.Desc = undefined;
    for (0..plan.code_count) |c| {
        descs[c] = try appendMatrix(a, &weights, @intCast(c), 32, 144, 1, 1, 0, 100 +% @as(u32, @intCast(c)) * 19);
    }
    for (0..plan.code_count) |c| {
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const sw = try r.input(weights.items);
        const sd = try r.input(std.mem.sliceAsBytes(&descs));
        const ext = try plan.dequantBytes(descs[c]);
        const dq = try r.output(@intCast(ext.q_bytes));
        const dw = try r.output(@intCast(ext.w_bytes));
        _ = try plan.validateDequantDispatch(&descs, @intCast(c), weights.items.len, ext.q_bytes, ext.w_bytes);

        const q_want = try a.alloc(u8, @intCast(ext.elements));
        defer a.free(q_want);
        const w_want = try a.alloc(f32, @intCast(ext.elements));
        defer a.free(w_want);
        oracle.dequant(weights.items, descs[c], q_want, w_want);
        const want = try std.mem.concat(a, u8, &.{ q_want, std.mem.sliceAsBytes(w_want) });
        defer a.free(want);
        try repeat(&r, pipe, &.{ sw, sd, dq, dw }, @as(u32, @intCast(c)), 4, ext.groups, want);
    }
}

fn probeRotIn(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline) !void {
    for ([_]u32{ 128, 256, 512 }) |b| {
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const tokens: u32 = 2;
        const k: u32 = b * 2;
        const x_stride: u32 = k + 16;
        const x = try a.alloc(u16, @as(usize, tokens) * x_stride);
        defer a.free(x);
        for (x, 0..) |*v, i| v.* = oracle.bf16(switch (i % 7) {
            0 => 16777216.0,
            1 => -16777216.0,
            2 => 1.0,
            3 => -0.0,
            4 => -3.5,
            5 => 0.125,
            else => 7.25,
        });
        const signs = try a.alloc(u8, @intCast(plan.signBytes(k)));
        defer a.free(signs);
        fillPrng(signs, 701 +% b);

        const call = plan.RotCall{ .tokens = tokens, .k = k, .rot_in = b, .x_stride = x_stride };
        const disp = try plan.validateRotDispatch(call, x.len * 2, signs.len, @as(u64, tokens) * k * 4);
        const want = try a.alloc(f32, @as(usize, tokens) * k);
        defer a.free(want);
        oracle.rotInBf16(x, signs, call, want);

        const sx = try r.input(std.mem.sliceAsBytes(x));
        const ss = try r.input(signs);
        const sy = try r.output(@intCast(disp.output_bytes));
        try repeat(&r, pipe, &.{ sx, ss, sy }, disp.call, 3, disp.groups, std.mem.sliceAsBytes(want));
    }
}

fn denseOne(
    a: std.mem.Allocator,
    device: M.Device,
    queue: M.Queue,
    pipe: M.Pipeline,
    code: u32,
    rot: u32,
    pre_rot: bool,
    seed: u32,
) !void {
    const n: u32 = if (rot == 1) 64 else if (rot == 128) 256 else rot;
    const k: u32 = if (rot == 1) 64 else if (rot == 128) 256 else rot;
    var weights: std.ArrayList(u8) = .empty;
    defer weights.deinit(a);
    const flags: u32 = if (pre_rot) plan.flag_input_rotated else 0;
    const desc = try appendMatrix(a, &weights, code, n, k, rot, rot, flags, seed);
    const descs = [_]plan.Desc{desc};

    const max_tokens: u32 = 17;
    const x_bf16 = try a.alloc(u16, @as(usize, max_tokens) * k);
    defer a.free(x_bf16);
    fillBf16Input(x_bf16, seed +% 53);

    const x_f32 = try a.alloc(f32, @as(usize, max_tokens) * k);
    defer a.free(x_f32);
    if (pre_rot) {
        if (rot > 1) {
            oracle.rotInBf16(x_bf16, weights.items[@intCast(desc.sign_in_off)..], .{ .tokens = max_tokens, .k = k, .rot_in = rot, .x_stride = k }, x_f32);
        } else {
            for (x_f32, x_bf16) |*dst, h| dst.* = oracle.bf16ToF32(h);
        }
    }

    const scratch = try a.alloc(f32, @as(usize, k) + n);
    defer a.free(scratch);
    var row0_m1: ?[]u8 = null;
    defer if (row0_m1) |buf| a.free(buf);

    for ([_]u32{ 1, 17 }) |tokens| {
        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const call = plan.Call{
            .tokens = tokens,
            .topk = 1,
            .num_experts = 1,
            .desc_base = 0,
            .desc_stride = 1,
            .up_desc_base = 0,
            .x_stride = k,
            .y_stride = n,
        };
        const x_slice = if (pre_rot)
            std.mem.sliceAsBytes(x_f32[0 .. @as(usize, tokens) * k])
        else
            std.mem.sliceAsBytes(x_bf16[0 .. @as(usize, tokens) * k]);
        const disp = try plan.validateDenseDispatch(&descs, call, weights.items.len, x_slice.len, @as(u64, tokens) * n * 2);

        const want = try a.alloc(u16, @as(usize, tokens) * n);
        defer a.free(want);
        oracle.denseBf16(weights.items, &descs, x_slice, call, want, scratch);

        const sw = try r.input(weights.items);
        const sd = try r.input(std.mem.sliceAsBytes(&descs));
        const sx = try r.input(x_slice);
        const sy = try r.output(@intCast(disp.output_bytes));
        try repeat(&r, pipe, &.{ sw, sd, sx, sy }, disp.call, 4, disp.groups, std.mem.sliceAsBytes(want));

        const got_row0 = r.bytes(sy, @as(usize, n) * 2);
        if (tokens == 1) {
            row0_m1 = try a.dupe(u8, got_row0);
        } else {
            try equal(row0_m1.?, got_row0);
        }
    }
}

fn probeDense(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline) !void {
    const rep_codes = [_]u32{ 0, 1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 14, 15 };
    for (rep_codes, 0..) |code, idx| {
        try denseOne(a, device, queue, pipe, code, 128, false, 1100 +% @as(u32, @intCast(idx)) * 37);
        try denseOne(a, device, queue, pipe, code, 128, true, 1700 +% @as(u32, @intCast(idx)) * 41);
    }
    for ([_]u32{ 1, 256, 512 }) |rot| {
        for ([_]u32{ 0, 6, 9, 12, 14, 15 }, 0..) |code, idx| {
            try denseOne(a, device, queue, pipe, code, rot, false, 2300 +% rot +% @as(u32, @intCast(idx)) * 29);
            try denseOne(a, device, queue, pipe, code, rot, true, 2900 +% rot +% @as(u32, @intCast(idx)) * 31);
        }
    }
}

fn probeMoe(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline) !void {
    const codes = [_]u32{ 6, 9, 10, 15 };
    const routes = [_]u32{ 0, 1, plan.inactive_route, 3, 2, 0 };
    const tokens: u32 = 2;
    const topk: u32 = 3;
    const out_rows: usize = tokens * topk;

    for ([_]u32{ 128, 256 }) |rot| {
        for ([_]u32{ 0, plan.flag_slot_input, plan.flag_input_rotated }) |flags| {
            var weights: std.ArrayList(u8) = .empty;
            defer weights.deinit(a);
            var descs: [codes.len]plan.Desc = undefined;
            for (codes, 0..) |code, e| {
                descs[e] = try appendMatrix(a, &weights, code, rot, rot, rot, rot, flags, 3100 +% rot +% @as(u32, @intCast(e)) * 43);
            }
            const call = plan.Call{
                .tokens = tokens,
                .topk = topk,
                .num_experts = codes.len,
                .desc_base = 0,
                .desc_stride = 1,
                .up_desc_base = 0,
                .x_stride = rot,
                .y_stride = rot,
            };
            const in_rows: usize = if ((flags & plan.flag_slot_input) != 0) out_rows else tokens;
            const pre_rot = (flags & plan.flag_input_rotated) != 0;
            const x_bf16 = try a.alloc(u16, in_rows * rot);
            defer a.free(x_bf16);
            fillBf16Input(x_bf16, 3500 +% rot +% flags);
            const x_f32 = try a.alloc(f32, in_rows * rot);
            defer a.free(x_f32);
            if (pre_rot) for (x_f32, x_bf16) |*dst, h| {
                dst.* = oracle.bf16ToF32(h);
            };
            const x_bytes = if (pre_rot) std.mem.sliceAsBytes(x_f32) else std.mem.sliceAsBytes(x_bf16);

            const disp = try plan.validateMoeDispatch(
                &descs,
                call,
                weights.items.len,
                x_bytes.len,
                @as(u64, out_rows) * rot * 2,
                routes.len * 4,
                &routes,
                false,
            );
            const want = try a.alloc(u16, out_rows * rot);
            defer a.free(want);
            const scratch = try a.alloc(f32, 2 * @as(usize, rot));
            defer a.free(scratch);
            oracle.moeBf16(weights.items, &descs, x_bytes, &routes, call, want, scratch);
            if (!std.mem.allEqual(u16, want[2 * rot ..][0..rot], 0)) return error.Fitq2Bits;

            var r = R.Rig{ .a = a, .device = device, .queue = queue };
            defer r.deinit();
            const sw = try r.input(weights.items);
            const sd = try r.input(std.mem.sliceAsBytes(&descs));
            const sx = try r.input(x_bytes);
            const sy = try r.output(@intCast(disp.output_bytes));
            const sr = try r.input(std.mem.sliceAsBytes(&routes));
            try repeat(&r, pipe, &.{ sw, sd, sx, sy, sr }, disp.call, 5, disp.groups, std.mem.sliceAsBytes(want));
        }
    }
}

fn probeMoeGuSwiglu(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline) !void {
    const g_codes = [_]u32{ 1, 8, 11, 15 };
    const u_codes = [_]u32{ 6, 9, 12, 14 };
    const routes = [_]u32{ 0, 2, plan.inactive_route, 3, 1, 0 };
    const tokens: u32 = 2;
    const topk: u32 = 3;
    const out_rows: usize = tokens * topk;

    for ([_]u32{ 1, 128, 256, 512 }) |rot| {
        const dim: u32 = if (rot == 1) 64 else rot;
        var weights: std.ArrayList(u8) = .empty;
        defer weights.deinit(a);
        var descs: [g_codes.len * 2]plan.Desc = undefined;
        for (0..g_codes.len) |e| {
            descs[e] = try appendMatrix(a, &weights, g_codes[e], dim, dim, rot, rot, plan.flag_input_rotated, 4100 +% rot +% @as(u32, @intCast(e)) * 37);
            descs[g_codes.len + e] = try appendMatrix(a, &weights, u_codes[e], dim, dim, rot, rot, plan.flag_input_rotated, 4500 +% rot +% @as(u32, @intCast(e)) * 53);
        }
        const call = plan.Call{
            .tokens = tokens,
            .topk = topk,
            .num_experts = g_codes.len,
            .desc_base = 0,
            .desc_stride = 1,
            .up_desc_base = g_codes.len,
            .x_stride = dim,
            .y_stride = dim,
        };
        const x_rot = try a.alloc(f32, @as(usize, tokens) * dim);
        defer a.free(x_rot);
        var st: u32 = 4901 +% rot;
        for (x_rot) |*v| {
            st = st *% 1664525 +% 1013904223;
            v.* = @as(f32, @floatFromInt(@as(i32, @intCast((st >> 16) % 25)) - 12)) * 0.0625;
        }
        const disp = try plan.validateMoeDispatch(
            &descs,
            call,
            weights.items.len,
            x_rot.len * 4,
            @as(u64, out_rows) * dim * 2,
            routes.len * 4,
            &routes,
            true,
        );
        const want = try a.alloc(u16, out_rows * dim);
        defer a.free(want);
        const scratch = try a.alloc(f32, 2 * @as(usize, dim));
        defer a.free(scratch);
        oracle.moeGuSwigluBf16(weights.items, &descs, x_rot, &routes, call, want, scratch);
        if (!std.mem.allEqual(u16, want[2 * dim ..][0..dim], 0)) return error.Fitq2Bits;

        var r = R.Rig{ .a = a, .device = device, .queue = queue };
        defer r.deinit();
        const sw = try r.input(weights.items);
        const sd = try r.input(std.mem.sliceAsBytes(&descs));
        const sx = try r.input(std.mem.sliceAsBytes(x_rot));
        const sy = try r.output(@intCast(disp.output_bytes));
        const sr = try r.input(std.mem.sliceAsBytes(&routes));
        try repeat(&r, pipe, &.{ sw, sd, sx, sy, sr }, disp.call, 5, disp.groups, std.mem.sliceAsBytes(want));
    }
}

fn probeMoeMix(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline) !void {
    const call = plan.MixCall{ .hidden = 257, .topk = 8, .tokens = 3, .pad = 0 };
    const slots: usize = @as(usize, call.tokens) * call.topk;
    const experts = try a.alloc(u16, slots * call.hidden);
    defer a.free(experts);
    const weights = try a.alloc(u16, slots);
    defer a.free(weights);
    const shared = try a.alloc(u16, @as(usize, call.tokens) * call.hidden);
    defer a.free(shared);
    const gate = try a.alloc(u16, call.tokens);
    defer a.free(gate);
    fillBf16Input(experts, 5101);
    fillBf16Input(weights, 5201);
    fillBf16Input(shared, 5301);
    gate[0] = oracle.bf16(-1.75);
    gate[1] = oracle.bf16(0.0);
    gate[2] = oracle.bf16(2.25);

    const disp = try plan.validateMixDispatch(call, experts.len * 2, weights.len * 2, shared.len * 2, gate.len * 2, shared.len * 2);
    const want = try a.alloc(u16, @as(usize, call.tokens) * call.hidden);
    defer a.free(want);
    oracle.moeMixBf16(experts, weights, shared, gate, call, want);

    var r = R.Rig{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    const se = try r.input(std.mem.sliceAsBytes(experts));
    const sw = try r.input(std.mem.sliceAsBytes(weights));
    const ss = try r.input(std.mem.sliceAsBytes(shared));
    const sg = try r.input(std.mem.sliceAsBytes(gate));
    const so = try r.output(@intCast(disp.out_bytes));
    try repeat(&r, pipe, &.{ se, sw, ss, sg, so }, disp.call, 5, disp.groups, std.mem.sliceAsBytes(want));
}

pub fn run(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !bool {
    if (only) |s| if (std.mem.indexOf(u8, "Metal FITQ2", s) == null and std.mem.indexOf(u8, s, "fitq2") == null) return false;
    const lib = try M.Library.fromSource(device, sources.core_fitq2_kernels, options);
    defer lib.deinit();
    for (plan.entries, 0..) |entry, i| {
        const pipe = try M.Pipeline.init(device, lib, entry.symbol, false);
        defer pipe.deinit();
        switch (i) {
            0 => try probeDequant(a, device, queue, pipe),
            1 => try probeRotIn(a, device, queue, pipe),
            2 => try probeDense(a, device, queue, pipe),
            3 => try probeMoe(a, device, queue, pipe),
            4 => try probeMoeGuSwiglu(a, device, queue, pipe),
            5 => try probeMoeMix(a, device, queue, pipe),
            else => unreachable,
        }
        std.debug.print("PASS exact {s}: five repeats, input bytes, guards and host reference\n", .{entry.symbol});
    }
    return true;
}
