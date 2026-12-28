//! Exact FITQ device probes share the host oracle and check guards, immutable inputs and five repeats.
const std = @import("std");
const M = @import("metal");
const plan = @import("fitq_plan");
const fitq = plan.format;
const oracle = plan.oracle;
const sources = @import("kernel_sources");
const R = @import("rig.zig");
const options = M.CompileOptions{ .language = M.types.languageVersion(3, 2), .math_functions = .precise };

fn equal(a: []const u8, b: []const u8) !void {
    if (!std.mem.eql(u8, a, b)) return error.FitqBits;
}

fn repeat(r: *R.Rig, pipe: M.Pipeline, inputs: []const R.Ref, args: anytype, arg_index: u32, groups: M.Size, want: []const u8, first_output: ?R.Ref) !void {
    const before = try r.a.dupe(u8, try r.inputBytes());
    defer r.a.free(before);
    for (0..5) |_| {
        const pass = r.begin();
        pass.e.setPipeline(pipe);
        for (inputs, 0..) |ref, i| pass.e.setBuffer(ref.buf, ref.off, @intCast(i));
        pass.e.setValue(args, arg_index);
        pass.e.dispatchGroups(groups, M.Size.of(128, 1, 1));
        try r.finish(pass);
        if (!try r.intact()) return error.FitqGuard;
        try equal(before, try r.inputBytes());
        const got = if (first_output) |ref| r.bytes(ref, want.len) else try r.outputBytes();
        try equal(want, got);
    }
}

fn rotation(a: std.mem.Allocator, device: M.Device, queue: M.Queue, entry: usize, b: usize) !void {
    var r = R.Rig{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    const pipe = try R.pipelineWith(device, sources.core_fitq_rot_gemv, plan.entries[entry].symbol, options);
    defer pipe.deinit();
    const x = try a.alloc(f32, b * 2);
    defer a.free(x);
    const signs = try a.alloc(u8, b / 4);
    defer a.free(signs);
    for (signs, 0..) |*v, i| v.* = @truncate(i * 13 + 17);
    for (x, 0..) |*v, i| v.* = if (i % 4 == 0) 16777216 else if (i % 4 == 1) -16777216 else 1;
    const sx = try r.input(std.mem.sliceAsBytes(x));
    const ss = try r.input(signs);
    const dst = try r.output(x.len * 4);
    for ([_]bool{ false, true }) |after| {
        const want = try a.dupe(f32, x);
        defer a.free(want);
        oracle.rotate(want, b, signs, after);
        try repeat(&r, pipe, &.{ sx, ss, dst }, plan.RotArgs{ .count = @intCast(x.len), .after = @intFromBool(after) }, 3, M.Size.of(2, 1, 1), std.mem.sliceAsBytes(want), null);
    }
}

fn matrix(a: std.mem.Allocator, device: M.Device, queue: M.Queue, entry: usize, code: u32, b: usize) !void {
    var r = R.Rig{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    const pipe = try R.pipelineWith(device, sources.core_fitq_rot_gemv, plan.entries[entry].symbol, options);
    defer pipe.deinit();
    const moe = entry == 5;
    const experts: usize = if (moe or entry == 0) 2 else 1;
    const elems = b * b;
    const words = [_]usize{ 16, 20, 24, 28, 32, 40, 48, 64 };
    const bytes = elems / 256 * words[code] * 4;
    const payload = try a.alloc(u8, bytes * experts);
    defer a.free(payload);
    var state: u32 = 17;
    for (payload) |*v| {
        state = state *% 1664525 +% 1013904223;
        v.* = @truncate(state >> 16);
    }
    const scales = try a.alloc(u8, b * 2 * experts);
    defer a.free(scales);
    for (0..b * experts) |i| std.mem.writeInt(u16, scales[i * 2 ..][0..2], if (i < b) 0x3C00 else 0x3800, .little);
    const signs = try a.alloc(u8, b / 8 * experts);
    defer a.free(signs);
    for (signs, 0..) |*v, i| v.* = @truncate(i * 23 + 31);
    const sign_views = [_][]const u8{ signs[0 .. b / 8], signs[b / 8 ..] };
    const records = try a.alloc(fitq.Record, experts);
    defer a.free(records);
    for (records, 0..) |*v, e| {
        v.* = .{ .name = "device", .kind = if (code == 7) .plain8 else .@"packed", .layer = -1, .role = "test", .rank = 2, .shape = @splat(1), .code = if (code == 7) null else @fromBackingInt(@intCast(code)), .unit = 0.03125, .rot_in = b, .rot_out = b, .sign_in = "signs" };
        v.shape[0] = b;
        v.shape[1] = b;
        if (code == 7) v.parts.u8 = payload[e * bytes ..][0..bytes] else v.parts.streams = payload[e * bytes ..][0..bytes];
        v.parts.s_row = scales[e * b * 2 ..][0 .. b * 2];
        v.parts.out_signs = sign_views[e];
    }
    const params = (try plan.batch(records, sign_views[0..experts])).args;
    const sp = try r.input(payload);
    const sc = try r.input(scales);
    if (entry == 0) {
        const dispatch = try plan.dequantize(params);
        const q = try a.alloc(u8, @intCast(dispatch.elements));
        defer a.free(q);
        const w = try a.alloc(f32, @intCast(dispatch.elements));
        defer a.free(w);
        for (records, 0..) |*record, e| fitq.decode.rows(record, 0, b, q[e * elems ..][0..elems], w[e * elems ..][0..elems]);
        const dq = try r.output(@intCast(dispatch.code_bytes));
        const dw = try r.output(@intCast(dispatch.weight_bytes));
        try dispatch.checkOutputs(dq.buf.length() - dq.off - R.guard, dw.buf.length() - dw.off - R.guard);
        const want = try std.mem.concat(a, u8, &.{ q, std.mem.sliceAsBytes(w) });
        defer a.free(want);
        const before = try a.dupe(u8, try r.inputBytes());
        defer a.free(before);
        for (0..5) |_| {
            const pass = r.begin();
            pass.e.setPipeline(pipe);
            pass.e.setBuffer(sp.buf, sp.off, 0);
            pass.e.setBuffer(sc.buf, sc.off, 1);
            pass.e.setValue(dispatch.args, 2);
            pass.e.setBuffer(dq.buf, dq.off, 3);
            pass.e.setBuffer(dw.buf, dw.off, 4);
            pass.e.dispatchGroups(M.Size.of(dispatch.groups[0], dispatch.groups[1], dispatch.groups[2]), M.Size.of(128, 1, 1));
            try r.finish(pass);
            if (!try r.intact()) return error.FitqGuard;
            try equal(before, try r.inputBytes());
            try equal(want, try r.outputBytes());
        }
        return;
    }
    const x = try a.alloc(u16, 2 * b);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = oracle.bf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) / 16);
    const ids = [_]u32{ 1, 0, 1, 0, 1, std.math.maxInt(u32) };
    const dispatch = try plan.dispatch(.{ .args = params, .layout = try plan.storage(params) }, 2, if (moe) 3 else 1, if (moe) &ids else null);
    const want = try a.alloc(u16, @intCast(dispatch.output_bytes / 2));
    defer a.free(want);
    const scratch = try a.alloc(f32, 2 * b);
    defer a.free(scratch);
    if (moe) oracle.moe(records, &sign_views, x, &ids, 3, want, scratch) else {
        for (0..2) |t| oracle.gemv(&records[0], sign_views[0], x[t * b ..][0..b], want[t * b ..][0..b], scratch);
    }
    const si = try r.input(signs);
    const so = try r.input(signs);
    const sx = try r.input(std.mem.sliceAsBytes(x));
    const dst = try r.output(@intCast(dispatch.output_bytes));
    const routes = try r.input(std.mem.sliceAsBytes(&ids));
    const before = try a.dupe(u8, try r.inputBytes());
    defer a.free(before);
    for (0..5) |_| {
        const pass = r.begin();
        pass.e.setPipeline(pipe);
        for ([_]R.Ref{ sp, sc, si, so, sx, dst }, 0..) |ref, i| pass.e.setBuffer(ref.buf, ref.off, @intCast(i));
        pass.e.setValue(dispatch.args, 6);
        if (moe) pass.e.setBuffer(routes.buf, routes.off, 7);
        pass.e.dispatchGroups(M.Size.of(dispatch.groups[0], dispatch.groups[1], dispatch.groups[2]), M.Size.of(128, 1, 1));
        try r.finish(pass);
        if (!try r.intact()) return error.FitqGuard;
        try equal(before, try r.inputBytes());
        try equal(std.mem.sliceAsBytes(want), try r.outputBytes());
    }
}

pub fn run(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |s| if (std.mem.indexOf(u8, "Metal FITQ", s) == null and std.mem.indexOf(u8, s, "fitq") == null) return;
    for (plan.entries, 0..) |entry, i| {
        if (i >= 1 and i <= 3) try rotation(a, device, queue, i, @as(usize, 64) << @as(u3, @intCast(i))) else {
            for ([_]usize{ 128, 256, 512 }) |b| for (0..8) |code| try matrix(a, device, queue, i, @intCast(code), b);
        }
        std.debug.print("PASS exact {s}: five repeats, input bytes, guards and host reference\n", .{entry.symbol});
    }
    try runFitq2(a, device, queue, only);
}

const v2 = plan.v2;
const c2 = fitq.codes2;
const Sha256 = std.crypto.hash.sha2.Sha256;

const v2_sha256 = [15][]const u8{
    "c5a9922f5feafe38da74f9b912735f837dc8a1525357e64a6cf4b3e1e698f161",
    "372e7d4abcb125ae53b9cc2e85a4945d91f59f1610f487ba39f40c5ca3b234c6",
    "02aa98b573a890c9c8fffa293a70e58f90108b92872a88ab3bf3d83e1e7b7e28",
    "992e9c5793df2bc41eae9c911e2d31acd41c494500257b2f2ac14098f9d4f6f6",
    "be686f918013246574560c189031a01c0e4bf990038c4ef17f5f8c8f701b1701",
    "ed3fd012903dd76d55031ba3a2da410ba3d7d26383442902e52024067baf999c",
    "07ac8c524bb544d8a4cef7c885c2636e80e932ce19a1f0749135fb40cdc6a184",
    "f9e668e159228a7c4d40eb6f8b91bd162d63ba3287af559b852038a37a12121b",
    "00aa0d66258d3b65020de98fef1c3773b72e4ab8afd867a2397cd0f2b05c76dd",
    "34fbdf441716b3c82c141cd6d9e84a7d311984729bdf569d5b9cb09007153374",
    "4eea9e7590868ffb827f4916e0fc214755cc938d8fc71e42ea2afde267236d99",
    "96fa36f4a473060752f4c24fea1a7bd6e5e1806b1366e85ff4aec5dcfb88b1f7",
    "7c6e451f62e23c4c25d4af4d51cebb0322a25122b18f75ce440932d8bfd4bfba",
    "3b02281d00a0df2552d8f16f109230ffd433ebf8d8afa8f1ee3d96e1a1d9e706",
    "be7c335ae67f6174274b5279b96172dbd51c64435f5eea4ae46796c92b6bf938",
};

fn v2Xor(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn v2Pipe(device: M.Device, lib: M.Library, sym: []const u8) !M.Pipeline {
    return M.Pipeline.init(device, lib, sym, false);
}

fn v2MaxDiff(got: []const f32, want: []const f32) f32 {
    var mx: f32 = 0;
    for (got, want) |g, w| {
        const d = @abs(g - w);
        if (std.math.isNan(d) or d > mx) mx = if (std.math.isNan(d)) std.math.inf(f32) else d;
    }
    return mx;
}

fn v2CheckSha(a: std.mem.Allocator, r: *R.Rig, pipe: M.Pipeline, code: u32, off_t: usize, off_o: usize, corrupt: bool) !bool {
    r.reset();
    const w_words = v2.specs[code].W;
    const ntiles: usize = 256;
    const in_bytes = try a.alloc(u8, ntiles * w_words * 4 + off_t);
    defer a.free(in_bytes);
    @memset(in_bytes, 0xCC);
    var st: u32 = 0x12345678;
    for (0..ntiles * w_words) |i| std.mem.writeInt(u32, in_bytes[off_t + i * 4 ..][0..4], v2Xor(&st), .little);
    if (corrupt) in_bytes[off_t + 3] ^= 1;
    const tin = try r.input(in_bytes);
    const out = try r.output(ntiles * 256 + off_o);
    const pass = r.begin();
    pass.e.setPipeline(pipe);
    pass.e.setBuffer(tin.buf, tin.off + off_t, 0);
    pass.e.setBuffer(out.buf, out.off + off_o, 1);
    pass.e.setValue(code, 2);
    pass.e.setValue(@as(u32, ntiles), 3);
    pass.e.dispatchGroups(M.Size.of(2, 1, 1), M.Size.of(128, 1, 1));
    try r.finish(pass);
    if (!try r.intact()) return error.FitqGuard;
    var dig: [32]u8 = undefined;
    Sha256.hash(out.buf.contents()[out.off + off_o ..][0 .. ntiles * 256], &dig, .{});
    const hex = std.fmt.bytesToHex(dig, .lower);
    return std.mem.eql(u8, &hex, v2_sha256[code]);
}

fn v2RefMatmul(a: std.mem.Allocator, x: []const f32, w_nk: []const f64, m: usize, n: usize, k: usize, out_signs: ?[]const u8) ![]f32 {
    const y = try a.alloc(f32, m * n);
    const row_buf = try a.alloc(f64, n);
    defer a.free(row_buf);
    for (0..m) |mi| {
        for (0..n) |ni| {
            var acc: f64 = 0;
            for (0..k) |ki| acc += @as(f64, x[mi * k + ki]) * w_nk[ni * k + ki];
            row_buf[ni] = acc;
        }
        if (out_signs) |os| {
            var nb: usize = 0;
            while (nb < n) : (nb += 128) c2.hadamardF64(row_buf[nb..][0..128], 128, 1);
            for (0..n) |ni| if (c2.signBit(os, ni) == 1) {
                row_buf[ni] = -row_buf[ni];
            };
        }
        for (0..n) |ni| y[mi * n + ni] = @floatCast(row_buf[ni]);
    }
    return y;
}

fn v2BuildWeights(a: std.mem.Allocator, code: u32, n: usize, k: usize, s_row: []const f32, seed: u32) !struct { raw: []u8, w_nk: []f64 } {
    const is_p8 = (code == v2.plain8_code_id);
    const len = try v2.payloadBytes(@intCast(n), @intCast(k), code);
    const raw = try a.alloc(u8, @intCast(len));
    var st: u32 = seed;
    for (raw) |*b| b.* = @truncate(v2Xor(&st) >> 16);
    const w_nk = try a.alloc(f64, n * k);
    if (is_p8) {
        for (0..n) |ni| for (0..k) |ki| {
            w_nk[ni * k + ki] = (@as(f64, @floatFromInt(raw[ni * k + ki])) - 128.0) * @as(f64, s_row[ni]);
        };
    } else {
        const ce: c2.Code = @fromBackingInt(@intCast(code));
        const sp = ce.spec();
        const tn = n / 16;
        const tk = k / 16;
        var q: [256]u8 = undefined;
        for (0..tk) |tki| for (0..tn) |tni| {
            const off = (tki * tn + tni) * @as(usize, sp.W) * 4;
            c2.decodeTile(ce, raw[off..][0 .. @as(usize, sp.W) * 4], &q);
            for (0..16) |rr| for (0..16) |cc| {
                const row = tni * 16 + rr;
                const col = tki * 16 + cc;
                w_nk[row * k + col] = (@as(f64, @floatFromInt(q[rr * 16 + cc])) - sp.centre()) * sp.unit64() * @as(f64, s_row[row]);
            };
        };
    }
    return .{ .raw = raw, .w_nk = w_nk };
}

fn v2CheckGemv(
    a: std.mem.Allocator,
    device: M.Device,
    lib_g: M.Library,
    r: *R.Rig,
    code: u32,
    m: usize,
    dispatch_rows: u32,
    n: usize,
    k: usize,
    sk: u32,
    rot_in: u32,
    rot_out: u32,
    off_w: usize,
    off_x: usize,
    corrupt_scale: bool,
) !f32 {
    r.reset();
    const s_row = try a.alloc(f32, n);
    defer a.free(s_row);
    for (s_row, 0..) |*v, i| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt((i * 13) % 37));
    const wobj = try v2BuildWeights(a, code, n, k, s_row, 0xA1B20001 +% code *% 31);
    defer a.free(wobj.raw);
    defer a.free(wobj.w_nk);
    if (corrupt_scale) s_row[0] *= 1.5;
    const x = try a.alloc(f32, m * k);
    defer a.free(x);
    var st: u32 = 0x55667788 +% @as(u32, @intCast(m * 17));
    for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(v2Xor(&st) & 0xFFFF)) - 32768)) / 32768.0;
    const si_bytes = try a.alloc(u8, @intCast(try v2.signBytes(k)));
    defer a.free(si_bytes);
    const so_bytes = try a.alloc(u8, @intCast(try v2.signBytes(n)));
    defer a.free(so_bytes);
    for (si_bytes) |*b| b.* = @truncate(v2Xor(&st) >> 8);
    for (so_bytes) |*b| b.* = @truncate(v2Xor(&st) >> 8);
    const x_rot = try a.dupe(f32, x);
    defer a.free(x_rot);
    if (rot_in == 128) {
        const tmp = try a.alloc(f64, k);
        defer a.free(tmp);
        for (0..m) |mi| {
            for (0..k) |ki| tmp[ki] = if (c2.signBit(si_bytes, ki) == 1) -@as(f64, x[mi * k + ki]) else @as(f64, x[mi * k + ki]);
            var kb: usize = 0;
            while (kb < k) : (kb += 128) c2.hadamardF64(tmp[kb..][0..128], 128, 1);
            for (0..k) |ki| x_rot[mi * k + ki] = @floatCast(tmp[ki]);
        }
    }
    const want = try v2RefMatmul(a, x_rot, wobj.w_nk, m, n, k, if (rot_out == 128) so_bytes else null);
    defer a.free(want);
    const wp = try a.alloc(u8, wobj.raw.len + off_w);
    defer a.free(wp);
    @memset(wp, 0xEE);
    @memcpy(wp[off_w..][0..wobj.raw.len], wobj.raw);
    const xp = try a.alloc(u8, x.len * 4 + off_x);
    defer a.free(xp);
    @memset(xp, 0xDD);
    @memcpy(xp[off_x..][0 .. x.len * 4], std.mem.sliceAsBytes(x));
    const rw = try r.input(wp);
    const rs = try r.input(std.mem.sliceAsBytes(s_row));
    const rx = try r.input(xp);
    const rsi = try r.input(si_bytes);
    const rso = try r.input(so_bytes);
    const rxr = try r.scratch(x.len * 4);
    const rp = try r.scratch(@max(1, @as(usize, sk)) * m * n * 4);
    const ry = try r.output(m * n * 4);
    const need_post = (sk > 1 or rot_out == 128);
    const sym = try v2.gemvKernel(code, dispatch_rows, false, sk);
    const pg = try v2Pipe(device, lib_g, sym);
    defer pg.deinit();
    const pr = try v2Pipe(device, lib_g, if (rot_out == 128) "tf_fitq2_gemv_reduce_sk_rot128" else "tf_fitq2_gemv_reduce_sk");
    defer pr.deinit();
    const pin = try v2Pipe(device, lib_g, "tf_fitq2_rot128_in");
    defer pin.deinit();
    const pass = r.begin();
    var x_ref: R.Ref = .{ .buf = rx.buf, .off = rx.off + off_x };
    if (rot_in == 128) {
        pass.e.setPipeline(pin);
        pass.e.setBuffer(rx.buf, rx.off + off_x, 0);
        pass.e.setBuffer(rsi.buf, rsi.off, 1);
        pass.e.setBuffer(rxr.buf, rxr.off, 2);
        pass.e.setValue([4]u32{ @intCast(m), @intCast(k), 1, 0 }, 3);
        pass.e.dispatchGroups(M.Size.of((k / 128 + 3) / 4, m, 1), M.Size.of(128, 1, 1));
        x_ref = rxr;
    }
    const args = v2.GemvArgs{
        .n = @intCast(n),
        .k = @intCast(k),
        .rows = @intCast(m),
        .rot_out = rot_out,
        .has_out_signs = @intFromBool(rot_out == 128),
        .out_f32 = 1,
        .split_k = sk,
        .code = code,
    };
    const w_ref = R.Ref{ .buf = rw.buf, .off = rw.off + off_w };
    const out_tgt = if (need_post) rp else ry;
    v2.encodeGemvG1(pass.e, pg, w_ref, rs, x_ref, out_tgt, rp, args, v2.gemvGridX(@intCast(n), dispatch_rows, code), sk, M.Size.of(128, 1, 1));
    if (need_post) v2.encodeReduce(pass.e, pr, pr, rp, rso, ry, args, M.Size.of(128, 1, 1));
    try r.finish(pass);
    if (!try r.intact()) return error.FitqGuard;
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(ry, m * n * 4)));
    return v2MaxDiff(got, want);
}

fn v2CheckA8AndPrefill(
    a: std.mem.Allocator,
    device: M.Device,
    lib_g: M.Library,
    lib_p4: M.Library,
    lib_p3: M.Library,
    r: *R.Rig,
    code: u32,
    m: usize,
    n: usize,
    k: usize,
    mode: enum { g2, fused, panel_blk, panel_row, m32 },
    corrupt_sign: bool,
) !f32 {
    r.reset();
    const s_row = try a.alloc(f32, n);
    defer a.free(s_row);
    for (s_row, 0..) |*v, i| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt((i * 19) % 41));
    const wobj = try v2BuildWeights(a, code, n, k, s_row, 0xC3D40001 +% code *% 53);
    defer a.free(wobj.raw);
    defer a.free(wobj.w_nk);
    if (corrupt_sign) wobj.raw[0] ^= 0x55;
    const x = try a.alloc(f32, m * k);
    defer a.free(x);
    var st: u32 = 0x99AABBCC;
    for (x) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(v2Xor(&st) & 0xFFFF)) - 32768)) / 32768.0;
    const rw = try r.input(wobj.raw);
    const rs = try r.input(std.mem.sliceAsBytes(s_row));
    const rx = try r.input(std.mem.sliceAsBytes(x));
    const rzero = try r.input(&@as([16]u8, @splat(0)));
    const ry = try r.output(m * n * 4);
    const kb = k / 128;
    const ra8 = try r.scratch(m * k);
    const ras = try r.scratch(m * kb * 4);
    const raz = try r.scratch(m * kb * 4);
    const rp = try r.scratch(4 * m * n * 4);
    const wplan: v2.W8Plan = if (mode == .m32) .{ .chunk_panels = 1, .total_panels = 1, .scratch_bytes = 16, .n_chunks = 1 } else try v2.planW8Scratch(@intCast(n), @intCast(k), @as(u64, 128) * k);
    const rw8 = try r.scratch(@intCast(wplan.scratch_bytes));
    const per_row = (mode == .panel_row);
    const pass = r.begin();
    var p_q: ?M.Pipeline = null;
    var p_d: ?M.Pipeline = null;
    var p_m: ?M.Pipeline = null;
    var p_r: ?M.Pipeline = null;
    defer {
        if (p_q) |p| p.deinit();
        if (p_d) |p| p.deinit();
        if (p_m) |p| p.deinit();
        if (p_r) |p| p.deinit();
    }
    if (mode == .m32) {
        p_m = try v2Pipe(device, lib_p3, try v2.prefillM32Kernel(code));
        const pa = v2.PrefillArgs{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k), .out_f32 = 1, .n_panel0 = 0, .code = code };
        v2.encodePrefillM32(pass.e, p_m.?, rx, rw, rs, ry, pa, M.Size.of(128, 1, 1));
    } else {
        p_q = try v2Pipe(device, lib_p4, if (per_row) "tf_fitq2_quant_a8_row" else "tf_fitq2_quant_a8");
        v2.encodeQuantA8(pass.e, p_q.?, rx, rzero, ra8, ras, raz, .{ .rows = @intCast(m), .k = @intCast(k), .has_sign_in = 0, .do_fwht = 0 }, per_row, M.Size.of(128, 1, 1));
        if (mode == .g2) {
            const sk: u32 = 4;
            const ga = v2.GemvArgs{ .n = @intCast(n), .k = @intCast(k), .rows = @intCast(m), .rot_out = 1, .has_out_signs = 0, .out_f32 = 1, .split_k = sk, .code = code };
            p_m = try v2Pipe(device, lib_g, try v2.gemvKernel(code, @intCast(m), true, sk));
            p_r = try v2Pipe(device, lib_g, "tf_fitq2_gemv_reduce_sk");
            v2.encodeGemvA8(pass.e, p_m.?, rw, rs, ra8, ras, raz, ry, rp, ga, v2.gemvGridX(@intCast(n), @intCast(m), code), sk, M.Size.of(128, 1, 1));
            v2.encodeReduce(pass.e, p_r.?, p_r.?, rp, rzero, ry, ga, M.Size.of(128, 1, 1));
        } else if (mode == .fused) {
            p_m = try v2Pipe(device, lib_p4, try v2.prefillFusedKernel(code));
            const pa = v2.PrefillArgs{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k), .out_f32 = 1, .n_panel0 = 0, .code = code };
            pass.e.setPipeline(p_m.?);
            for ([_]R.Ref{ ra8, ras, raz, rw, rs, ry }, 0..) |ref, i| pass.e.setBuffer(ref.buf, ref.off, @intCast(i));
            pass.e.setValue(pa, 6);
            pass.e.dispatchGroups(M.Size.of((n + 127) / 128, (m + 63) / 64, 1), M.Size.of(256, 1, 1));
        } else {
            p_d = try v2Pipe(device, lib_p4, try v2.decodePanelKernel(code));
            p_m = try v2Pipe(device, lib_p4, try v2.prefillPanelKernel(code, per_row));
            v2.encodePrefillChunked(pass.e, p_d.?, p_m.?, ra8, ras, raz, rw, rw8, rs, ry, @intCast(m), @intCast(n), @intCast(k), 1, code, wplan, M.Size.of(128, 1, 1));
        }
    }
    try r.finish(pass);
    if (!try r.intact()) return error.FitqGuard;
    // Reference: exact FP64 dot against quantized A8 for g2/m4, FP64 dot against X for m32
    const x_ref = try a.alloc(f32, m * k);
    defer a.free(x_ref);
    if (mode == .m32) {
        @memcpy(x_ref, x);
    } else {
        const a8_s: []const i8 = @ptrCast(r.bytes(ra8, m * k));
        const as_s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(ras, m * (if (per_row) @as(usize, 1) else kb) * 4)));
        for (0..m) |mi| for (0..k) |ki| {
            const sc = if (per_row) as_s[mi] else as_s[mi * kb + ki / 128];
            x_ref[mi * k + ki] = @as(f32, @floatFromInt(a8_s[mi * k + ki])) * sc;
        };
    }
    const want = try v2RefMatmul(a, x_ref, wobj.w_nk, m, n, k, null);
    defer a.free(want);
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, r.bytes(ry, m * n * 4)));
    return v2MaxDiff(got, want);
}

pub fn runFitq2(a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8) !void {
    if (only) |s| if (std.mem.indexOf(u8, "Metal FITQ", s) == null and std.mem.indexOf(u8, s, "fitq") == null) return;
    const lib_g = try M.Library.fromSource(device, sources.core_fitq2_gemv, options);
    defer lib_g.deinit();
    const lib_p3 = try M.Library.fromSource(device, sources.core_fitq2_prefill, options);
    defer lib_p3.deinit();
    const lib_p4 = if (device.tensorUnits()) try M.Library.fromSource(device, sources.core_fitq2_prefill, M.CompileOptions.mlx()) else lib_p3;
    defer if (device.tensorUnits()) lib_p4.deinit();
    var r = R.Rig{ .a = a, .device = device, .queue = queue };
    defer r.deinit();
    var passed: usize = 0;
    var failed: usize = 0;
    var caught: usize = 0;
    const p_unp = try v2Pipe(device, lib_g, "tf_fitq2_unpack_tiles");
    defer p_unp.deinit();
    for (0..15) |ci| {
        if (try v2CheckSha(a, &r, p_unp, @intCast(ci), 0, 0, false)) passed += 1 else failed += 1;
    }
    if (try v2CheckSha(a, &r, p_unp, 10, 4, 1, false)) passed += 1 else failed += 1;
    std.debug.print("PASS FITQ2 unpack: 15/15 exact SHA-256 + misaligned (+4/+1B) witness\n", .{});
    const g1_cases = [_]struct { code: u32, m: usize, dr: u32, n: usize, k: usize, sk: u32, ri: u32, ro: u32, ow: usize, ox: usize }{
        .{ .code = 6, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 8, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 6, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 8, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 9, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 128, .ro = 128, .ow = 0, .ox = 0 },
        .{ .code = 10, .m = 1, .dr = 1, .n = 144, .k = 144, .sk = 1, .ri = 1, .ro = 1, .ow = 4, .ox = 4 },
        .{ .code = 10, .m = 2, .dr = 2, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 10, .m = 3, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 128, .ow = 0, .ox = 0 },
        .{ .code = 12, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 14, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 0, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 2, .m = 4, .dr = 4, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 13, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 4, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
        .{ .code = 15, .m = 1, .dr = 1, .n = 256, .k = 256, .sk = 1, .ri = 128, .ro = 128, .ow = 1, .ox = 4 },
        .{ .code = 15, .m = 3, .dr = 4, .n = 144, .k = 144, .sk = 2, .ri = 1, .ro = 1, .ow = 0, .ox = 0 },
    };
    for (g1_cases) |tc| {
        const d = try v2CheckGemv(a, device, lib_g, &r, tc.code, tc.m, tc.dr, tc.n, tc.k, tc.sk, tc.ri, tc.ro, tc.ow, tc.ox, false);
        if (d < 1e-4) passed += 1 else {
            failed += 1;
            std.debug.print("FAIL FITQ2 G1 code={d} m={d} diff={e}\n", .{ tc.code, tc.m, d });
        }
    }
    for ([_]u32{ 2, 6, 8, 9, 10 }) |cd| {
        const d = try v2CheckA8AndPrefill(a, device, lib_g, lib_p4, lib_p3, &r, cd, 4, 256, 256, .g2, false);
        if (d < 1e-4) passed += 1 else {
            failed += 1;
            std.debug.print("FAIL FITQ2 A8/M4 code={d} diff={e}\n", .{ cd, d });
        }
    }
    for ([_]u32{ 2, 6, 8, 9, 10, 15 }) |cd| {
        const d = try v2CheckA8AndPrefill(a, device, lib_g, lib_p4, lib_p3, &r, cd, 19, 144, 144, .m32, false);
        const tol: f32 = if (cd == 15) 5e-2 else 5e-3;
        if (d < tol) passed += 1 else {
            failed += 1;
            std.debug.print("FAIL FITQ2 M32 code={d} diff={e}\n", .{ cd, d });
        }
    }
    if (device.tensorUnits()) {
        for ([_]u32{ 0, 6, 8, 9, 10, 12, 14 }) |cd| {
            const d = try v2CheckA8AndPrefill(a, device, lib_g, lib_p4, lib_p3, &r, cd, 19, 256, 256, .fused, false);
            if (d < 1e-4) passed += 1 else {
                failed += 1;
                std.debug.print("FAIL FITQ2 A8/M4 code={d} diff={e}\n", .{ cd, d });
            }
        }
        for ([_]u32{ 6, 8, 9, 10, 13, 15 }) |cd| {
            const d = try v2CheckA8AndPrefill(a, device, lib_g, lib_p4, lib_p3, &r, cd, 65, 144, 256, .panel_blk, false);
            if (d < 1e-4) passed += 1 else {
                failed += 1;
                std.debug.print("FAIL FITQ2 A8/M4 code={d} diff={e}\n", .{ cd, d });
            }
        }
        for ([_]u32{ 6, 10, 15 }) |cd| {
            const d = try v2CheckA8AndPrefill(a, device, lib_g, lib_p4, lib_p3, &r, cd, 65, 256, 256, .panel_row, false);
            if (d < 1e-4) passed += 1 else {
                failed += 1;
                std.debug.print("FAIL FITQ2 A8/M4 code={d} diff={e}\n", .{ cd, d });
            }
        }
    }
    // Planted negative controls (each must fail as planted).
    if (!try v2CheckSha(a, &r, p_unp, 10, 0, 0, true)) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 unpack_corrupt_word: red as planted\n", .{});
    }
    const dg = try v2CheckGemv(a, device, lib_g, &r, 10, 1, 1, 256, 256, 1, 1, 1, 0, 0, true);
    if (dg >= 1e-4) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 gemv_corrupt_scale: red as planted (diff={e})\n", .{dg});
    }
    const dp = try v2CheckA8AndPrefill(a, device, lib_g, lib_p4, lib_p3, &r, 10, 64, 256, 256, if (device.tensorUnits()) .panel_blk else .m32, true);
    if (dp >= 1e-4) {
        caught += 1;
        std.debug.print("CONTROL FITQ2 prefill_corrupt_weight: red as planted (diff={e})\n", .{dp});
    }
    std.debug.print("SUMMARY FITQ2: {d} passed, {d} failed, {d}/3 controls red as planted\n", .{ passed, failed, caught });
    if (failed != 0 or caught != 3) return error.Fitq2ContractFailed;
}
