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
    try @import("metal_fitq_v2.zig").run(a, device, queue, only);
}
