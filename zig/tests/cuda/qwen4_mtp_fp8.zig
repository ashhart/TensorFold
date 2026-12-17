//! Replay a fixed MTP state with only the routed MLP result replaced by a scalar reference.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const L = @import("lanes");
const host = F.mtp_host;
const control = @import("qwen4_mtp_control.zig");
const check = @import("check.zig");
const G = F.cuda_gpu.WithMtpProbe(C, Probe);
const B = G.Storage;
const E = F.engine.Engine(G);
const D = F.cuda_draw.Drawer(C, L, B);
const A = F.lanes_adapter.Adapter(E, D, L);
const M = F.mtp_drafter.Drafter(E, A, L);
const hidden = 2048;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return @import("qwen4_tests.zig").Loader.loadGpu(G, a, b, c, p);
    }
};

fn read(b: *B, tensor: E.Tensor, dst: anytype) !void {
    const bytes = std.mem.sliceAsBytes(dst);
    if (tensor.rows != 1 or try tensor.bytes() != bytes.len) return error.Qwen4MtpCheckShape;
    try b.read(tensor.buffer, tensor.offset, bytes);
}

// Bound both relative L2 and peak error because scalar and MMA reductions differ in order.
fn compare(comptime name: []const u8, got: []const u16, want: []const u16, expect_match: bool) !void {
    const stats = control.measure(got, want) catch |err| {
        std.debug.print("FAIL QWEN4_MTP " ++ name ++ " {s}\n", .{@errorName(err)});
        return err;
    };
    std.debug.print("QWEN4_MTP " ++ name ++ " rel_l2={d:.7} max_abs={d:.7} at={d} peak={d:.7} different_bf16_words={d}/{d}\n", .{
        stats.rel, stats.worst, stats.index, stats.peak, stats.different_words, got.len,
    });
    try check.expect(stats.accepted() == expect_match, name ++ " expected within_tolerance={}", .{expect_match});
}

const Probe = struct {
    reader: *F.reader.Reader,
    calls: usize = 0,
    input: [hidden]u16 = undefined,
    expected: [hidden]u16 = undefined,
    baseline: [hidden]u16 = undefined,
    expert: usize = undefined,

    pub fn inspect(p: *Probe, b: *B, x: E.Tensor, logits: E.Tensor, gate: E.Tensor, shared: E.Tensor, picks: E.Tensor, weights: E.Tensor, y: E.Tensor) !void {
        p.calls += 1;
        if (p.calls >= 2 and p.calls <= 4) {
            var replay: [hidden]u16 = undefined;
            try read(b, x, &replay);
            try check.sameBytes("replay MLP input", std.mem.asBytes(&replay), std.mem.asBytes(&p.input));
            if (p.calls == 2) return b.write(y.buffer, y.offset, std.mem.asBytes(&p.expected));
            // Passes three and four observe the actual device output without injecting a row.
            var device: [hidden]u16 = undefined;
            try read(b, y, &device);
            if (p.calls == 3) return compare("planted_mixed", &device, &p.expected, false);
            return check.sameBytes("restored mixed", std.mem.asBytes(&device), std.mem.asBytes(&p.baseline));
        }
        if (p.calls != 1) return error.Qwen4MtpCheckCount;
        try read(b, x, &p.input);
        var scores: [256]u16 = undefined;
        var ids: [8]i32 = undefined;
        var w: [8]u16 = undefined;
        try read(b, logits, &scores);
        try read(b, picks, &ids);
        try read(b, weights, &w);
        const reference = @import("qwen4_mtp_reference.zig");
        var ref: [256]u16 = undefined;
        try reference.router(p.reader, &p.input, &ref);
        try compare("router", &scores, &ref, true);
        var selected: [8]usize = undefined;
        var prob: [8]f32 = undefined;
        host.route(&ref, &selected, &prob);
        var rounded: [8]u16 = undefined;
        for (0..8) |i| {
            rounded[i] = host.bf16(prob[i]);
            try check.expect(ids[i] == selected[i] and w[i] == rounded[i], "slot {d} got {d}/{d} expected {d}/{d}", .{ i, ids[i], host.float(w[i]), selected[i], host.float(rounded[i]) });
        }
        check.pass("QWEN4_MTP top8 ids={any} weights_bf16={any}", .{ ids, w });
        var g: [1]u16 = undefined;
        var residual: [hidden]u16 = undefined;
        p.expert = selected[0];
        try read(b, gate, &g);
        try read(b, shared, &residual);
        try read(b, y, &p.baseline);
        try reference.mix(p.reader, &p.input, selected, rounded, &residual, g[0], &p.expected);
        try compare("mixed", &p.baseline, &p.expected, true);
    }
};

pub fn run(gpu: check.Gpu, model: []const u8) !void {
    if (!C.kernels.available) return error.BuiltWithoutKernels;
    const a = gpu.gpa;
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var b: B = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var p: F.Problem = .{};
    errdefer if (p.name().len != 0) std.debug.print("QWEN4_MTP refused {s}\n", .{p.name()});
    const e = try E.open(a, gpu.io, model, &b, .{ .capacity = 128, .window = 8, .streams = 1, .budget = (try gpu.ctx.memInfo()).free }, &p, Loader{});
    defer e.close() catch {};
    const c = &e.c;
    if (c.hidden != hidden or c.intermediate != 512 or c.experts != 256 or c.top_k != 8 or c.quant.mode != .fp8_block) return error.Qwen4RouterGeometry;
    var d = try D.load(&b, c.vocab, 8, 1, C.kernels.sample, C.kernels.torch_argmax);
    defer d.close() catch {};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const m = try M.load(a, e, &adapter, 4, M.prompt_rows, (try gpu.ctx.memInfo()).free, &p);
    defer {
        b.drain() catch @panic("MTP drain failed");
        m.deinitDrained();
    }
    try b.drain();
    const layer = if (m.fp8) |*v| v else return error.Qwen4MtpMissing;
    try @import("qwen4_mtp_bytes.zig").check(a, &e.reader, layer);
    const input = try a.alloc(u16, c.wide());
    defer a.free(input);
    const got = try a.alloc(u16, c.vocab);
    defer a.free(got);
    const ref = try a.alloc(u16, c.vocab);
    defer a.free(ref);
    const trial = try a.alloc(u16, c.vocab);
    defer a.free(trial);
    var rng = std.Random.DefaultPrng.init(0x4d5450);
    for ([_]u32{ 17, 319, 2027 }) |token| {
        var probe: Probe = .{ .reader = &e.reader };
        e.gpu.mtp_probe = &probe;
        defer e.gpu.mtp_probe = null;
        for (input) |*v| v.* = host.bf16(@as(f32, @floatFromInt(rng.random().int(i16))) / 16384);
        std.debug.print("QWEN4_MTP input_token={d}\n", .{token});
        try m.checkRow(input, token, got);
        try m.checkRow(input, token, ref);
        try check.expect(probe.calls == 2, "expected two MTP calls, got {d}", .{probe.calls});
        try compare("logits", got, ref, true);
        const greedy = host.argmax(got);
        try check.expect(greedy == host.argmax(ref), "greedy id {d}, expected {d}", .{ greedy, host.argmax(ref) });
        check.pass("QWEN4_MTP logits={d} greedy={d}", .{ c.vocab, greedy });
        try planted(&b, m, layer, &probe, input, token, trial);
        try compare("planted_logits", trial, ref, false);
        try m.checkRow(input, token, trial);
        try check.expect(probe.calls == 4, "expected four MTP calls, got {d}", .{probe.calls});
        try check.sameBytes("restored logits", std.mem.sliceAsBytes(trial), std.mem.sliceAsBytes(got));
        check.pass("QWEN4_MTP control token={d} rejected=mixed,logits restored=bit_exact", .{token});
    }
}

/// Perturb just the first 128x128 down tile of the highest-ranked expert on a disposable device copy.
fn planted(b: *B, m: *M, layer: *G.MtpLayer, probe: *const Probe, input: []const u16, token: u32, out: []u16) !void {
    const source = layer.down_scale;
    const shadow = try b.allocate(source.len);
    defer {
        b.drain() catch @panic("MTP control drain failed");
        b.release(shadow);
    }
    const offset = probe.expert * (hidden / 128) * (512 / 128) * @sizeOf(f32);
    var original: f32 = undefined;
    try b.read(source, offset, std.mem.asBytes(&original));
    const changed = original * 4096;
    try check.expect(original > 0 and std.math.isFinite(changed), "invalid down scale {e}", .{original});
    try b.copy(shadow, 0, source, 0, source.len);
    try b.write(shadow, offset, std.mem.asBytes(&changed));
    var observed: f32 = undefined;
    try b.read(shadow, offset, std.mem.asBytes(&observed));
    try check.expect(observed == changed, "down scale mutation failed", .{});
    std.debug.print("QWEN4_MTP planted expert={d} down_scale[0,0]={e}->{e}\n", .{ probe.expert, original, changed });
    try control.replay(&layer.view, shadow.ptr, m, input, token, out);
    try check.expect(probe.calls == 3, "missing planted MTP probe", .{});
}
