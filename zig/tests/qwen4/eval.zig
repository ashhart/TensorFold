//! Qwen4 / Qwen4-MoE Metal evaluator: logits dump, prefill/decode bench, and FITQ 2.0 live GPU selftest.
const std = @import("std");
const M = @import("metal");
const tf = @import("tensorfold");
const F = @import("qwen4").family;
const selftest_kernels = @import("eval_fitq2_selftest.zig");
const selftest_synth = @import("eval_fitq2_synth.zig");

pub const G = F.metal_gpu.Gpu(M);
pub const B = G.Storage;
pub const E = F.engine.Engine(G);
pub const D = F.metal_draw.Drawer(M, tf.lanes, B);

const usage = "usage:\n  tf-qwen4-eval logits MODEL TOKENS_JSON OUT_BIN\n  tf-qwen4-eval bench MODEL TOKENS_JSON DECODE_STEPS\n  tf-qwen4-eval selftest\n";

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        var g = try G.load(a, b, c, p, .hf);
        if (std.c.getenv("TF_QWEN4_Q8_BACKBONE")) |raw| {
            if (std.mem.eql(u8, std.mem.span(raw), "1")) g.enableQ8(a);
        }
        if (std.c.getenv("TF_QWEN4_PROFILE")) |raw| {
            const span = std.mem.span(raw);
            if (std.mem.eql(u8, span, "prefill")) g.profile = .{ .every = 1 } else if (std.fmt.parseInt(u64, span, 10)) |n| {
                if (F.profile.every(n)) |every| g.profile = .{ .every = every };
            } else |_| {}
        }
        return g;
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn bf16Argmax(bytes: []const u8, vocab: usize) u32 {
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (0..vocab) |i| {
        const v: f32 = @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn readTokens(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const arr = switch (parsed.value) {
        .array => |v| v.items,
        .object => |o| if (o.get("tokens")) |t| t.array.items else if (o.get("ids")) |t| t.array.items else return error.InvalidTokensJson,
        else => return error.InvalidTokensJson,
    };
    const out = try a.alloc(u32, arr.len);
    for (arr, 0..) |v, i| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidTokensJson;
        out[i] = @intCast(v.integer);
    }
    return out;
}

pub const Session = struct {
    pub const E_NoDraw = E.NoDraw{};
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    storage: B,
    engine: *E,

    pub fn init(a: std.mem.Allocator, io: std.Io, dir: []const u8, capacity: usize, window: usize) !*Session {
        return initOpts(a, io, dir, capacity, window, 0, 1);
    }

    pub fn initOpts(a: std.mem.Allocator, io: std.Io, dir: []const u8, capacity: usize, window: usize, prefill_window: usize, streams: usize) !*Session {
        const s = try a.create(Session);
        errdefer a.destroy(s);
        s.device = try M.Device.init();
        errdefer s.device.deinit();
        const want_nax = if (std.c.getenv("TF_QWEN4_NAX_KERNELS")) |raw| std.mem.eql(u8, std.mem.span(raw), "1") else false;
        const want_m4 = if (std.c.getenv("TF_METAL4")) |raw| std.mem.eql(u8, std.mem.span(raw), "1") else (want_nax or s.device.tensorUnits());
        s.queue = if (want_m4) (s.device.queue4() catch try s.device.queue()) else try s.device.queue();
        errdefer s.queue.deinit();
        s.commands = M.CommandSession.init(a, s.queue);
        errdefer s.commands.deinit() catch {};
        s.storage = .{ .device = s.device, .queue = s.queue, .commands = &s.commands };
        if (want_nax) s.storage.enableNaxKernels();
        const ceiling = s.device.maxWorkingSet();
        const budget = if (ceiling > 0) ceiling -| s.device.allocated() else std.math.maxInt(u64);
        var p: F.Problem = .{};
        s.engine = E.open(a, io, dir, &s.storage, .{
            .capacity = capacity,
            .window = window,
            .prefill_window = prefill_window,
            .streams = streams,
            .budget = budget,
        }, &p, Loader{}) catch |err| {
            std.debug.print("qwen4 open failed ({s}): {s}\n", .{ p.name(), @errorName(err) });
            return err;
        };
        return s;
    }

    pub fn deinit(s: *Session, a: std.mem.Allocator) void {
        s.engine.close() catch {};
        s.commands.deinit() catch {};
        s.queue.deinit();
        s.device.deinit();
        a.destroy(s);
    }
};

const CaptureAll = struct {
    dst: M.Buffer,
    vocab: usize,
    pub fn encode(c: @This(), gpu: *G, logits: E.Tensor, _: []const E.Segment) !void {
        try gpu.backend.copy(c.dst, 0, logits.buffer, logits.offset, logits.rows * c.vocab * 2);
    }
};

fn runLogits(a: std.mem.Allocator, io: std.Io, dir: []const u8, tok_path: []const u8, out_path: []const u8) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const tokens = try readTokens(a, io, tok_path);
    defer a.free(tokens);
    if (tokens.len == 0) return error.EmptyTokens;
    const window: usize = 16;
    const s = try Session.init(a, io, dir, @max(tokens.len + 16, 64), window);
    defer s.deinit(a);
    const vocab = s.engine.c.vocab;
    const slot = try s.engine.lease();
    defer s.engine.release(slot) catch {};
    const cap_buf = try s.storage.allocate(window * vocab * 2);
    defer s.storage.release(cap_buf);
    const all_bytes = try a.alloc(u8, tokens.len * vocab * 2);
    defer a.free(all_bytes);
    var p: F.Problem = .{};
    const t0 = nowNs();
    var pos: usize = 0;
    while (pos < tokens.len) {
        const n = @min(window, tokens.len - pos);
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = tokens[pos .. pos + n] }}, CaptureAll{ .dst = cap_buf, .vocab = vocab }, &p);
        try s.storage.drain();
        @memcpy(all_bytes[pos * vocab * 2 ..][0 .. n * vocab * 2], cap_buf.contents()[0 .. n * vocab * 2]);
        try s.engine.keep(slot, n);
        pos += n;
    }
    const elapsed_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = all_bytes });
    std.debug.print("logits: rows={d} vocab={d} bytes={d} time={d:.1}ms ({d:.2} tok/s) -> {s}\n", .{
        tokens.len, vocab, all_bytes.len, elapsed_ms, @as(f64, @floatFromInt(tokens.len)) * 1e3 / @max(elapsed_ms, 1e-6), out_path,
    });
}

fn runBench(a: std.mem.Allocator, io: std.Io, dir: []const u8, tok_path: []const u8, steps: usize) !void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const tokens = try readTokens(a, io, tok_path);
    defer a.free(tokens);
    if (tokens.len == 0) return error.EmptyTokens;
    const window: usize = 16;
    const prefill_window: usize = blk: {
        if (std.c.getenv("TF_QWEN4_PREFILL_ROWS")) |raw| {
            if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
                if (v >= 1 and v <= 8192) break :blk v;
            } else |_| {}
        }
        if (std.c.getenv("TF_QWEN4_NAX_KERNELS")) |raw| {
            if (std.mem.eql(u8, std.mem.span(raw), "1")) break :blk 2048;
        }
        break :blk 128;
    };
    const s = try Session.initOpts(a, io, dir, @max(tokens.len + steps + 16, 64), window, prefill_window, 1);
    defer s.deinit(a);
    const c = &s.engine.c;
    const gib = @as(f64, @floatFromInt(s.engine.plan.weights)) / @as(f64, 1 << 30);
    std.debug.print("model: moe={} layers={d} hidden={d} experts={d} topk={d} quant={s} weights={d:.2} GiB prefill_chunk={d}\n", .{
        c.experts > 0, c.layers, c.hidden, c.experts, c.top_k, @tagName(c.quant.mode), gib, prefill_window,
    });
    const slot = try s.engine.lease();
    defer s.engine.release(slot) catch {};
    var drawer = try D.load(a, &s.storage, c.vocab, window, 1);
    defer drawer.close() catch {};
    var p: F.Problem = .{};

    const t_pre0 = nowNs();
    var pos: usize = 0;
    while (pos < tokens.len) {
        const n = @min(prefill_window, tokens.len - pos);
        try s.engine.forwardRowsPrefill(&.{.{ .state = &slot.state, .tokens = tokens[pos .. pos + n] }}, if (pos + n == tokens.len) .last else .none, true, false, E.NoDraw{}, &p);
        try s.engine.keep(slot, n);
        pos += n;
    }
    try s.storage.drain();
    const pre_ms = @as(f64, @floatFromInt(nowNs() - t_pre0)) / 1e6;
    var next_tok = bf16Argmax(slot.last.contents()[0 .. c.vocab * 2], c.vocab);

    const gen = try a.alloc(u32, steps);
    defer a.free(gen);
    const t_dec0 = nowNs();
    const GreedyDraw = struct {
        d: *D,
        pub fn encode(gd: @This(), _: *G, logits: E.Tensor, _: []const E.Segment) !void {
            const pos_arr = [_]u64{1};
            try gd.d.draw(logits, 0, &pos_arr, null, &.{});
        }
    };
    for (0..steps) |step| {
        gen[step] = next_tok;
        const tok_slice = [_]u32{next_tok};
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = &tok_slice }}, GreedyDraw{ .d = &drawer }, &p);
        try s.storage.drain();
        var picked = [_]u32{0};
        try drawer.read(0, &picked);
        next_tok = picked[0];
        try s.engine.keep(slot, 1);
    }
    const dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;
    if (s.engine.gpu.profile) |*q| q.report();
    std.debug.print("prefill: {d} tokens in {d:.2} ms ({d:.2} tok/s)\n", .{
        tokens.len, pre_ms, @as(f64, @floatFromInt(tokens.len)) * 1e3 / @max(pre_ms, 1e-6),
    });
    std.debug.print("decode:  {d} tokens in {d:.2} ms ({d:.2} tok/s)\n", .{
        steps, dec_ms, @as(f64, @floatFromInt(steps)) * 1e3 / @max(dec_ms, 1e-6),
    });
    const ids_str = try tf.ids_json.write(a, gen);
    defer a.free(ids_str);
    std.debug.print("tokens:  {s}\n", .{ids_str});
}

fn failUsage(err: anyerror) anyerror {
    std.debug.print("{s}", .{usage});
    return err;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return failUsage(error.InvalidArgs);
    if (std.mem.eql(u8, args[1], "selftest")) {
        try selftest_kernels.runAll(init.gpa);
        try selftest_synth.verifyFitq2Qwen4Moe(init.gpa, init.io, Session);
        std.debug.print("ALL FITQ 2.0 + QWEN4-MOE METAL GPU SELFTESTS PASSED!\n", .{});
        return;
    }
    if (std.mem.eql(u8, args[1], "logits")) {
        if (args.len != 5) return failUsage(error.InvalidArgs);
        return runLogits(init.gpa, init.io, args[2], args[3], args[4]);
    }
    if (std.mem.eql(u8, args[1], "bench")) {
        if (args.len != 5) return failUsage(error.InvalidArgs);
        return runBench(init.gpa, init.io, args[2], args[3], try std.fmt.parseInt(usize, args[4], 10));
    }
    return failUsage(error.UnknownMode);
}
