//! Qwen4 text generation for the mlx_tf executable on the native Metal engine, so its greedy tokens are native's.
const std = @import("std");
const M = @import("metal");
const cfg = @import("src/families/qwen4/config.zig");
const G = @import("src/families/qwen4/metal_gpu.zig").Gpu(M);
const B = G.Storage;
const E = @import("src/families/qwen4/engine.zig").Engine(G);
const D = @import("src/families/qwen4/metal_draw.zig").Drawer(M, @import("lanes"), B);
const CacheMod = @import("qwen4_standalone_cache.zig");
const PrefixCache = CacheMod.Cache(E);
pub const Text = @import("vulkan_qwen4_text.zig").Text;
pub const Problem = cfg.Problem;
pub const matches = @import("mlx_qwen4_match.zig").matches;

/// Native Metal serving's prompt-pass window and driver reserve (qwen4/native_host.zig, platform/memory_policy.zig).
const window = 16;
const reserve = @import("sys").memory_policy.margin;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};

pub const Options = struct { context: usize, budget: ?u64 = null, enable_prefix_cache: bool = true };
pub const Stats = struct { generated: u32 = 0, cached_tokens: u32 = 0, prefill_ms: f64 = 0, decode_ms: f64 = 0 };

/// One Metal device, queue and native engine with one lane; the HTTP listener serializes requests onto it.
pub const Session = struct {
    a: std.mem.Allocator,
    io: std.Io,
    capacity: usize,
    commands: M.CommandSession,
    storage: B,
    engine: *E,
    drawer: D,
    prefix_cache: PrefixCache,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, opts: Options, p: *Problem) !*Session {
        if (opts.context == 0) return error.Qwen4MetalPromptLength;
        const s = try a.create(Session);
        errdefer a.destroy(s);
        s.a = a;
        s.io = io;
        s.capacity = opts.context;
        const device = try M.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        s.commands = M.CommandSession.init(a, queue);
        errdefer s.commands.deinit() catch {};
        s.storage = .{ .device = device, .queue = queue, .commands = &s.commands };
        const vocab = try vocabOf(a, io, dir, p);
        const ceiling = device.maxWorkingSet();
        if (ceiling == 0) return error.Qwen4MemoryBudget;
        const room = @min(opts.budget orelse ceiling, ceiling -| device.allocated() -| reserve);
        const draw = try D.bytes(vocab, window, 1);
        if (draw > room) return error.Qwen4PathDoesNotFit;
        s.engine = try E.open(a, io, dir, &s.storage, .{ .capacity = opts.context, .window = window, .budget = room - draw }, p, Loader{});
        errdefer s.engine.close() catch s.engine.fail();
        s.drawer = try D.load(a, &s.storage, s.engine.c.vocab, s.engine.plan.rows, 1);
        const remaining = (room - draw) -| s.engine.plan.device;
        s.prefix_cache = PrefixCache.init(a, CacheMod.budgetFor(remaining, opts.enable_prefix_cache));
        return s;
    }

    pub fn close(s: *Session) void {
        s.prefix_cache.deinit();
        // Keep every Metal object alive if draining fails, as the native lane host does.
        s.drawer.close() catch |err| return std.log.err("Metal Qwen4 close: {s}", .{@errorName(err)});
        s.engine.close() catch |err| return std.log.err("Metal Qwen4 close: {s}", .{@errorName(err)});
        s.commands.deinit() catch |err| return std.log.err("Metal Qwen4 close: {s}", .{@errorName(err)});
        s.storage.queue.deinit();
        s.storage.device.deinit();
        s.a.destroy(s);
    }

    pub fn name(s: *const Session) []const u8 {
        return std.mem.span(s.storage.device.name());
    }

    pub fn healthy(s: *const Session) bool {
        return s.engine.healthy();
    }

    fn elapsed(s: *Session, from: std.Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(from.durationTo(std.Io.Clock.awake.now(s.io)).toNanoseconds())) / 1e6;
    }

    /// The drawer's output word for the lane (qwen4/lanes_adapter.zig outputOffset for lane 0).
    fn offset(s: *const Session) usize {
        return s.drawer.rows * 4;
    }

    /// The first pick draws the prompt's saved last logits row, as the native lane host's `first` does.
    fn first(s: *Session, slot: *E.Slot) !void {
        try s.engine.gpu.begin();
        errdefer {
            s.engine.fail();
            s.engine.gpu.discard();
        }
        try s.engine.scratch.rewind(0);
        const x = try s.engine.scratch.take(1, s.engine.c.vocab, .bf16);
        try s.engine.backend.copy(x.buffer, x.offset, slot.last, 0, try x.bytes());
        try s.drawer.draw(x, s.offset(), &.{@as(u64, slot.state.pos)}, null, &.{});
        try s.engine.gpu.submit();
    }

    /// Later picks draw inside the forward that fed the previous pick, as the native lane host's `queue` does.
    fn next(s: *Session, slot: *E.Slot, token: u32, p: *Problem) !u32 {
        const Draw = struct {
            s: *Session,
            position: u64,
            pub fn encode(d: @This(), _: *G, x: E.Tensor, _: []const E.Segment) !void {
                try d.s.drawer.draw(x, d.s.offset(), &.{d.position}, null, &.{});
            }
        };
        try s.engine.forward(&.{.{ .state = &slot.state, .tokens = &.{token} }}, Draw{ .s = s, .position = slot.state.pos + 1 }, p);
        try s.engine.keep(slot, 1);
        return s.read();
    }

    fn read(s: *Session) !u32 {
        var out: [1]u32 = undefined;
        try s.drawer.read(s.offset(), &out);
        return out[0];
    }

    pub fn generate(s: *Session, tokens: []const u32, max_tokens: usize, p: *Problem, downstream: anytype) !Stats {
        if (tokens.len == 0 or tokens.len >= s.capacity) return error.Qwen4MetalPromptLength;
        if (max_tokens == 0) return .{};
        const engine = s.engine;
        const start = std.Io.Clock.awake.now(s.io);
        const slot = try engine.lease();
        defer engine.release(slot) catch engine.fail();
        const restored = try s.prefix_cache.restore(engine, slot, tokens);
        var used: usize = restored.matched;
        while (used < tokens.len) {
            const n = @min(window, tokens.len - used);
            try engine.forward(&.{.{ .state = &slot.state, .tokens = tokens[used..][0..n] }}, E.NoDraw{}, p);
            try engine.keep(slot, n);
            engine.backend.drain() catch |err| {
                engine.fail();
                return err;
            };
            used += n;
        }
        if (restored.matched < tokens.len) s.prefix_cache.save(engine, slot, true);
        var result: Stats = .{ .cached_tokens = @intCast(restored.matched), .prefill_ms = s.elapsed(start) };
        const decode = std.Io.Clock.awake.now(s.io);
        const limit = @min(max_tokens, s.capacity - used);
        try s.first(slot);
        var id = try s.read();
        for (0..limit) |i| {
            if (std.mem.indexOfScalar(u32, engine.c.eos[0..engine.c.eos_count], id) != null or !try downstream.token(id)) break;
            result.generated += 1;
            if (i + 1 == limit) break;
            id = try s.next(slot, id, p);
        }
        if (result.generated > 0) s.prefix_cache.save(engine, slot, false);
        result.decode_ms = s.elapsed(decode);
        return result;
    }
};

fn vocabOf(a: std.mem.Allocator, io: std.Io, dir: []const u8, p: *Problem) !usize {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(text);
    var c = try cfg.parse(a, text, p);
    defer c.deinit();
    return c.vocab;
}

pub fn generate(a: std.mem.Allocator, io: std.Io, dir: []const u8, tokens: []const u32, opts: Options, max_tokens: usize, p: *Problem, downstream: anytype) !void {
    if (tokens.len == 0 or tokens.len >= opts.context or max_tokens == 0) return error.Qwen4MetalPromptLength;
    const s = try Session.open(a, io, dir, opts, p);
    defer s.close();
    _ = try s.generate(tokens, max_tokens, p, downstream);
}
