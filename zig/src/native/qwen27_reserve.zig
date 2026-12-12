//! What a Qwen3.8-27B-class start reserves beside its weights: `serve` charges it, and `info` prints it unloaded.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const memory = q.prompt_memory;
const Config = q.config.Config;

/// The rows the deferred load gives the frame before startup widens it.
pub const loaded_rows: u32 = 128;

const env: @import("sys").environment.Process = .{};

/// A development cap on the working set startup counts.
pub fn cap() ?[]const u8 {
    return env.get("TF_QWEN27_WORKING_SET_BYTES");
}

/// The prompt fit startup charges: `current_rows` is the frame the model holds, `left` the room beside it.
pub fn fit(c: Config, capacity: u32, window: u32, streams: u32, units: bool, ring: usize, planes: usize, current_rows: u32, left: usize) memory.Fit {
    return .{ .config = c, .context = capacity + window, .slots = @max(streams, 1), .shared = units, .ring = ring, .planes = planes, .current_rows = current_rows, .left = left };
}

fn rowsValue() ?[]const u8 {
    return env.get("TF_PROMPT_ROWS");
}

/// The prompt rows asked for: a valid TF_PROMPT_ROWS, else the chip's default.
pub fn requested(generation: u32, moe: bool) u32 {
    return q.prompt_rows.requested(generation, moe, rowsValue());
}

/// The prompt rows asked for on `c`: a valid TF_PROMPT_ROWS, else the chip and family default.
pub fn requestedFor(generation: u32, c: Config) u32 {
    return q.prompt_rows.requestedModel(generation, c.moe(), c.looped, rowsValue());
}

/// The prompt rows startup takes: the request when it fits (always when named), never under the window.
pub fn rows(f: memory.Fit, generation: u32, window: u32) !u32 {
    const geometry = try q.attention_plan.Geometry.fromConfig(f.config, f.shared);
    const wanted = if (f.config.looped) requestedFor(generation, f.config) else q.prompt_rows.frameRequested(generation, f.config.moe(), rowsValue(), geometry);
    return @max(window, try f.choose(wanted, q.prompt_rows.override(rowsValue()) != null));
}

pub const Budget = struct {
    context: u32,
    streams: u32,
    rows: u32,
    /// The streams that fit beside the weights and the margin; 0 when not one does.
    slots: u32,
    /// Weights, the widened frame, and the charged streams' KV, state and prompt scratch.
    total: usize,
    working_set: usize,
};

/// A tied head's repack, which the checkpoint's file bytes do not include.
fn tiedHeadBytes(a: std.mem.Allocator, text: []const u8, c: Config) !usize {
    if (!c.tied_head) return 0;
    var formats = try q.affine.Formats.init(a, text);
    defer formats.deinit();
    const s = (try formats.resolve("model.embed_tokens")) orelse return error.MissingAffineFormat;
    return q.tied_head.bytes(c.vocab, c.hidden, s.bits, s.group_size);
}

/// What every charge of one start reads once: the served config and this Mac's window, units, frame and room.
pub const Start = struct { c: Config, window: u32, shared: bool, generation: u32, current: u32, held: usize, left: usize, working_set: usize };

/// The start for `dir` on this Mac, refusing a `context` past the config first; `weights` stand in for the model.
pub fn start(a: std.mem.Allocator, io: std.Io, dir: []const u8, weights: u64, context: u32) !Start {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20));
    var problem: q.config.Problem = .{};
    const c = try q.model.parseServed(a, text, null, &problem);
    if (context == 0 or context > c.max_position) return error.ContextFull;
    const dev = try mtl.Device.init();
    defer dev.deinit();
    const units = dev.tensorUnits();
    const window = try @import("qwen27_lanes.zig").windowRows(units);
    const shared = try q.simd_attention.sharedPrefix(units);
    const geometry = try q.attention_plan.Geometry.fromConfig(c, shared);
    const current = @max(loaded_rows, q.model.promptRows(c, 0, geometry));
    const held = @as(usize, @intCast(weights)) + try tiedHeadBytes(a, text, c) + memory.frameBytes(c, current);
    return .{ .c = c, .window = window, .shared = shared, .generation = dev.generation(), .current = current, .held = held, .left = try memory.room(dev.maxWorkingSet(), held, cap()), .working_set = try memory.workingSet(dev.maxWorkingSet(), cap()) };
}

/// Startup's charge at `context` and `streams` on `s`: the widened frame and the streams' KV, state and scratch.
pub fn charge(s: Start, context: u32, streams: u32, fixed: bool) !Budget {
    if (context == 0 or context > s.c.max_position) return error.ContextFull;
    const f = fit(s.c, context, s.window, streams, s.shared, 0, q.taps.layers.len, s.current, s.left);
    const r = try rows(f, s.generation, s.window);
    const slots = f.streams(r, fixed) catch |err| if (err == error.TooManyStreams) 0 else return err;
    return .{ .context = context, .streams = streams, .rows = r, .slots = slots, .total = s.held + try f.cost(r, if (slots == 0) streams else slots), .working_set = s.working_set };
}

/// Startup's charge for `dir` on this Mac, no drafter or images; `weights` bytes stand in for the loaded model.
pub fn budget(a: std.mem.Allocator, io: std.Io, dir: []const u8, weights: u64, context: u32, streams: u32, fixed: bool) !Budget {
    return charge(try start(a, io, dir, weights, context), context, streams, fixed);
}
