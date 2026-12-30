//! What a Qwen3.8-27B-class start reserves beside its weights: `serve` charges it, and `info` prints it unloaded.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const memory = q.prompt_memory;
const sc = q.start_charge;
const Config = q.config.Config;

/// The rows the deferred load gives the frame before startup widens it.
pub const loaded_rows: u32 = 128;

const env: @import("sys").environment.Process = .{};

/// A development cap on the working set startup counts.
pub fn cap() ?[]const u8 {
    return env.get("TF_QWEN27_WORKING_SET_BYTES");
}

pub const fit = sc.fit;

/// TF_Q27_STACK_ROWS and TF_Q27_FIVE_BYTES as this start reads them; `units`: the Mac's tensor units.
pub fn scratch(units: bool, staged: usize) !sc.Scratch {
    return sc.Scratch.of(units, env.get("TF_Q27_STACK_ROWS"), env.get("TF_Q27_FIVE_BYTES"), staged);
}

/// The loaded model's staged columns from its config alone; one without MLX widths (EXLR8) stages none.
fn stagedColumns(a: std.mem.Allocator, text: []const u8, c: Config, units: bool) !usize {
    var ws = q.widths.Widths.resolveModel(a, text, c) catch |err| return if (err == error.OutOfMemory) err else 0;
    defer ws.deinit();
    return ws.staged(c, units);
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
    return sc.rows(f, generation, window, rowsValue());
}

pub const Budget = sc.Budget;

/// A tied head's repack, which the checkpoint's file bytes do not include.
fn tiedHeadBytes(a: std.mem.Allocator, text: []const u8, c: Config) !usize {
    if (!c.tied_head) return 0;
    var formats = try q.affine.Formats.init(a, text);
    defer formats.deinit();
    const s = (try formats.resolve("model.embed_tokens")) orelse return error.MissingAffineFormat;
    return q.tied_head.bytes(c.vocab, c.hidden, s.bits, s.group_size);
}

pub const Start = sc.Start;

/// The start for `dir` on this Mac, refusing a `context` past the config first; `weights` stand in for the model.
pub fn start(a: std.mem.Allocator, io: std.Io, dir: []const u8, weights: u64, context: u32) !Start {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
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
    return .{ .c = c, .window = window, .shared = shared, .generation = dev.generation(), .current = current, .held = held, .left = try memory.room(dev.maxWorkingSet(), held, cap()), .working_set = try memory.workingSet(dev.maxWorkingSet(), cap()), .scratch = try scratch(units, try stagedColumns(a, text, c, units)) };
}

/// Startup's charge at `context` and `streams` on `s`: the widened frame and the streams' KV, state and scratch.
pub fn charge(s: Start, context: u32, streams: u32, fixed: bool) !Budget {
    return sc.charge(s, context, streams, fixed, q.taps.layers.len, rowsValue());
}

/// Startup's charge for `dir` on this Mac, no drafter or images; `weights` bytes stand in for the loaded model.
pub fn budget(a: std.mem.Allocator, io: std.Io, dir: []const u8, weights: u64, context: u32, streams: u32, fixed: bool) !Budget {
    return charge(try start(a, io, dir, weights, context), context, streams, fixed);
}
