//! Startup's prompt charge from values a start reads once: `serve` and its fit quote build the same Fit from them.
const std = @import("std");
const memory = @import("prompt_memory.zig");
const prompt_rows = @import("prompt_rows.zig");
const Geometry = @import("attention_plan.zig").Geometry;
const Config = @import("config.zig").Config;

/// The prompt-stage switches startup charges: mixed-stack rows, and byte codes where tensor units run them.
pub const Scratch = struct {
    stack_rows: bool = false,
    five_bytes: bool = false,

    /// Both switches as startup reads them: strict 0 or 1, with TF_Q27_FIVE_BYTES read only on tensor units.
    pub fn of(units: bool, stack: ?[]const u8, five: ?[]const u8) !Scratch {
        const environment = @import("sys").environment;
        return .{
            .stack_rows = try environment.value(bool, "TF_Q27_STACK_ROWS", stack, false),
            .five_bytes = units and try environment.value(bool, "TF_Q27_FIVE_BYTES", five, false),
        };
    }
};

/// The prompt fit startup charges: `current_rows` is the frame the model holds, `left` the room beside it.
pub fn fit(c: Config, capacity: u32, window: u32, streams: u32, units: bool, ring: usize, planes: usize, current_rows: u32, left: usize, scratch: Scratch) memory.Fit {
    return .{ .config = c, .context = capacity + window, .slots = @max(streams, 1), .shared = units, .ring = ring, .planes = planes, .current_rows = current_rows, .left = left, .stack_rows = scratch.stack_rows, .five_bytes = scratch.five_bytes };
}

/// Startup's prompt rows for TF_PROMPT_ROWS `value`: the request if it fits (always when named), at least the window.
pub fn rows(f: memory.Fit, generation: u32, window: u32, value: ?[]const u8) !u32 {
    const geometry = try Geometry.fromConfig(f.config, f.shared);
    const wanted = if (f.config.exl3 and f.config.moe() and generation >= 17)
        prompt_rows.override(value) orelse 2048
    else if (f.config.looped)
        prompt_rows.requestedModel(generation, f.config.moe(), f.config.looped, value)
    else
        prompt_rows.frameRequested(generation, f.config.moe(), value, geometry);
    return @max(window, try f.choose(wanted, prompt_rows.override(value) != null));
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

/// What each charge of one start reads once: the served config, the Mac's window, units, frame, room and switches.
pub const Start = struct { c: Config, window: u32, shared: bool, generation: u32, current: u32, held: usize, left: usize, working_set: usize, scratch: Scratch };

/// Startup's charge at `context` and `streams` on `s`: the widened frame and the streams' KV, state and scratch.
pub fn charge(s: Start, context: u32, streams: u32, fixed: bool, planes: usize, value: ?[]const u8) !Budget {
    if (context == 0 or context > s.c.max_position) return error.ContextFull;
    const f = fit(s.c, context, s.window, streams, s.shared, 0, planes, s.current, s.left, s.scratch);
    const r = try rows(f, s.generation, s.window, value);
    const slots = f.streams(r, fixed) catch |err| if (err == error.TooManyStreams) 0 else return err;
    return .{ .context = context, .streams = streams, .rows = r, .slots = slots, .total = s.held + try f.cost(r, if (slots == 0) streams else slots), .working_set = s.working_set };
}
