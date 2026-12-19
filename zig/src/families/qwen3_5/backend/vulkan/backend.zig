// Vulkan Qwen3.5-2B backend owns one stream and sequence; greedy decode has no rewind, so reset clears state.
const std = @import("std");
const lanes = @import("lanes");
const engine_mod = @import("engine.zig");
const pinned = @import("../../config.zig");

const Engine = engine_mod.Engine;
const be = lanes.backend;

// Each prompt pass uses chunks of at most 64 rows: the served step is the engine's own chunk.
pub const max_prompt_rows: usize = engine_mod.max_prefill_rows;

/// The SDPA arm's visible-key limit, the state's capacity ceiling (state.zig).
pub const max_capacity = @import("state.zig").max_capacity;

// A prompt accepts at most max_capacity real token ids; reply decodes are admitted separately.
pub fn validPrompt(ids: []const u32) bool {
    if (ids.len == 0 or ids.len > max_capacity) return false;
    for (ids) |id| if (id >= pinned.vocab) return false;
    return true;
}

/// A stream's request must decode greedily; the host's `greedy_only` gate refuses the rest first.
fn samplingRefused(s: *const lanes.Stream) bool {
    const sampling = s.sampling orelse return false;
    return sampling.temperature > 0;
}

pub const Vulkan = struct {
    gpa: std.mem.Allocator,
    engine: *Engine,
    owner: ?*lanes.Stream = null, // the one active stream; the engine holds a single sequence

    pub fn init(gpa: std.mem.Allocator, engine: *Engine) !*Vulkan {
        const out = try gpa.create(Vulkan);
        errdefer gpa.destroy(out);
        out.* = .{ .gpa = gpa, .engine = engine };
        return out;
    }

    // The engine (device, weights, sequence) outlives this backend; its owner deinits it once quiescent.
    pub fn deinit(self: *Vulkan) void {
        self.gpa.destroy(self);
    }

    pub fn facts(self: *const Vulkan) lanes.Model {
        _ = self;
        return .{
            .exact_width = 1, // serial one-row exactness
            .copy_drafts = false,
            .gpu_tokens = false, // no pipelined rounds
            .mtp = false,
            .speculate = false, // no draft head
            .speculate_early = false,
            .drafts = 0,
            .hidden_rows = false, // no multi-stream shared forwards
            .streams_exact = true,
            .max_streams = 1,
            .batch_rows = 1,
            .head_trees = false,
            .draft_probabilities = false,
        };
    }

    pub fn backend(self: *Vulkan) be.Backend {
        return .{ .ptr = self, .vtable = &.{
            .prefill = prefillFn,
            .prefill_step = prefillStepFn,
            .cancel_prefill = cancelPrefillFn,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseFn,
            .reports_fill = true,
        } };
    }

    fn cast(ptr: *anyopaque) *Vulkan {
        return @ptrCast(@alignCast(ptr));
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        if (self.owner != null) return error.QwenStreamBusy;
        if (samplingRefused(stream)) return error.UnsupportedQwenSampling;
        const ids = stream.prompt();
        if (!validPrompt(ids)) return error.InvalidQwenPrompt;
        // steps floor 1: a prompt-only warm pass (max_new 0) still reads one row past the prompt
        try engine_mod.planFor(self.engine.capacity(), 0, ids.len, @max(stream.max_new, 1));
        try self.engine.reset(); // a new prompt starts from a really zeroed state (also clears a poisoned one)
        try self.engine.prefill(ids); // the same canonical 64-row schedule the stepped path runs
        stream.fill_at.store(@intCast(ids.len), .monotonic);
        self.owner = stream;
    }

    // Each 64-row call checks ids and capacity before reset; visible() tracks progress.
    fn prefillStepFn(ptr: *anyopaque, stream: *lanes.Stream, max_rows: u32) !bool {
        const self = cast(ptr);
        if (self.owner) |o| {
            if (o != stream) return error.QwenStreamBusy;
        } else {
            if (samplingRefused(stream)) return error.UnsupportedQwenSampling;
            const ids = stream.prompt();
            if (!validPrompt(ids)) return error.InvalidQwenPrompt;
            // steps floor 1: same footprint as the whole-pass admission (a prompt-only request reads one row past)
            try engine_mod.planFor(self.engine.capacity(), 0, ids.len, @max(stream.max_new, 1));
            try self.engine.reset(); // full request admitted: now the real zeroing
            self.owner = stream;
        }
        const ids = stream.prompt();
        const done: usize = @intCast(self.engine.visible());
        if (done >= ids.len) return true;
        var end = engine_mod.chunkEnd(done, ids.len);
        if (max_rows > 0) end = @min(end, done + @as(usize, max_rows)); // 0: uncapped, per the lanes contract
        try self.engine.prefillStep(ids[done..end], end == ids.len);
        const filled = self.engine.visible();
        stream.fill_at.store(@intCast(filled), .monotonic);
        return filled == ids.len;
    }

    // Cancellation cannot keep a partial prefix; reset clears state and ownership, so later release is a no-op.
    fn cancelPrefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        const self = cast(ptr);
        if (self.owner != stream) return error.UnknownQwenStream;
        self.owner = null;
        try self.engine.reset();
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        if (self.owner != stream) return error.UnknownQwenStream;
        if (position != self.engine.visible()) return error.InvalidQwenPosition;
        if (samplingRefused(stream)) return error.UnsupportedQwenSampling;
        return try self.engine.draw();
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, feed: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        if (self.owner != stream) return error.UnknownQwenStream;
        if (position != self.engine.visible() + 1) return error.InvalidQwenPosition;
        const token: u32 = switch (feed) {
            .value => |v| v,
            .handle => |h| std.math.cast(u32, h) orelse return error.InvalidQwenToken,
        };
        if (token >= pinned.vocab) return error.InvalidQwenToken;
        try self.engine.decode(token);
        return try self.engine.draw();
    }

    fn readFn(_: *anyopaque, handle: u64) !u32 {
        if (handle >= pinned.vocab) return error.InvalidQwenToken;
        return @intCast(handle);
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        if (windows.len != 1 or out.len != 1) return error.UnsupportedQwenWindow;
        const w = windows[0];
        const o = &out[0];
        if (w.parents != null or w.held != 0 or w.tokens.len != 0 or w.masks.len != 0 or w.early) return error.UnsupportedQwenWindow;
        if (w.rows() != 1) return error.UnsupportedQwenWindow;
        if (o.sampled.len != 1 or o.drafts.len != 0) return error.InvalidQwenOutputs;
        if (self.owner != w.stream) return error.UnknownQwenStream;
        if (w.positions.len != 1 or w.positions[0] != self.engine.visible() + 1) return error.InvalidQwenPosition;
        if (samplingRefused(w.stream)) return error.UnsupportedQwenSampling;
        try self.engine.decode(w.pending);
        o.sampled[0] = try self.engine.draw();
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        if (windows.len != 1 or paths.len != 1) return error.UnsupportedQwenWindow;
        const w = windows[0];
        if (self.owner != w.stream) return error.UnknownQwenStream;
        if (w.parents != null or w.held != 0) return error.UnsupportedQwenWindow;
        // The state is append-only: the one committed row is already in, and no rewind exists.
        if (paths[0].len != 1) return error.UnsupportedQwenRewind;
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.QwenCheckpointHasNoDraftHead;
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        if (self.owner == stream) {
            self.owner = null;
            self.engine.reset() catch |err|
                std.log.err("qwen3.5 vulkan: the release reset failed ({s}); the next prompt resets again", .{@errorName(err)});
        }
    }
};

test "facts pin the serial one-row greedy engine" {
    const v: Vulkan = .{ .gpa = undefined, .engine = undefined };
    var cfg = try lanes.Config.init(std.testing.allocator, v.facts(), 1, 0);
    defer cfg.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 1), cfg.family_width);
    try std.testing.expectEqual(@as(u32, 0), cfg.max_copy);
    try std.testing.expectEqual(@as(u32, 0), cfg.most_drafts);
    try std.testing.expectEqual(@as(u32, 1), cfg.batch_streams);
    try std.testing.expect(!cfg.family_streams);
    try std.testing.expect(!cfg.pipelined);
}

test "prompt validation bounds: whole requests to the ceiling, never past, real ids only" {
    try std.testing.expect(!validPrompt(&.{}));
    try std.testing.expect(validPrompt(&.{1}));
    try std.testing.expect(!validPrompt(&.{pinned.vocab})); // OOV
    var oov_last: [65]u32 = @splat(7);
    oov_last[oov_last.len - 1] = pinned.vocab; // valid length, OOV beyond the first chunk
    try std.testing.expect(!validPrompt(&oov_last));
    const over: [max_capacity + 1]u32 = @splat(7); // 8193 ids: one past the ceiling
    try std.testing.expect(!validPrompt(&over));
    const at_cap: [max_capacity]u32 = @splat(7); // 8192 ids: exactly the ceiling
    try std.testing.expect(validPrompt(&at_cap));
    const buf: [8192]u32 = @splat(7);
    for ([_]usize{ 1, 31, 32, 33, 63, 64, 65, 7105 }) |len| {
        try std.testing.expect(validPrompt(buf[0..len]));
    }
}

test "the whole-request plan gates exact fit and one past, with checked arithmetic" {
    const cap: usize = max_capacity;
    for ([_]usize{ 1, 31, 32, 33, 63, 64, 65, 8129, 8192 }) |len| {
        try engine_mod.planFor(cap, 0, len, 1); // prompt-only: last draw reads a written row
    }
    try engine_mod.planFor(cap, 0, 8191, 2); // 8191 rows + 1 decode = exact fit
    try std.testing.expectError(error.ContextTooLong, engine_mod.planFor(cap, 0, 8192, 2)); // one past
    try std.testing.expectError(error.ContextTooLong, engine_mod.planFor(cap, 0, 8193, 1));
    try std.testing.expectError(error.UnsupportedPrompt, engine_mod.planFor(cap, 0, 0, 1)); // empty
    try std.testing.expectError(error.UnsupportedPrompt, engine_mod.planFor(cap, 0, 1, 0));
    try std.testing.expectError(error.ContextTooLong, engine_mod.planFor(cap, std.math.maxInt(u64) - 2, 2, 2)); // checked add refuses, never wraps
}

test "stepped and cancel callbacks exist and their ownership guards fire before any engine access" {
    var v: Vulkan = .{ .gpa = undefined, .engine = undefined };
    const table = v.backend().vtable;
    try std.testing.expect(table.prefill_step != null); // the advertised step is wired
    try std.testing.expect(table.cancel_prefill != null);
    try std.testing.expect(table.reports_fill);
    // busy guard: a foreign stream while another owns the pass refuses before the engine is touched
    var owned: Vulkan = .{ .gpa = undefined, .engine = undefined };
    var other = try lanes.Stream.init(std.testing.allocator, .{ .id = "owned", .prompt = &.{1}, .max_new = 4 });
    defer other.deinit(std.testing.allocator);
    owned.owner = &other;
    var s = try lanes.Stream.init(std.testing.allocator, .{ .id = "t", .prompt = &.{ 1, 2 }, .max_new = 4 });
    defer s.deinit(std.testing.allocator);
    try std.testing.expectError(error.QwenStreamBusy, table.prefill_step.?(@ptrCast(&owned), &s, 0));
    // cancel guard: no owner, or a foreign stream, refuses without touching the engine
    var fresh: Vulkan = .{ .gpa = undefined, .engine = undefined };
    try std.testing.expectError(error.UnknownQwenStream, table.cancel_prefill.?(@ptrCast(&fresh), &s));
}

test "drafted, retained-state and multi-stream serving refuse by name before any engine access" {
    var v: Vulkan = .{ .gpa = undefined, .engine = undefined };
    const table = v.backend().vtable;
    var s = try lanes.Stream.init(std.testing.allocator, .{ .id = "t", .prompt = &.{ 1, 2 }, .max_new = 4 });
    defer s.deinit(std.testing.allocator);
    // drafted serving: a nonzero depth names the missing draft head; a depth-0 absorb stays a no-op
    const drafted: be.DraftRequest = .{ .stream = &s, .follow = &.{}, .rows = null, .start = 0, .position = 3, .depth = 1 };
    try std.testing.expectError(error.QwenCheckpointHasNoDraftHead, table.draft(@ptrCast(&v), &.{drafted}));
    try table.draft(@ptrCast(&v), &.{.{ .stream = &s, .follow = &.{}, .rows = null, .start = 0, .position = 3, .depth = 0 }});
    // retained-state windows: every retained field names the window shape this engine cannot serve
    const pos: [1]u64 = .{3};
    var sampled: [1]u32 = .{0};
    const ver: [1]be.Verified = .{.{ .sampled = &sampled, .drafts = &.{} }};
    var out: [1]be.Verified = ver;
    const retained: [4]be.Window = .{
        .{ .stream = &s, .pending = 7, .held = 1, .tokens = &.{}, .parents = null, .positions = &pos },
        .{ .stream = &s, .pending = 7, .held = 0, .tokens = &.{9}, .parents = null, .positions = &pos },
        .{ .stream = &s, .pending = 7, .held = 0, .tokens = &.{}, .parents = &.{-1}, .positions = &pos },
        .{ .stream = &s, .pending = 7, .held = 0, .tokens = &.{}, .parents = null, .positions = &pos, .early = true },
    };
    for (retained) |w| {
        try std.testing.expectError(error.UnsupportedQwenWindow, table.verify(@ptrCast(&v), &.{w}, &out));
    }
    // multi-stream serving: a shared verify round and a second owning stream both name their refusal
    const w1: be.Window = .{ .stream = &s, .pending = 7, .held = 0, .tokens = &.{}, .parents = null, .positions = &pos };
    var out2: [2]be.Verified = .{ ver[0], ver[0] };
    try std.testing.expectError(error.UnsupportedQwenWindow, table.verify(@ptrCast(&v), &.{ w1, w1 }, &out2));
    v.owner = &s;
    const path: [1]u32 = .{1};
    try std.testing.expectError(error.UnsupportedQwenWindow, table.keep(@ptrCast(&v), &.{retained[0]}, &.{&path}));
    // a rewind path the append-only state cannot take names its refusal too
    const rewind: [2]u32 = .{ 1, 1 };
    try std.testing.expectError(error.UnsupportedQwenRewind, table.keep(@ptrCast(&v), &.{w1}, &.{&rewind}));
    try table.keep(@ptrCast(&v), &.{w1}, &.{&path}); // the kept row is already in: a one-path keep stays a no-op
}
