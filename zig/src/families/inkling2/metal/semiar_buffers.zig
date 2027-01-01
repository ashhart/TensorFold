//! Semi-AR scratch, stream state and weight uploads.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core").safetensors;
const lanes = @import("lanes");
const c = @import("../semiar_config.zig");
const abi = @import("semiar_abi.zig");
const draft_head = @import("semiar_head.zig");
const manifest = @import("../semiar_manifest.zig");

const storage = @import("semiar_storage.zig");
const weights = @import("semiar_weights.zig");

pub const Ref = @import("inkling2_metal_ref").Ref;
const Stream = lanes.Stream;

const parts = std.enums.values(storage.Part).len;
const lane_parts = std.enums.values(storage.LanePart).len;

/// Waits for a command buffer of the drafter's; a failure is logged with what it was and returned.
pub fn checked(cb: mtl.CommandBuffer, what: []const u8) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop Semi-AR {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

/// The scratch of the drafter's passes: one buffer a part, in shared storage where the host writes it.
pub const Scratch = struct {
    plan: storage.Scratch,
    buffers: [parts]mtl.Buffer,

    /// The scratch of `streams` streams scoring against `head`.
    pub fn init(device: mtl.Device, streams: usize, head: draft_head.Head) !Scratch {
        var out: Scratch = .{ .plan = try storage.Scratch.init(streams, head), .buffers = undefined };
        var made: usize = 0;
        errdefer for (out.buffers[0..made]) |b| b.deinit();
        for (std.enums.values(storage.Part), 0..) |part, i| {
            const options: usize = if (storage.shared(part)) mtl.ResourceOptions.shared else mtl.ResourceOptions.private;
            out.buffers[i] = try device.buffer(out.plan.bytes(part), options);
            made += 1;
        }
        return out;
    }

    pub fn deinit(s: *Scratch) void {
        for (s.buffers) |b| b.deinit();
        s.* = undefined;
    }

    /// Where a part's buffer begins, as a kernel binds it.
    pub fn ref(s: *const Scratch, part: storage.Part) Ref {
        return .{ .buf = s.buffers[@backingInt(part)], .off = 0 };
    }

    /// A part's first `count` values as the host reads or writes them.
    pub fn words(s: *const Scratch, comptime T: type, part: storage.Part, count: usize) []T {
        return s.buffers[@backingInt(part)].slice(T, count);
    }

    /// Bytes every part's buffer holds on the device.
    pub fn bytes(s: *const Scratch) u64 {
        var total: u64 = 0;
        for (s.buffers) |b| total += b.length();
        return total;
    }
};

/// One stream's state between rounds: its stored context, the carry of the proposal in flight, and its walk and header.
pub const Lane = struct {
    owner: ?*Stream = null,
    preopened: bool = false,
    buffers: [lane_parts]mtl.Buffer,
    /// The position after the stream's last committed row, and of its oldest row the context still holds.
    end: u32 = 0,
    from: u32 = 0,
    /// The rows the last proposal drafted, and the leading ones it offers the verifier.
    held: u32 = 0,
    drafted: u32 = 0,
    tokens: [abi.proposal_depth]u32 = @splat(0),
    own_logp: [abi.proposal_depth]f64 = @splat(-20.0),
    cal_reach: [abi.proposal_depth]f64 = @splat(0.0),

    /// Only the walk, header and chances are shared with the host.
    pub fn init(device: mtl.Device) !Lane {
        var out: Lane = .{ .buffers = undefined };
        var made: usize = 0;
        errdefer for (out.buffers[0..made]) |b| b.deinit();
        for (std.enums.values(storage.LanePart), 0..) |part, i| {
            const options: usize = switch (part) {
                .ring, .carry => mtl.ResourceOptions.private,
                .walk, .header, .chances => mtl.ResourceOptions.shared,
            };
            out.buffers[i] = try device.buffer(@max(storage.laneBytes(part), storage.min_bytes), options);
            made += 1;
        }
        return out;
    }

    pub fn deinit(l: *Lane) void {
        for (l.buffers) |b| b.deinit();
        l.* = undefined;
    }

    /// Where one of the lane's buffers begins, as a kernel binds it.
    pub fn ref(l: *const Lane, part: storage.LanePart) Ref {
        return .{ .buf = l.buffers[@backingInt(part)], .off = 0 };
    }

    /// The walk's words as the host reads them: a row token and its chance for every row of a proposal, then the laws.
    pub fn walk(l: *const Lane) []u32 {
        return l.buffers[@backingInt(storage.LanePart.walk)].slice(u32, abi.walk_words);
    }

    /// The landing step's header of the stream's current proposal.
    pub fn header(l: *const Lane) *abi.CalibrationHeader {
        return &l.buffers[@backingInt(storage.LanePart.header)].slice(abi.CalibrationHeader, 1)[0];
    }

    /// Each drafted row's cumulative reach, as the landing step wrote it for the host.
    pub fn chances(l: *const Lane) []f32 {
        return l.buffers[@backingInt(storage.LanePart.chances)].slice(f32, abi.proposal_rows);
    }

    /// The stream's frontier moves to `end`; its oldest row follows a window behind it.
    pub fn advance(l: *Lane, end: u32) void {
        l.end = end;
        l.from = @max(l.from, end -| @as(u32, c.window_size));
    }

    pub fn discard(l: *Lane) void {
        l.held = 0;
        l.drafted = 0;
    }

    pub fn reset(l: *Lane) void {
        l.end = 0;
        l.from = 0;
        l.discard();
    }
};

/// The drafter's weights on the device: one buffer, and where each of the 84 tensors lies in it.
pub const Loaded = struct {
    buffer: mtl.Buffer,
    bundle: weights.Bundle,

    /// Where a tensor of the bundle lies, as a projection binds it.
    pub fn ref(w: *const Loaded, t: weights.Tensor) Ref {
        return .{ .buf = w.buffer, .off = t.offset };
    }

    pub fn bytes(w: *const Loaded) u64 {
        return w.buffer.length();
    }
};

/// Reads the BF16 shard of `dir` and uploads its payload verbatim.
pub fn loadBundle(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, dir: []const u8) !Loaded {
    const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
    defer gpa.free(path);
    var file = try st.File.open(gpa, io, path);
    defer file.close(io);
    const shard = file.map.memory[file.data..];
    _ = try manifest.validate(&file.names, shard.len);
    const bundle = try weights.Bundle.plan(&file.names);
    const staging = try device.buffer(bundle.bytes, mtl.ResourceOptions.shared);
    defer staging.deinit();
    const dest = staging.slice(u8, bundle.bytes);
    @memcpy(dest, shard);
    const buffer = try device.buffer(bundle.bytes, mtl.ResourceOptions.private);
    errdefer buffer.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const blit = cb.blit();
    blit.copy(staging, 0, buffer, 0, bundle.bytes);
    blit.end();
    cb.commit();
    try checked(cb, "weights upload");
    return .{ .buffer = buffer, .bundle = bundle };
}

/// The drafter's own head: the hot rows a mapped vocabulary gathers from the target's output projection.
pub const HotHead = struct {
    weights: mtl.Buffer,
    ids: mtl.Buffer,
    head: draft_head.Head,

    pub fn deinit(h: *HotHead) void {
        h.ids.deinit();
        h.weights.deinit();
        h.* = undefined;
    }

    pub fn weightsRef(h: *const HotHead) Ref {
        return .{ .buf = h.weights, .off = 0 };
    }

    pub fn idsRef(h: *const HotHead) Ref {
        return .{ .buf = h.ids, .off = 0 };
    }

    pub fn bytes(h: *const HotHead) u64 {
        return h.weights.length() + h.ids.length();
    }
};

/// Gathers the hot vocabulary BF16 rows from the target's output projection into a private buffer.
pub fn gatherHead(device: mtl.Device, queue: mtl.Queue, unembed: Ref, ids: []const u32) !HotHead {
    const id_buffer = try device.buffer(ids.len * @sizeOf(u32), mtl.ResourceOptions.shared);
    errdefer id_buffer.deinit();
    const mapped = id_buffer.slice(u32, ids.len);
    @memcpy(mapped, ids);
    const head = try draft_head.Head.hot(mapped);
    const out = try device.buffer(head.bytes(), mtl.ResourceOptions.private);
    errdefer out.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const blit = cb.blit();
    const row_bytes = c.hidden * 2;
    for (0..ids.len) |row| blit.copy(unembed.buf, unembed.off + head.source(row), out, row * row_bytes, row_bytes);
    blit.end();
    cb.commit();
    try checked(cb, "hot head gather");
    return .{ .weights = out, .ids = id_buffer, .head = head };
}

test "Semi-AR buffers: a BF16 lane and a scratch free cleanly" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    {
        var lane = try Lane.init(device);
        const header = lane.header();
        header.blocks = 3;
        lane.walk()[1] = 42;
        try std.testing.expectEqual(@as(u32, 3), header.blocks);
        try std.testing.expectEqual(@as(u32, 42), lane.walk()[1]);
        try std.testing.expectEqual(abi.proposal_rows, lane.chances().len);
        lane.deinit();
        const head = draft_head.Head.full();
        var scratch = try Scratch.init(device, 1, head);
        defer scratch.deinit();
        try std.testing.expectEqual(@as(usize, 0), scratch.ref(.x).off);
        scratch.words(i32, .ids, 8)[3] = 7;
        try std.testing.expectEqual(@as(i32, 7), scratch.words(i32, .ids, 8)[3]);
        try std.testing.expect(scratch.bytes() >= @as(u64, head.rows) * 2);
    }
}
