//! Own the tensor-unit attention's partial store and adapt each stream in main's batched block.
const std = @import("std");
const mtl = @import("metal");
const k = @import("dspark_kernels.zig");

/// Native admission infers shared bytes per token from scoreBytes(1) - scoreBytes(0).
pub fn scoreBytes(capacity: usize) u64 {
    const per_chunk = k.unitsBytes(1);
    const per_token = (per_chunk + k.units_chunk - 1) / k.units_chunk;
    return per_chunk + @as(u64, capacity) * per_token;
}

/// Whether every stream's span fits a partial store of `len` bytes; a stream past it sends the block to main's kernel.
pub fn fits(len: usize, committed: []const u32, from: []const u32, local: bool) bool {
    for (committed, from) |c, f| if (k.unitsBytes(k.unitsSpan(c, local, f).chunks) > len) return false;
    return true;
}

fn offset(ref: k.Ref, stream: usize, width: usize) k.Ref {
    return .{ .buf = ref.buf, .off = ref.off + stream * k.block_rows * width * 2 };
}

pub const State = struct {
    pipelines: ?k.Units = null,
    partials: ?mtl.Buffer = null,

    pub fn init(device: mtl.Device) !State {
        if (!device.tensorUnits()) return .{};
        var state: State = .{ .pipelines = try k.Units.load(device, @import("inkling2_metal").inkling2_dspark_units) };
        errdefer state.deinit();
        try state.setContext(device, 1);
        return state;
    }

    /// Whether the store is allocated here, and so whether admission charges `scoreBytes`.
    pub fn held(state: *const State) bool {
        return state.pipelines != null;
    }

    pub fn deinit(state: *State) void {
        if (state.partials) |buffer| buffer.deinit();
        if (state.pipelines) |*pipelines| pipelines.deinit();
        state.* = .{};
    }

    pub fn setContext(state: *State, device: mtl.Device, capacity: usize) !void {
        if (state.pipelines == null) return;
        const chunks = @max(@as(usize, 1), (capacity + k.units_chunk - 1) / k.units_chunk);
        const bytes = k.unitsBytes(chunks);
        std.debug.assert(bytes <= scoreBytes(capacity));
        if (state.partials) |buffer| if (buffer.length() == bytes) return;
        const buffer = try device.buffer(bytes, mtl.ResourceOptions.private);
        if (state.partials) |old| old.deinit();
        state.partials = buffer;
    }

    /// The hold encoder is serial, so streams and layers reuse the same partial store after each fold.
    pub fn attend(state: *const State, fallback: *const k.Pipelines, e: mtl.ComputeEncoder, q: k.Ref, block_k: k.Ref, block_v: k.Ref, out: k.Ref, ctx_k: []const k.Ref, ctx_v: []const k.Ref, committed: []const u32, ring: []const u32, from: []const u32, local: bool) void {
        const pipelines = if (state.pipelines) |*p| p else return k.attend(fallback, e, q, block_k, block_v, out, ctx_k, ctx_v, committed, ring, from, local);
        std.debug.assert(ctx_k.len > 0 and ctx_k.len <= 8 and ctx_v.len == ctx_k.len);
        std.debug.assert(committed.len == ctx_k.len and ring.len == ctx_k.len and from.len == ctx_k.len);
        const partials = k.Ref{ .buf = state.partials.?, .off = 0 };
        // A context past the store's capacity takes main's kernel in every build rather than write past the store.
        if (!fits(partials.buf.length(), committed, from, local)) return k.attend(fallback, e, q, block_k, block_v, out, ctx_k, ctx_v, committed, ring, from, local);
        for (0..ctx_k.len) |stream| {
            k.attendUnits(pipelines, e, offset(q, stream, k.query_width), offset(block_k, stream, k.kv_width), offset(block_v, stream, k.kv_width), ctx_k[stream], ctx_v[stream], partials, offset(out, stream, k.query_width), committed[stream], ring[stream], local, from[stream]);
        }
    }
};

test "DSpark partial admission bounds tile boundaries through the admitted context cap" {
    const tile = k.unitsBytes(1);
    const rate = scoreBytes(1) - scoreBytes(0);
    try std.testing.expectEqual(@as(u64, 390), rate);
    for ([_]usize{ 0, 1, 63, 64, 127, 128, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 262144, 1048575, 1048576 }) |capacity| {
        const chunks = @max(@as(usize, 1), (capacity + k.units_chunk - 1) / k.units_chunk);
        const bound = scoreBytes(0) + capacity * rate;
        try std.testing.expectEqual(bound, scoreBytes(capacity));
        try std.testing.expect(bound >= k.unitsBytes(chunks));
        try std.testing.expect(bound - k.unitsBytes(chunks) <= tile);
        const committed: u32 = @intCast(capacity);
        for ([_]u32{ 0, committed / 2, committed }) |from| {
            try std.testing.expect(k.unitsBytes(k.unitsSpan(committed, false, from).chunks) <= bound);
            try std.testing.expect(k.unitsBytes(k.unitsSpan(committed, true, from).chunks) <= bound);
        }
    }
}

test "DSpark units: a context past the partial store takes main's kernel, in every build" {
    const len = k.unitsBytes(1024 / k.units_chunk);
    try std.testing.expect(fits(len, &.{1024}, &.{0}, false));
    try std.testing.expect(fits(len, &.{ 1024, 300 }, &.{ 0, 0 }, false));
    // one stream past the store sends the whole block to the fallback
    try std.testing.expect(!fits(len, &.{ 300, 1025 }, &.{ 0, 0 }, false));
    try std.testing.expect(!fits(len, &.{4096}, &.{0}, false));
    // a sliding layer reads at most 1,024 keys back, so a long local context still fits
    try std.testing.expect(fits(len, &.{4096}, &.{0}, true));
    try std.testing.expect(fits(len, &.{4096}, &.{3584}, false));
}
