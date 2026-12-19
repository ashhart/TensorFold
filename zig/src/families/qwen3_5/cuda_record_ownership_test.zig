//! --record ownership on Qwen3.5 CUDA under failure: packed drafter rings and an image prompt's media.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const native = @import("cuda_native.zig");
const prefill = @import("cuda_prefill.zig");
const rb = @import("cuda_record_readback.zig");
const Fake = @import("cuda_prefill_test.zig").Fake;
const Mtp = @import("cuda_mtp.zig").Mtp;
const Vision = @import("cuda_vision.zig").Vision;
const abi = cuda.abi;
const t = std.testing;

/// A driver whose device memory is host memory: allocations counted, zero-fills and 2D copies done in place.
const Device = struct {
    var live: usize = 0;
    var fail_fill = false;
    var copies: usize = 0;

    fn alloc(out: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
        const all = t.allocator.alignedAlloc(u8, .@"16", len + 16) catch return abi.error_not_ready;
        std.mem.writeInt(usize, all[0..@sizeOf(usize)], len, .little);
        out.* = @intFromPtr(all.ptr + 16);
        live += 1;
        return abi.success;
    }

    fn free(ptr: abi.DevicePtr) callconv(.c) abi.Result {
        const at: [*]align(16) u8 = @ptrCast(@alignCast(@as([*]u8, @ptrFromInt(ptr)) - 16));
        t.allocator.free(at[0 .. std.mem.readInt(usize, at[0..@sizeOf(usize)], .little) + 16]);
        live -= 1;
        return abi.success;
    }

    fn fill(dst: abi.DevicePtr, v: u8, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        if (fail_fill) {
            fail_fill = false;
            return abi.error_not_ready;
        }
        @memset(@as([*]u8, @ptrFromInt(dst))[0..n], v);
        return abi.success;
    }

    fn copy2d(m: *const abi.Memcpy2D, _: abi.Stream) callconv(.c) abi.Result {
        for (0..m.height) |h| {
            const src: [*]const u8 = @ptrFromInt(m.src + h * m.src_pitch);
            const dst: [*]u8 = @ptrFromInt(m.dst + h * m.dst_pitch);
            @memcpy(dst[0..m.width], src[0..m.width]);
        }
        copies += 1;
        return abi.success;
    }

    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD8Async = fill;
        d.api.cuMemcpy2DAsync_v2 = copy2d;
        live = 0;
        fail_fill = false;
        copies = 0;
        return d;
    }
};

const hidden: usize = 8;
const lens = [_]u32{ 0, 1, 2, 5 };
const mtp_tap: u32 = 5;

fn word(pos: usize, layer: u32, channel: usize) u16 {
    return @intCast(((pos & 0xFF) << 8) | ((layer & 0xF) << 4) | (channel & 0xF));
}

/// Lanes over a fake device with an MTP drafter at layer 5 and a 4-layer recorder armed, one stream held.
const Rig = struct {
    d: cuda.Driver,
    e: E.Engine,
    mtp: Mtp,
    l: native.Lanes,
    cache: E.Cache,
    stream: lanes.Stream,
    ring: []u8,

    fn init(r: *Rig) !void {
        const gpa = t.allocator;
        r.d = Device.driver();
        r.e = undefined;
        r.e.gpa = gpa;
        r.e.d = &r.d;
        r.e.stream = .{ .d = &r.d, .handle = null };
        r.e.g = .{ .hidden = hidden, .intermediate = 16, .layers = 8, .vocab = 256, .k_heads = 1, .v_heads = 1, .q_heads = 2, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 512, .linear = @splat(false) };
        r.e.g.whole = 0;
        r.e.scratch_rows = 32;
        r.e.graphs = .empty;
        r.mtp = undefined;
        r.mtp.tap = .{mtp_tap};
        try r.e.setTaps(r.mtp.taps()); // as openMtp arms its own tap before the lanes see a stream
        r.l = .{ .gpa = gpa, .io = t.io, .e = &r.e, .capacity = 512, .target = undefined, .mtp = &r.mtp };
        try rb.prepareFeatures(&r.l, &lens);
        try t.expect(r.l.record.active());
        try t.expectEqual(@as(usize, 4), r.e.n_taps);
        const tap_rows = r.e.tapRows();
        const row = r.e.n_taps * hidden * 2;
        r.ring = try gpa.alloc(u8, tap_rows * row);
        for (0..tap_rows) |pos| {
            const words = std.mem.bytesAsSlice(u16, r.ring[pos * row ..][0..row]);
            for (r.e.taps[0..r.e.n_taps], 0..) |layer, k| for (0..hidden) |c| {
                words[k * hidden + c] = word(pos, layer, c);
            };
        }
        r.cache = undefined;
        r.cache.tap = .{ .d = &r.d, .ptr = @intFromPtr(r.ring.ptr), .len = r.ring.len, .borrowed = true };
        r.cache.written = 10;
        r.stream = try lanes.Stream.init(gpa, .{ .id = "rec", .prompt = &.{ 1, 2, 3 }, .max_new = 4 });
        try r.l.caches.put(gpa, &r.stream, &r.cache);
    }

    fn deinit(r: *Rig) void {
        const gpa = t.allocator;
        r.l.record.deinit(gpa);
        r.l.caches.deinit(gpa);
        r.l.pool.deinit(gpa);
        r.l.fills.deinit(gpa);
        r.e.graphs.deinit(gpa);
        r.stream.deinit(gpa);
        gpa.free(r.ring);
    }

    fn draftRows(r: *Rig) !lanes.backend.Features {
        return rb.features(&r.l, &r.stream, r.mtp.taps(), 6, 4);
    }
};

/// Caps DeviceBuffer bytes at what is held now, so the next device allocation fails as out of memory.
fn capDevice() !?u64 {
    const u = cuda.usage(false);
    return cuda.setAllocationLimit(u.device + u.host);
}

test "qwen3_5 record ownership: a failed packed-ring allocation publishes no entry; retry and cleanup are clean" {
    const hook = cuda.memory.currentHook();
    cuda.memory.setHook(null);
    defer cuda.memory.setHook(hook);
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();

    const previous = try capDevice();
    const refused = r.draftRows();
    _ = try cuda.setAllocationLimit(previous);
    try t.expectError(error.OutOfDeviceMemory, refused);
    try t.expectEqual(@as(usize, 0), r.l.record.draft_rings.count());
    try t.expectEqual(@as(usize, 0), Device.live);

    const f = try r.draftRows();
    try t.expectEqual(@as(usize, 1), r.l.record.draft_rings.count());
    try t.expectEqual(@as(usize, 1), Device.live);
    try t.expectEqual(@as(u32, hidden * 2), f.row_bytes);
    try t.expect(Device.copies > 0);
    const packed_rows: [*]const u16 = @ptrFromInt(f.buffer);
    for (6..10) |pos| for (0..hidden) |c| try t.expectEqual(word(pos, mtp_tap, c), packed_rows[pos * hidden + c]);
    const again = try r.draftRows();
    try t.expectEqual(f.buffer, again.buffer);
    try t.expectEqual(@as(usize, 1), Device.live);

    r.l.record.deinit(t.allocator);
    r.l.record = .{};
    try t.expectEqual(@as(usize, 0), Device.live);
}

test "qwen3_5 record ownership: a failed zero-fill frees the packed ring and publishes no entry" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    Device.fail_fill = true;
    try t.expectError(error.NotReady, r.draftRows());
    try t.expectEqual(@as(usize, 0), r.l.record.draft_rings.count());
    try t.expectEqual(@as(usize, 0), Device.live);
    _ = try r.draftRows();
    try t.expectEqual(@as(usize, 1), Device.live);
}

test "qwen3_5 record ownership: re-arming taps frees packed rings sized for the old layout" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    _ = try r.draftRows();
    try t.expectEqual(@as(usize, 1), Device.live);
    _ = r.l.caches.remove(&r.stream);
    try rb.prepareFeatures(&r.l, &.{ 0, 1, 2, 3, 4, 5, 6 });
    try t.expectEqual(@as(usize, 0), r.l.record.draft_rings.count());
    try t.expectEqual(@as(usize, 0), Device.live);
}

test "qwen3_5 record ownership: a drafter preparing its own taps leaves recording off and adds no bytes" {
    var d = Device.driver();
    var e: E.Engine = undefined;
    e.gpa = t.allocator;
    e.d = &d;
    e.g = .{ .hidden = hidden, .intermediate = 16, .layers = 8, .vocab = 256, .k_heads = 1, .v_heads = 1, .q_heads = 2, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 512, .linear = @splat(false) };
    e.g.whole = 0;
    e.scratch_rows = 32;
    e.graphs = .empty;
    defer e.graphs.deinit(t.allocator);
    var m: Mtp = undefined;
    m.tap = .{mtp_tap};
    try e.setTaps(m.taps());
    var l: native.Lanes = .{ .gpa = t.allocator, .io = t.io, .e = &e, .capacity = 512, .target = undefined, .mtp = &m };
    defer l.record.deinit(t.allocator);
    try rb.prepareFeatures(&l, m.taps());
    try t.expect(!l.record.active());
    try t.expectEqual(@as(usize, 0), rb.extraStreamBytes(&l));
    try t.expectEqualSlices(u32, m.taps(), e.taps[0..e.n_taps]);
}

/// One image prompt with recording armed, whose image the kept state at row 8 holds (the tower never runs).
fn imagePromptOnce(gpa: std.mem.Allocator, v: *Vision) !void {
    var e: Fake.Engine = .{};
    defer e.deinit();
    var f: Fake = .{ .e = &e, .gpa = gpa, .vision = v };
    defer f.deinit();
    defer f.record.deinit(gpa);
    f.record.n_taps = 1;
    const ids = v.ids();
    var prompt: [16]u32 = @splat(7);
    prompt[0] = ids.start;
    prompt[1] = ids.image;
    prompt[2] = ids.end;
    const pixels: [4 * @import("cuda_vision.zig").patch_width]f32 = @splat(0);
    const images = [_]lanes.stream.Image{.{ .pixels = &pixels, .gh = 2, .gw = 2, .at = 1, .tokens = 1 }};
    var kept: u8 = 0;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "img", .prompt = &prompt, .max_new = 1, .images = &images, .chunks = &.{8}, .reuse = .{ .saved = &kept, .at = 8 } });
    defer s.deinit(t.allocator);
    defer f.record.release(gpa, &s);
    const done = prefill.step(&f, &s, 0) catch |err| {
        try t.expectEqual(@as(usize, 0), Device.live);
        try t.expectEqual(@as(usize, 0), f.record.prompts.count());
        try t.expect(!f.fills.contains(&s));
        return err;
    };
    if (!done) prefill.endFill(&f, &s);
    try t.expectEqual(@as(usize, 0), Device.live);
}

test "qwen3_5 record ownership: an image prompt frees its media when any allocation of a recorded opening fails" {
    const hook = cuda.memory.currentHook();
    cuda.memory.setHook(null);
    defer cuda.memory.setHook(hook);
    var d = Device.driver();
    const Tower = std.meta.Child(@FieldType(Vision, "tower"));
    var tower: Tower = undefined;
    tower.d = &d;
    tower.c.out_hidden = hidden;
    var v: Vision = undefined;
    v.tower = &tower;
    v.shared.vision_start = 100;
    v.shared.image_token = 101;
    v.shared.vision_end = 102;
    var failed: usize = 0;
    var index: usize = 0;
    while (index < 64) : (index += 1) {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = index });
        imagePromptOnce(failing.allocator(), &v) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expect(failing.has_induced_failure);
            failed += 1;
            continue;
        };
        if (!failing.has_induced_failure) break; // else a failure the pass absorbs: it still left nothing held
    }
    try t.expect(failed >= 4); // the fill entry, the seen list, the media's two host arrays and the prompt entry
    try t.expect(index < 64);
}
