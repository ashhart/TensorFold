//! Inkling 2 Mini's text checkpoint on one CUDA rank. Every scheduled visit shares these physical layer weights.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const modelopt = @import("modelopt.zig");
const weights = @import("weights.zig");

pub const Controller = weights.Controller;
pub const Attention = weights.Attention;

/// Controller order is q, k, v and MLP, matching loop_math_cuda.messages' message layout.
pub const Layer = struct {
    attn: Attention,
    attn_conv: u64,
    mlp_norm: u64,
    mlp_conv: u64,
    router: u64,
    router_bias: u64,
    experts: modelopt.Layer,
    tfq3_experts: ?cuda.tfq3.MoeLayer = null,
    tfq5_experts: ?cuda.tfq5.MoeLayer = null,
    controllers: [4]Controller,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    c: config.Config,
    p: plan_.Plan,
    embed: u64 = 0,
    embed_norm: u64 = 0,
    norm: u64 = 0,
    unembed: u64 = 0,
    output_query: u64 = 0,
    attn_queries: []u64 = &.{},
    mlp_queries: []u64 = &.{},
    cross_qm: u64 = 0,
    cross_kv: u64 = 0,
    layers: []Layer = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    tfq3_tables: ?cuda.DeviceBuffer = null,
    tfq4_tables: ?cuda.tfq4.UploadedTables = null,
    tfq3_layers: std.ArrayList(cuda.tfq3.OwnedMoeLayer) = .empty,
    tfq5_tables: ?cuda.tfq5.UploadedTables = null,
    tfq5_layers: std.ArrayList(cuda.tfq5.OwnedMoeLayer) = .empty,
    bytes: usize = 0,

    pub fn hasTfq3(w: *const Weights) bool {
        return w.tfq3_tables != null or w.tfq4_tables != null or w.tfq3_layers.items.len > 0;
    }

    pub fn hasTfq5(w: *const Weights) bool {
        return w.tfq5_tables != null or w.tfq5_layers.items.len > 0;
    }

    pub fn deinit(w: *Weights) void {
        for (w.tfq5_layers.items) |*l| l.deinit();
        w.tfq5_layers.deinit(w.gpa);
        if (w.tfq5_tables) |*t| t.deinit();
        for (w.tfq3_layers.items) |*l| l.deinit();
        w.tfq3_layers.deinit(w.gpa);
        if (w.tfq4_tables) |*t| t.free();
        if (w.tfq3_tables) |*t| t.free();
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.gpa.free(w.attn_queries);
        w.gpa.free(w.mlp_queries);
        w.* = undefined;
    }
};

/// All text tensors occupy one aligned device arena; expert uploads use this same bump allocator.
const Loader = struct {
    w: *Weights,
    arena: cuda.DeviceBuffer,
    used: usize = 0,
    d: *const cuda.Driver,
    io: ?std.Io,
    dir: ?[]const u8,
    world: u32 = 1,
    rank: u32 = 0,
    /// Two pinned windows of the arena: one fills while the other's copy runs on the legacy stream.
    stages: [2]cuda.copy_source.Stage = .{ .{}, .{} },
    stage_bytes: usize = 64 << 20,
    turn: u1 = 0,
    filled: usize = 0, // bytes in the filling window
    start: usize = 0, // the filling window's arena offset
    in_flight: bool = false, // a copy into the arena may not have landed yet

    pub fn experts(l: *Loader, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, i: u32, out: *Layer) !void {
        out.tfq3_experts = null;
        out.tfq5_experts = null;
        if (p.layers[i].precision == .tfq5) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            const t5 = l.w.tfq5_tables orelse return error.MissingTfq5Tables;
            var owned = try cuda.tfq5.uploadMoeLayerSlice(l.w.gpa, l.io.?, l.d, t5, l.dir.?, i, c.text.experts, c.text.hidden, c.text.expert_inter, l.world, l.rank);
            errdefer owned.deinit();
            const layer_bytes = owned.bytes;
            try l.w.tfq5_layers.append(l.w.gpa, owned);
            out.tfq5_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else if (p.layers[i].precision == .tfq3) {
            out.experts = std.mem.zeroes(modelopt.Layer);
            var fname_buf: [32]u8 = undefined;
            const fname = try std.fmt.bufPrint(&fname_buf, "layer_{d:0>2}.tffpw", .{i});
            const layer_path = try std.fs.path.join(l.w.gpa, &.{ l.dir.?, fname });
            defer l.w.gpa.free(layer_path);
            const t3_ptr: u64 = if (l.w.tfq3_tables) |t| t.ptr else 0;
            const t4_ptr: u64 = if (l.w.tfq4_tables) |t| t.lutPtr() else 0;
            const t4_kind: u32 = if (l.w.tfq4_tables) |t| t.table_kind else 0;
            var owned = try cuda.tfq3_tp.uploadTfpwLayerExpertSlice(
                l.w.gpa,
                l.io.?,
                l.d,
                layer_path,
                t3_ptr,
                t4_ptr,
                t4_kind,
                c.text.experts,
                c.text.hidden,
                c.text.expert_inter,
                i,
                l.world,
                l.rank,
            );
            errdefer owned.deinit();
            const layer_bytes = owned.w_buf.len + owned.s_buf.len + owned.m_buf.len;
            try l.w.tfq3_layers.append(l.w.gpa, owned);
            out.tfq3_experts = owned.layer;
            l.w.bytes += layer_bytes;
        } else {
            var prefix: [96]u8 = undefined;
            out.experts = try modelopt.load(l, ck, try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{i}), if (p.layers[i].precision == .nvfp4) .nvfp4 else .mxfp8, c.text.experts, c.text.hidden, c.text.expert_inter);
        }
    }

    /// Private: every arena byte up to `used` is staged by `put`, so the windows never skip a region.
    fn alloc(l: *Loader, len: usize) !u64 {
        const at = std.mem.alignForward(usize, l.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > l.arena.len) return error.LoopWeightsOverflow;
        l.used = end;
        l.w.bytes += len;
        return l.arena.ptr + at;
    }

    /// The bytes' arena address; they and the zero padding before them land by `finish`.
    pub fn put(l: *Loader, bytes: []const u8) !u64 {
        const end = l.used;
        const p = try l.alloc(bytes.len);
        const zeros: [256]u8 = @splat(0);
        try l.append(zeros[0 .. p - l.arena.ptr - end]);
        try l.append(bytes);
        return p;
    }

    /// Copies `bytes` into the filling window, issuing each window as it fills; take waits out its last copy.
    fn append(l: *Loader, bytes: []const u8) !void {
        var done: usize = 0;
        while (done < bytes.len) {
            const s = &l.stages[l.turn];
            const room = @min(l.stage_bytes, l.arena.len - l.start); // a window never outgrows the arena it fills
            if (l.filled == 0) {
                try cuda.copy_source.admit(l.d);
                _ = try s.take(l.d, room);
            }
            const n = @min(room - l.filled, bytes.len - done);
            @memcpy(s.buf.?.bytes[l.filled..][0..n], bytes[done..][0..n]);
            l.filled += n;
            done += n;
            if (l.filled == room) try l.flush();
        }
    }

    fn flush(l: *Loader) !void {
        if (l.filled == 0) return;
        l.in_flight = true;
        try l.stages[l.turn].copyRangeTo(l.arena, l.start, 0, l.filled, cuda.Stream.borrowed(l.d, null));
        l.start += l.filled;
        l.filled = 0;
        l.turn ^= 1;
    }

    /// Returns once every staged byte has landed in the arena.
    fn finish(l: *Loader) !void {
        try l.flush();
        try cuda.Stream.borrowed(l.d, null).synchronize();
        l.in_flight = false;
    }

    /// Frees both windows, then proves every copy landed before the caller may free the arena; else exits.
    fn deinit(l: *Loader) void {
        for (&l.stages) |*s| s.deinit();
        if (l.in_flight) cuda.completion.drain(l.d, cuda.Stream.borrowed(l.d, null), "inkling2: a failed weight upload did not drain");
    }

    pub fn tensor(l: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, args: anytype, dtype: core.safetensors.DType, dims: []const usize) !u64 {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        return l.put((try ck.expect(name, dtype, dims)).bytes);
    }
};

const checkpointBytes = weights.checkpointBytes;

/// Load every text tensor, including all four controller triplets and both cross-pass query matrices.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan) !Weights {
    return loadImpl(gpa, null, d, ck, c, p, null, 1, 0);
}

/// Load every text tensor plus any directory-backed TFQ3 (`TFPW` v3 + `pw_v3_tables.bin`) expert layers.
pub fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, 1, 0);
}

/// Load every text tensor plus rank `rank` of `world`'s TFQ3/TFQ4 expert slice from `dir`.
pub fn loadWithRank(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir: []const u8, world: u32, rank: u32) !Weights {
    return loadImpl(gpa, io, d, ck, c, p, dir, world, rank);
}

fn loadImpl(gpa: std.mem.Allocator, io_opt: ?std.Io, d: *const cuda.Driver, ck: *core.Checkpoint, c: *const config.Config, p: plan_.Plan, dir_opt: ?[]const u8, world: u32, rank: u32) !Weights {
    if (c.text.loop == null) return error.Inkling2LoopRequired;
    if (world > 1) _ = try cuda.tfq3_format.tfq_tp.computeExpertRange(c.text.experts, world, rank);
    var any_tfq3 = false;
    var any_tfq5 = false;
    for (p.layers[0..c.text.layers]) |layer| {
        switch (layer.precision) {
            .nvfp4, .mxfp8 => {},
            .tfq3 => any_tfq3 = true,
            .tfq5 => any_tfq5 = true,
            .exl3 => return error.UnsupportedExpertFormat,
        }
    }
    if ((any_tfq3 or any_tfq5) and (io_opt == null or dir_opt == null)) return error.UnsupportedExpertFormat;
    const total = try checkpointBytes(ck);
    var arena = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
    var w: Weights = .{ .gpa = gpa, .c = c.*, .p = p };
    errdefer w.deinit();
    w.buffers.append(gpa, arena) catch |err| {
        arena.free();
        return err;
    };
    if (any_tfq5) {
        const t5 = try cuda.tfq5.uploadTables(gpa, io_opt.?, d, dir_opt.?);
        w.tfq5_tables = t5;
        w.bytes += t5.buf.len;
    }
    if (any_tfq3) {
        if (cuda.tfq3_format.hasTables(gpa, io_opt.?, dir_opt.?)) {
            const tables = try cuda.tfq3.uploadTables(gpa, io_opt.?, d, dir_opt.?);
            w.tfq3_tables = tables;
            w.bytes += tables.len;
        }
        if (try cuda.tfq4.uploadTablesOptional(gpa, io_opt.?, d, dir_opt.?)) |t4| {
            w.tfq4_tables = t4;
            w.bytes += t4.buf.len;
        }
        if (w.tfq3_tables == null and w.tfq4_tables == null) return error.MissingTfq3Tables;
    }
    w.layers = try gpa.alloc(Layer, c.text.layers);
    w.attn_queries = try gpa.alloc(u64, c.text.layers);
    w.mlp_queries = try gpa.alloc(u64, c.text.layers);
    var l: Loader = .{ .w = &w, .arena = arena, .d = d, .io = io_opt, .dir = dir_opt, .world = world, .rank = rank };
    defer l.deinit(); // on error, before errdefer w.deinit frees the arena
    try weights.fill(&l, ck, c, p);
    try l.finish();
    return w;
}

/// A driver whose host-to-device copies land only when their event or the stream is synchronized.
const FakeCopies = struct {
    const t = std.testing;
    const abi = cuda.abi;
    var queue: [64]struct { dst: u64, src: [*]const u8, len: usize } = undefined;
    var issued: usize = 0;
    var landed: usize = 0;
    var marks: [8]usize = @splat(0);
    var events: usize = 0;
    var live_events: usize = 0;
    var hosts: [4]?[]align(16) u8 = @splat(null);
    var fail_at: ?usize = null;
    var fail_record = false;
    var fail_stream = false;
    var fail_context = false;
    var context_syncs: usize = 0;
    var allocs: [8]usize = @splat(0);
    var alloc_count: usize = 0;

    fn land(upto: usize) void {
        while (landed < upto) : (landed += 1) {
            const c = queue[landed];
            @memcpy(@as([*]u8, @ptrFromInt(c.dst))[0..c.len], c.src[0..c.len]);
        }
    }
    fn copy(dst: u64, src: ?*const anyopaque, len: usize, _: abi.Stream) callconv(.c) abi.Result {
        if (fail_at == issued) return abi.error_not_ready;
        queue[issued] = .{ .dst = dst, .src = @ptrCast(src.?), .len = len };
        issued += 1;
        return 0;
    }
    fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
        if (fail_stream) return abi.error_not_ready;
        land(issued);
        return 0;
    }
    fn contextSync() callconv(.c) abi.Result {
        context_syncs += 1;
        if (fail_context) return abi.error_not_ready;
        land(issued);
        return 0;
    }
    fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
        events += 1;
        live_events += 1;
        out.* = @ptrFromInt(events);
        return 0;
    }
    fn record(e: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        if (fail_record) return abi.error_not_ready;
        marks[@intFromPtr(e.?)] = issued;
        return 0;
    }
    fn eventSync(e: abi.Event) callconv(.c) abi.Result {
        land(marks[@intFromPtr(e.?)]);
        return 0;
    }
    fn eventDestroy(_: abi.Event) callconv(.c) abi.Result {
        live_events -= 1;
        return 0;
    }
    fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
        const slot = for (&hosts) |*h| (if (h.* == null) break h) else return abi.error_not_ready;
        const bytes = t.allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
        @memset(bytes, 0xa5); // pinned memory starts as garbage
        allocs[alloc_count] = len;
        alloc_count += 1;
        slot.* = bytes;
        out.* = bytes.ptr;
        return 0;
    }
    fn hostFree(p: ?*anyopaque) callconv(.c) abi.Result {
        for (&hosts) |*h| if (h.*) |bytes| if (@as(*anyopaque, bytes.ptr) == p.?) {
            t.allocator.free(bytes);
            h.* = null;
        };
        return 0;
    }
    fn liveHosts() usize {
        var n: usize = 0;
        for (hosts) |h| n += @intFromBool(h != null);
        return n;
    }
    fn init() cuda.Driver {
        issued = 0;
        landed = 0;
        events = 0;
        live_events = 0;
        fail_at = null;
        fail_record = false;
        fail_stream = false;
        fail_context = false;
        context_syncs = 0;
        alloc_count = 0;
        var d: cuda.Driver = undefined;
        d.api.cuMemcpyHtoDAsync_v2 = copy;
        d.api.cuStreamSynchronize = streamSync;
        d.api.cuCtxSynchronize = contextSync;
        d.api.cuEventCreate = eventCreate;
        d.api.cuEventRecord = record;
        d.api.cuEventSynchronize = eventSync;
        d.api.cuEventDestroy_v2 = eventDestroy;
        d.api.cuMemHostAlloc = hostAlloc;
        d.api.cuMemFreeHost = hostFree;
        return d;
    }
};

test "Mini CUDA weights: staged puts land every tensor byte, zero padding and whole windows" {
    const t = std.testing;
    var d = FakeCopies.init();
    const kept = cuda.copy_source.retained();
    const host = cuda.memory.usage(false).host;
    const lens = [_]usize{ 1, 13, 255, 256, 257, 0, 4096, 9000, 3, 700 };
    var device: [16384]u8 = @splat(0x5a);
    var src: [16384]u8 = undefined;
    for (&src, 0..) |*b, i| b.* = @truncate(i *% 131 +% 7);
    var w: Weights = undefined;
    w.bytes = 0;
    var l: Loader = .{ .w = &w, .arena = .{ .d = &d, .ptr = @intFromPtr(&device), .len = device.len, .borrowed = true }, .d = &d, .io = null, .dir = null, .stage_bytes = 4096 };
    var at: [lens.len]u64 = undefined;
    var from: usize = 0;
    for (lens, &at) |n, *p| {
        p.* = try l.put(src[from..][0..n]);
        from += n;
    }
    try t.expect(FakeCopies.landed < FakeCopies.issued); // copies are still in flight before finish
    try l.finish();
    try t.expectEqual(FakeCopies.issued, FakeCopies.landed); // finish itself proves the copies landed
    l.deinit();
    try t.expectEqual(std.math.divCeil(usize, l.used, 4096) catch unreachable, FakeCopies.issued);
    try t.expect(FakeCopies.issued < lens.len - 1);
    var tensor: [device.len]bool = @splat(false);
    from = 0;
    for (lens, at) |n, p| {
        const off = p - l.arena.ptr;
        try t.expectEqual(@as(u64, 0), off % 256);
        try t.expectEqualSlices(u8, src[from..][0..n], device[off..][0..n]);
        @memset(tensor[off..][0..n], true);
        from += n;
    }
    for (device[0..l.used], tensor[0..l.used]) |b, mine| if (!mine) try t.expectEqual(@as(u8, 0), b);
    try t.expect(std.mem.allEqual(u8, device[l.used..], 0x5a));
    try t.expectEqual(@as(usize, from), w.bytes);
    try t.expectEqual(@as(usize, 0), FakeCopies.liveHosts());
    try t.expectEqual(@as(usize, 0), FakeCopies.live_events);
    try t.expectEqual(kept, cuda.copy_source.retained());
    try t.expectEqual(host, cuda.memory.usage(false).host);
}

test "Mini CUDA weights: a refused staged copy fails the put and frees both windows" {
    const t = std.testing;
    var d = FakeCopies.init();
    const kept = cuda.copy_source.retained();
    const host = cuda.memory.usage(false).host;
    var device: [4096]u8 = @splat(0);
    const src: [3000]u8 = @splat(0x3c);
    var w: Weights = undefined;
    w.bytes = 0;
    var l: Loader = .{ .w = &w, .arena = .{ .d = &d, .ptr = @intFromPtr(&device), .len = device.len, .borrowed = true }, .d = &d, .io = null, .dir = null, .stage_bytes = 1024 };
    FakeCopies.fail_at = 1;
    try t.expectError(error.NotReady, l.put(&src));
    l.deinit();
    try t.expectEqual(@as(usize, 1), FakeCopies.issued);
    try t.expectEqual(FakeCopies.issued, FakeCopies.landed);
    try t.expectEqual(@as(usize, 0), FakeCopies.liveHosts());
    try t.expectEqual(@as(usize, 0), FakeCopies.live_events);
    try t.expectEqual(kept, cuda.copy_source.retained());
    try t.expectEqual(host, cuda.memory.usage(false).host);
}

fn fakeLoader(d: *cuda.Driver, w: *Weights, device: []u8, stage_bytes: usize) Loader {
    w.bytes = 0;
    return .{ .w = w, .arena = .{ .d = d, .ptr = @intFromPtr(device.ptr), .len = device.len, .borrowed = true }, .d = d, .io = null, .dir = null, .stage_bytes = stage_bytes };
}

test "Mini CUDA weights: a copy whose event and stream both fail is drained through the context before teardown ends" {
    const t = std.testing;
    var d = FakeCopies.init();
    const kept = cuda.copy_source.retained();
    const host = cuda.memory.usage(false).host;
    var device: [4096]u8 = @splat(0);
    const src: [3000]u8 = @splat(0x3c);
    var w: Weights = undefined;
    var l = fakeLoader(&d, &w, &device, 1024);
    FakeCopies.fail_record = true;
    FakeCopies.fail_stream = true;
    try t.expectError(error.NotReady, l.put(&src));
    try t.expectEqual(@as(usize, 1), FakeCopies.issued);
    try t.expectEqual(@as(usize, 0), FakeCopies.landed);
    l.deinit();
    try t.expectEqual(@as(usize, 1), FakeCopies.context_syncs);
    try t.expectEqual(FakeCopies.issued, FakeCopies.landed);
    try t.expect(std.mem.allEqual(u8, device[0..1024], 0x3c));
    try t.expectEqual(@as(usize, 0), FakeCopies.liveHosts());
    try t.expectEqual(@as(usize, 0), FakeCopies.live_events);
    try t.expectEqual(kept, cuda.copy_source.retained());
    try t.expectEqual(host, cuda.memory.usage(false).host);
}

test "Mini CUDA weights: a put during wrapper capture is refused before any pinned window or copy" {
    const t = std.testing;
    var d = FakeCopies.init();
    var device: [4096]u8 = @splat(0);
    const src: [300]u8 = @splat(0x11);
    var w: Weights = undefined;
    var l = fakeLoader(&d, &w, &device, 1024);
    const s = cuda.Stream.borrowed(&d, null);
    try cuda.copy_source.captureBegin(s, .thread_local);
    const got = l.put(&src);
    cuda.copy_source.captureEnd(s);
    l.deinit();
    try t.expectError(error.UnownedCaptureSource, got);
    try t.expectEqual(@as(usize, 0), FakeCopies.alloc_count);
    try t.expectEqual(@as(usize, 0), FakeCopies.issued);
}

test "Mini CUDA weights: a quarantined source makes the next put recover the context before staging" {
    const t = std.testing;
    var d = FakeCopies.init();
    const kept = cuda.copy_source.retained();
    const host = cuda.memory.usage(false).host;
    var device: [4096]u8 = @splat(0);
    const src: [300]u8 = @splat(0x22);
    var w: Weights = undefined;
    cuda.copy_source.retainPinned(&d, try cuda.HostBuffer.alloc(&d, 64), cuda.Stream.borrowed(&d, null));
    try t.expectEqual(kept + 1, cuda.copy_source.retained());
    FakeCopies.fail_context = true;
    var refused = fakeLoader(&d, &w, &device, 1024);
    try t.expectError(error.NotReady, refused.put(&src));
    refused.deinit();
    try t.expectEqual(@as(usize, 1), FakeCopies.context_syncs);
    try t.expectEqual(@as(usize, 1), FakeCopies.alloc_count); // only the quarantined buffer
    try t.expectEqual(@as(usize, 0), FakeCopies.issued);
    FakeCopies.fail_context = false;
    var l = fakeLoader(&d, &w, &device, 1024);
    const p = try l.put(&src);
    try t.expectEqual(@as(usize, 2), FakeCopies.context_syncs);
    try t.expectEqual(kept, cuda.copy_source.retained());
    try l.finish();
    l.deinit();
    try t.expectEqualSlices(u8, &src, device[p - l.arena.ptr ..][0..src.len]);
    try t.expectEqual(@as(usize, 0), FakeCopies.liveHosts());
    try t.expectEqual(host, cuda.memory.usage(false).host);
}

test "Mini CUDA weights: pinned windows never outgrow the arena they fill" {
    const t = std.testing;
    var d = FakeCopies.init();
    var device: [10000]u8 = @splat(0);
    var src: [9000]u8 = undefined;
    for (&src, 0..) |*b, i| b.* = @truncate(i *% 29 +% 3);
    var w: Weights = undefined;
    var l = fakeLoader(&d, &w, &device, 8192);
    _ = try l.put(&src);
    try l.finish();
    l.deinit();
    // the second window covers the last 1808 arena bytes, so it takes only the 4 KiB floor
    try t.expectEqualSlices(usize, &.{ 8192, 4096 }, FakeCopies.allocs[0..FakeCopies.alloc_count]);
    try t.expectEqualSlices(u8, &src, device[0..src.len]);
    var tiny: [300]u8 = @splat(0);
    var small = fakeLoader(&d, &w, &tiny, 64 << 20);
    _ = try small.put(src[0..13]);
    try small.finish();
    small.deinit();
    try t.expectEqual(@as(usize, 4096), FakeCopies.allocs[FakeCopies.alloc_count - 1]);
    try t.expectEqualSlices(u8, src[0..13], tiny[0..13]);
}
