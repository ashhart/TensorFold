//! CUDA device resources adapt the one shared named checkpoint representation.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const named = @import("named.zig");
const stacks = @import("ex_stacks.zig");
pub const Mapped = []align(std.heap.page_size_min) u8;
pub const Tensor = struct {
    ptr: u64,
    len: usize,
    kind: named.Kind,
    sha256: [32]u8,
    shape: [4]usize = @splat(1),
    rank: u8 = 0,
    pub fn dims(t: *const Tensor) []const usize {
        return t.shape[0..t.rank];
    }
};
pub const Weights = struct {
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    mmaps: std.ArrayList(Mapped) = .empty,
    map: std.StringHashMapUnmanaged(Tensor) = .empty,
    bytes: usize = 0,
    digest: bool = true,
    non_bos_guard: bool = false,
    pair_stacks: ?bool = null,
    driver: ?*const cuda.Driver = null,
    sources: [2]cuda.copy_source.Stage = .{ .{}, .{} },
    slot: u1 = 0,
    pipeline: bool = false,
    dirty: bool = false,
    poisoned: bool = false,
    pub fn finish(w: *Weights) !void {
        if (w.dirty) try w.driver.?.synchronize();
        w.dirty = false;
        var first_err: ?anyerror = null;
        for (&w.sources) |*s| s.close() catch |e| if (first_err == null) {
            first_err = e;
        };
        w.slot = 0;
        if (first_err) |e| return e;
    }
    /// Failure leaves every owner intact. The caller must retain Weights and Driver and retry close after recovery.
    pub fn close(w: *Weights) !void {
        try w.finish();
        for (w.bufs.items) |*buf| buf.free();
        w.bufs.deinit(w.gpa);
        if (comptime builtin.os.tag != .windows) {
            for (w.mmaps.items) |m| std.posix.munmap(m);
        }
        w.mmaps.deinit(w.gpa);
        var keys = w.map.keyIterator();
        while (keys.next()) |key| w.gpa.free(key.*);
        w.map.deinit(w.gpa);
        w.* = undefined;
    }

    /// Registers an ATS-accessible read-only file mapping (unmapped on close; does not add to device bytes).
    pub fn addMapped(w: *Weights, name: []const u8, kind: named.Kind, shape: []const usize, ptr: u64, len: usize, mapped: Mapped) !void {
        if (w.poisoned) return error.UploadPoisoned;
        if (w.map.contains(name)) return error.DuplicateWeight;
        try w.map.ensureUnusedCapacity(w.gpa, 1);
        try w.mmaps.ensureUnusedCapacity(w.gpa, 1);
        const key = try w.gpa.dupe(u8, name);
        var dims: [4]usize = @splat(1);
        @memcpy(dims[0..shape.len], shape);
        w.mmaps.appendAssumeCapacity(mapped);
        w.map.putAssumeCapacity(key, .{ .ptr = ptr, .len = len, .kind = kind, .sha256 = @splat(0), .shape = dims, .rank = @intCast(shape.len) });
    }
    /// A failure closes admission. Host copy sources and device buffers remain owned until a successful drain.
    pub fn upload(w: *Weights, d: *const cuda.Driver, b: *const named.Builder) !void {
        if (w.poisoned) return error.UploadPoisoned;
        if (w.driver != null and w.driver.? != d) return error.WrongDriver;
        w.driver = d;
        errdefer {
            w.poisoned = true;
            w.finish() catch {};
        }
        var paired: std.AutoHashMapUnmanaged(usize, void) = .empty;
        defer paired.deinit(w.gpa);
        try paired.ensureTotalCapacity(w.gpa, @intCast(b.out.items.len));
        if (w.pair_stacks orelse try stacks.enabled()) {
            const names = try w.gpa.alloc([]const u8, b.out.items.len);
            defer w.gpa.free(names);
            const lengths = try w.gpa.alloc(usize, b.out.items.len);
            defer w.gpa.free(lengths);
            for (b.out.items, names, lengths) |n, *name, *len| {
                name.* = n.name;
                len.* = n.bytes.len;
            }
            const pairs = try stacks.pairs(w.gpa, names, lengths);
            defer w.gpa.free(pairs);
            for (pairs) |pair| {
                if (paired.contains(pair[0]) or paired.contains(pair[1])) return error.DuplicateWeight;
                try w.transfer(d, &.{ b.out.items[pair[0]], b.out.items[pair[1]] });
                paired.putAssumeCapacity(pair[0], {});
                paired.putAssumeCapacity(pair[1], {});
            }
        }
        for (b.out.items, 0..) |n, i| if (!paired.contains(i)) {
            try w.transfer(d, &.{n});
        };
        if (w.non_bos_guard) for (b.out.items) |n| {
            var image: [2 * @import("non_bos_guard.zig").experts]f32 align(16) = undefined;
            var key: [96]u8 = undefined;
            if (try @import("cuda_non_bos_guard.zig").bias(n, &image, &key)) |guarded|
                try w.transfer(d, &.{guarded});
        };
        if (!w.pipeline) try w.finish();
    }
    fn transfer(w: *Weights, d: *const cuda.Driver, items: []const named.Named) !void {
        var total: usize = 0;
        for (items, 0..) |n, i| {
            if (w.map.contains(n.name)) return error.DuplicateWeight;
            for (items[0..i]) |old| if (std.mem.eql(u8, old.name, n.name)) return error.DuplicateWeight;
            total = try std.math.add(usize, total, n.bytes.len);
        }
        const held = try std.math.add(usize, w.bytes, total);
        try w.map.ensureUnusedCapacity(w.gpa, @intCast(items.len));
        try w.bufs.ensureUnusedCapacity(w.gpa, 1);
        var keys: [2][]u8 = undefined;
        var made: usize = 0;
        var published = false;
        errdefer if (!published) {
            for (keys[0..made]) |key| w.gpa.free(key);
        };
        for (items, 0..) |n, i| {
            keys[i] = try w.gpa.dupe(u8, n.name);
            made += 1;
        }
        const buf = try cuda.DeviceBuffer.alloc(d, total);
        w.bufs.appendAssumeCapacity(buf);
        var offset: usize = 0;
        for (items, 0..) |n, i| {
            var sha: [32]u8 = @splat(0);
            if (w.digest) std.crypto.hash.sha2.Sha256.hash(n.bytes, &sha, .{});
            w.map.putAssumeCapacity(keys[i], .{ .ptr = buf.ptr + offset, .len = n.bytes.len, .kind = n.kind, .sha256 = sha, .shape = n.shape, .rank = n.rank });
            offset += n.bytes.len;
        }
        w.bytes = held;
        published = true;
        offset = 0;
        for (items) |n| {
            var from: usize = 0;
            while (from < n.bytes.len) {
                const len = @min(n.bytes.len - from, @import("host_stage.zig").upload_chunk);
                const s = &w.sources[if (w.pipeline) w.slot else 0];
                const copy = try s.take(d, len);
                @memcpy(copy, n.bytes[from..][0..len]);
                w.dirty = true;
                try s.copyTo(buf, offset + from, .{ .d = d, .handle = null });
                if (w.pipeline) w.slot ^= 1;
                from += len;
            }
            offset += n.bytes.len;
        }
    }
    pub fn get(w: *const Weights, name: []const u8) ?Tensor {
        return if (w.poisoned) null else w.map.get(name);
    }
};

pub fn admitWidth(book: @import("core").exl3_load.Codebook, halves: u32) !void {
    if (book != .mul1) return error.UnsupportedCudaCodebook;
    if (cuda.exl3.variantIndex(halves, .mul1, 4) == null) return error.UnsupportedCudaWidth;
}

pub fn admitExpertWidths(lo: u32, hi: u32) !void {
    if (lo > hi) return error.UnsupportedCudaExpertWidth;
    admitWidth(.mul1, lo) catch return error.UnsupportedCudaExpertWidth;
    admitWidth(.mul1, hi) catch return error.UnsupportedCudaExpertWidth;
    _ = @import("block.zig").k2Range(lo, hi) catch return error.UnsupportedCudaExpertWidth;
}

// This adapter executes the chain's mul1 tiled route. The shared loader still represents all T20 codebooks.
pub fn load(w: *Weights, d: *const cuda.Driver, io: std.Io, cfg: *const @import("config.zig").Config, pack: *const @import("pack.zig").Pack, plan: *const @import("plan.zig").Plan) !void {
    try admitPlan(io, cfg, pack, plan);
    const readers = try @import("core").checkpoint_read_ahead.readers();
    const prefetch = if (@import("core").direct_io.enabled()) 0 else readers;
    var b: named.Builder = .{ .gpa = w.gpa, .io = io, .pack = pack, .readers = if (readers > 0) @min(readers, 8) else 8 };
    defer b.deinit();
    try @import("cuda_load_prefetch.zig").all(&b, plan, cfg, prefetch);
    try w.upload(d, &b);
    @import("core").checkpoint.cache.files(io, pack.dir, pack.files.items);
}
fn admitGroup(pack: *const @import("pack.zig").Pack, io: std.Io, group: @import("plan.zig").GroupPlan, scratch: *@import("pack_read.zig").Scratch, scratch_gpa: std.mem.Allocator) !void {
    if (group.form != .exl3) return; // release forms: dtypes, shapes and 32-blocks checked when planned (plan_release.zig)
    try admitWidth(try pack.codebookScratch(io, group.prefix, scratch, scratch_gpa), group.form.exl3.part.group.k2());
    if (std.mem.indexOfScalar(u32, &cuda.qlinear.block.dense.linear_k2s, group.form.exl3.part.group.k2()) == null)
        return error.UnsupportedCudaWidth;
}

fn admitExpertsParallel(io: std.Io, pack: *const @import("pack.zig").Pack, layers: []const @import("plan.zig").LayerPlan) !void {
    const reads = @import("pack_read.zig");
    const Ctx = struct {
        io: std.Io,
        pack: *const @import("pack.zig").Pack,
        layers: []const @import("plan.zig").LayerPlan,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        err_lock: std.atomic.Mutex = .unlocked,
        first_err: ?anyerror = null,

        fn record(self: *@This(), err: anyerror) void {
            self.failed.store(true, .release);
            while (!self.err_lock.tryLock()) std.atomic.spinLoopHint();
            defer self.err_lock.unlock();
            if (self.first_err == null) self.first_err = err;
        }

        fn run(self: *@This()) void {
            var scratch: reads.Scratch = .{};
            defer scratch.deinit(std.heap.page_allocator);
            while (!self.failed.load(.acquire)) {
                const li = self.next.fetchAdd(1, .monotonic);
                if (li >= self.layers.len) break;
                for (self.layers[li].experts) |projection| switch (projection.form) {
                    .exl3 => |x| for (x.prefixes, x.parts) |prefix, part| {
                        if (self.failed.load(.acquire)) return;
                        const cb = self.pack.codebookScratch(self.io, prefix, &scratch, std.heap.page_allocator) catch |e| {
                            self.record(e);
                            return;
                        };
                        admitWidth(cb, part.group.k2()) catch |e| {
                            self.record(e);
                            return;
                        };
                        admitExpertWidths(part.group.k2(), part.group.k2()) catch |e| {
                            self.record(e);
                            return;
                        };
                    },
                    .mxfp4, .tfq6 => {},
                };
            }
        }
    };
    var ctx: Ctx = .{ .io = io, .pack = pack, .layers = layers };
    const nw: usize = @min(@as(usize, 8), layers.len);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |thr| thr.join();
    for (0..nw) |i| {
        threads[i] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch |e| {
            ctx.record(e);
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |thr| thr.join();
    spawned = 0;
    if (ctx.first_err) |e| return e;
}

pub fn admitPlan(io: std.Io, cfg: *const @import("config.zig").Config, pack: *const @import("pack.zig").Pack, plan: *const @import("plan.zig").Plan) !void {
    try cfg.validateRelease();
    if (plan.leftovers.len != 0 or pack.missing != 0) return error.UnclaimedTensor;
    var scratch: @import("pack_read.zig").Scratch = .{};
    defer scratch.deinit(std.heap.page_allocator);
    for (plan.layers) |layer| {
        for (layer.groups) |group| try admitGroup(pack, io, group, &scratch, std.heap.page_allocator);
    }
    if (plan.layers.len >= 4 and pack.bound == null and pack.handles.items.len > 0) {
        try admitExpertsParallel(io, pack, plan.layers);
    } else {
        for (plan.layers) |layer| {
            for (layer.experts) |projection| switch (projection.form) {
                .exl3 => |x| for (x.prefixes, x.parts) |prefix, part| {
                    try admitWidth(try pack.codebookScratch(io, prefix, &scratch, std.heap.page_allocator), part.group.k2());
                    try admitExpertWidths(part.group.k2(), part.group.k2());
                },
                .mxfp4, .tfq6 => {},
            };
        }
    }
    if (plan.head) |group| try admitGroup(pack, io, group, &scratch, std.heap.page_allocator);
    if (plan.dspark) |draft| try admitGroup(pack, io, draft.main_proj, &scratch, std.heap.page_allocator);
}
