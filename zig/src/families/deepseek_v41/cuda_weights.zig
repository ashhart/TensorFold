//! CUDA device resources adapt the one shared named checkpoint representation.
const std = @import("std");
const cuda = @import("cuda");
const named = @import("named.zig");
const stacks = @import("ex_stacks.zig");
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
    map: std.StringHashMapUnmanaged(Tensor) = .empty,
    bytes: usize = 0,
    digest: bool = true,
    pair_stacks: ?bool = null,
    driver: ?*const cuda.Driver = null,
    source: cuda.copy_source.Stage = .{},
    dirty: bool = false,
    poisoned: bool = false,
    engram_wkv_fp8: bool = false,
    engram_quant_fn: ?cuda.Function = null,
    fn finish(w: *Weights) !void {
        if (w.dirty) try w.driver.?.synchronize();
        w.dirty = false;
        try w.source.close();
    }
    /// Failure leaves every owner intact. The caller must retain Weights and Driver and retry close after recovery.
    pub fn close(w: *Weights) !void {
        try w.finish();
        for (w.bufs.items) |*buf| buf.free();
        w.bufs.deinit(w.gpa);
        var keys = w.map.keyIterator();
        while (keys.next()) |key| w.gpa.free(key.*);
        w.map.deinit(w.gpa);
        w.* = undefined;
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
        try w.finish();
    }
    fn isEngramWkvFp8(w: *const Weights, n: named.Named) bool {
        if (!w.engram_wkv_fp8 or w.engram_quant_fn == null) return false;
        if (n.kind != .f32 or n.rank != 2) return false;
        if (!@import("dsv41_kernels").engram_fp8.isEngramWkvPlain(n.name)) return false;
        if (n.shape[0] == 0 or n.shape[1] == 0 or (n.shape[1] & 31) != 0) return false;
        return n.bytes.len == n.shape[0] * n.shape[1] * @sizeOf(f32);
    }
    fn devLen(w: *const Weights, n: named.Named) usize {
        return if (w.isEngramWkvFp8(n)) @import("dsv41_kernels").engram_fp8.packedBytes(n.shape[0], n.shape[1]) else n.bytes.len;
    }
    fn transfer(w: *Weights, d: *const cuda.Driver, items: []const named.Named) !void {
        var total: usize = 0;
        for (items, 0..) |n, i| {
            if (w.map.contains(n.name)) return error.DuplicateWeight;
            for (items[0..i]) |old| if (std.mem.eql(u8, old.name, n.name)) return error.DuplicateWeight;
            total = try std.math.add(usize, total, w.devLen(n));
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
            const dlen = w.devLen(n);
            const dkind: named.Kind = if (w.isEngramWkvFp8(n)) .u8 else n.kind;
            w.map.putAssumeCapacity(keys[i], .{ .ptr = buf.ptr + offset, .len = dlen, .kind = dkind, .sha256 = sha, .shape = n.shape, .rank = n.rank });
            offset += dlen;
        }
        w.bytes = held;
        published = true;
        offset = 0;
        for (items) |n| {
            if (w.isEngramWkvFp8(n)) {
                try @import("dsv41_kernels").engram_fp8.uploadQuantized(d, &w.source, &w.dirty, w.engram_quant_fn.?, n.bytes, buf.ptr + offset, n.shape[0], n.shape[1], @import("host_stage.zig").upload_chunk);
                offset += w.devLen(n);
            } else {
                var from: usize = 0;
                while (from < n.bytes.len) {
                    const len = @min(n.bytes.len - from, @import("host_stage.zig").upload_chunk);
                    const copy = try w.source.take(d, len);
                    @memcpy(copy, n.bytes[from..][0..len]);
                    w.dirty = true;
                    try w.source.copyTo(buf, offset + from, .{ .d = d, .handle = null });
                    from += len;
                }
                offset += n.bytes.len;
            }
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
    var b: named.Builder = .{ .gpa = w.gpa, .io = io, .pack = pack };
    defer b.deinit();
    try @import("cuda_load_prefetch.zig").all(&b, plan, cfg, try @import("core").checkpoint_read_ahead.optInReaders());
    try w.upload(d, &b);
    @import("core").checkpoint.cache.files(io, pack.dir, pack.files.items);
}
fn admitGroup(pack: *const @import("pack.zig").Pack, io: std.Io, group: @import("plan.zig").GroupPlan) !void {
    if (group.form != .exl3) return; // release forms: dtypes, shapes and 32-blocks checked when planned (plan_release.zig)
    try admitWidth(try pack.codebook(io, group.prefix), group.form.exl3.part.group.k2());
    if (std.mem.indexOfScalar(u32, &cuda.qlinear.block.dense.linear_k2s, group.form.exl3.part.group.k2()) == null)
        return error.UnsupportedCudaWidth;
}

pub fn admitPlan(io: std.Io, cfg: *const @import("config.zig").Config, pack: *const @import("pack.zig").Pack, plan: *const @import("plan.zig").Plan) !void {
    try cfg.validateRelease();
    if (plan.leftovers.len != 0 or pack.missing != 0) return error.UnclaimedTensor;
    for (plan.layers) |layer| {
        for (layer.groups) |group| try admitGroup(pack, io, group);
        for (layer.experts) |projection| switch (projection.form) {
            .exl3 => |x| for (x.prefixes, x.parts) |prefix, part| {
                try admitWidth(try pack.codebook(io, prefix), part.group.k2());
                try admitExpertWidths(part.group.k2(), part.group.k2());
            },
            .mxfp4, .tfq6 => {},
        };
    }
    if (plan.head) |group| try admitGroup(pack, io, group);
    if (plan.dspark) |draft| try admitGroup(pack, io, draft.main_proj);
}
