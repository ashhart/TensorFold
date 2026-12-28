//! Shared KV cache slot geometry, buffer allocation, and residency helpers for Metal families.
const std = @import("std");
const types = @import("types.zig");
const device_mod = @import("device.zig");
const residency_mod = @import("residency.zig");
const resident_fields = @import("resident_fields.zig");

const Root = @This();

const RealMetal = struct {
    pub const ResourceOptions = types.ResourceOptions;
    pub const Device = device_mod.Device;
    pub const Buffer = device_mod.Buffer;
    pub const ResidencySet = residency_mod.ResidencySet;
};

/// Round `capacity` up to whole `align_keys`-key blocks so tile reads stay inside a layer.
pub fn alignedSlots(capacity: usize, align_keys: usize) usize {
    return std.mem.alignForward(usize, capacity, align_keys);
}

/// Power-of-two decode attention block size targeting `target_blocks`, clamped to `[min_chunk, max_chunk]`.
pub fn decodeChunk(capacity: usize, target_blocks: usize, min_chunk: usize, max_chunk: usize) usize {
    const need = std.math.divCeil(usize, @max(capacity, 1), target_blocks) catch unreachable;
    const pow2 = std.math.ceilPowerOfTwo(usize, need) catch max_chunk;
    return std.math.clamp(pow2, min_chunk, max_chunk);
}

/// Sum byte counts for a scratch buffer layout table.
pub fn sumBytes(sizes: []const usize) usize {
    var total: usize = 0;
    for (sizes) |n| total += n;
    return total;
}

/// Parameterized KV cache helpers bound to Metal module `M` (real `metal` or recording stub).
pub fn For(comptime M: type) type {
    const Fields = resident_fields.Fields(M);
    return struct {
        const Ns = @This();
        pub const alignedSlots = Root.alignedSlots;
        pub const decodeChunk = Root.decodeChunk;
        pub const sumBytes = Root.sumBytes;

        /// Last tapped rows captured for a stream (`[start, start + rows)` at `off` in `buf`).
        pub const Tap = struct {
            buf: ?M.Buffer = null,
            off: usize = 0,
            start: u64 = 0,
            rows: usize = 0,
        };

        /// Private KV cache buffer paired with shared last-row logits buffer.
        pub const KvPair = struct {
            kv: M.Buffer,
            logits: M.Buffer,
        };

        /// Allocate private `kv` and shared `logits` buffers (minimum 16 B each), rolling back `kv` on failure.
        pub fn allocKvLogits(device: M.Device, kv_bytes: usize, logits_bytes: usize) !Ns.KvPair {
            const kv = try device.buffer(@max(kv_bytes, 16), M.ResourceOptions.private);
            errdefer kv.deinit();
            const logits = try device.buffer(@max(logits_bytes, 16), M.ResourceOptions.shared);
            return .{ .kv = kv, .logits = logits };
        }

        /// Rebind all direct buffer fields of `self` from `self.follow` to `hook`.
        pub fn setResident(self: anytype, hook: ?M.ResidencySet.Follow) void {
            if (self.follow) |f| Fields.apply(self, f, false);
            self.follow = hook;
            if (hook) |f| Fields.apply(self, f, true);
        }

        /// Allocate every named buffer field in `out` with `sizes`, freeing earlier fields on failure.
        pub fn initFields(
            comptime fields: []const []const u8,
            out: anytype,
            device: M.Device,
            sizes: [fields.len]usize,
            opts: usize,
        ) !void {
            @setEvalBranchQuota(10000);
            var made: usize = 0;
            errdefer inline for (fields, 0..) |f, i| {
                if (i < made) @field(out.*, f).deinit();
            };
            inline for (fields, 0..) |f, i| {
                @field(out.*, f) = try device.buffer(sizes[i], opts);
                made += 1;
            }
        }

        /// Deinitialize every named buffer field in `s`.
        pub fn deinitFields(comptime fields: []const []const u8, s: anytype) void {
            @setEvalBranchQuota(10000);
            inline for (fields) |f| @field(s.*, f).deinit();
        }

        /// Allocate `count` equal-sized buffers in a slice, freeing earlier entries and the slice on failure.
        pub fn initSlice(
            gpa: std.mem.Allocator,
            device: M.Device,
            count: usize,
            bytes: usize,
            opts: usize,
        ) ![]M.Buffer {
            const bufs = try gpa.alloc(M.Buffer, count);
            var built: usize = 0;
            errdefer {
                for (bufs[0..built]) |b| b.deinit();
                gpa.free(bufs);
            }
            while (built < count) : (built += 1) {
                bufs[built] = try device.buffer(bytes, opts);
            }
            return bufs;
        }

        /// Deinitialize every buffer in `bufs` and free the slice itself.
        pub fn deinitSlice(gpa: std.mem.Allocator, bufs: []M.Buffer) void {
            for (bufs) |b| b.deinit();
            gpa.free(bufs);
        }
    };
}

const Default = For(RealMetal);
pub const Tap = Default.Tap;
pub const KvPair = Default.KvPair;
pub const allocKvLogits = Default.allocKvLogits;
pub const setResident = Default.setResident;
pub const initFields = Default.initFields;
pub const deinitFields = Default.deinitFields;
pub const initSlice = Default.initSlice;
pub const deinitSlice = Default.deinitSlice;

const TestMetal = struct {
    pub const ResourceOptions = struct {
        pub const shared: usize = 0;
        pub const private: usize = 1;
    };

    pub const Buffer = struct {
        id: usize,
        bytes: usize,
        opts: usize,
        state: *State,

        pub fn deinit(b: Buffer) void {
            b.state.deinits += 1;
        }
    };

    pub const State = struct {
        next_id: usize = 1,
        allocs: usize = 0,
        deinits: usize = 0,
        fail_at: ?usize = null,
        joins: usize = 0,
        leaves: usize = 0,
    };

    pub const Device = struct {
        state: *State,

        pub fn buffer(d: Device, len: usize, opts: usize) !Buffer {
            const idx = d.state.allocs;
            if (d.state.fail_at) |f| if (idx == f) return error.OutOfMemory;
            d.state.allocs += 1;
            const id = d.state.next_id;
            d.state.next_id += 1;
            return .{ .id = id, .bytes = len, .opts = opts, .state = d.state };
        }
    };

    pub const ResidencySet = struct {
        pub const Follow = struct {
            ctx: *anyopaque,
            join: *const fn (*anyopaque, Buffer) void,
            leave: *const fn (*anyopaque, Buffer) void,
        };
    };
};

fn testJoin(ctx: *anyopaque, b: TestMetal.Buffer) void {
    const st: *TestMetal.State = @ptrCast(@alignCast(ctx));
    st.joins += 1;
    _ = b;
}

fn testLeave(ctx: *anyopaque, b: TestMetal.Buffer) void {
    const st: *TestMetal.State = @ptrCast(@alignCast(ctx));
    st.leaves += 1;
    _ = b;
}

test "kv_cache slot alignment, decode chunking, and byte summing" {
    try std.testing.expectEqual(@as(usize, 0), alignedSlots(0, 64));
    try std.testing.expectEqual(@as(usize, 64), alignedSlots(1, 64));
    try std.testing.expectEqual(@as(usize, 2560), alignedSlots(2560, 64));
    try std.testing.expectEqual(@as(usize, 128), alignedSlots(1, 128));
    try std.testing.expectEqual(@as(usize, 32), decodeChunk(0, 512, 32, 2048));
    try std.testing.expectEqual(@as(usize, 32), decodeChunk(4096, 512, 32, 2048));
    try std.testing.expectEqual(@as(usize, 1024), decodeChunk(524288, 512, 32, 2048));
    try std.testing.expectEqual(@as(usize, 512), decodeChunk(524288, 512, 32, 512));
    try std.testing.expectEqual(@as(usize, 256), decodeChunk(4096, 128, 256, 2048));
    try std.testing.expectEqual(@as(usize, 2048), decodeChunk(1 << 22, 128, 256, 2048));
    try std.testing.expectEqual(@as(usize, 330), sumBytes(&.{ 10, 20, 300 }));
}

test "kv_cache allocKvLogits enforces 16 B minimum and rolls back kv on failure" {
    const Helper = For(TestMetal);
    var st: TestMetal.State = .{};
    const dev: TestMetal.Device = .{ .state = &st };

    const pair = try Helper.allocKvLogits(dev, 0, 4);
    try std.testing.expectEqual(@as(usize, 16), pair.kv.bytes);
    try std.testing.expectEqual(TestMetal.ResourceOptions.private, pair.kv.opts);
    try std.testing.expectEqual(@as(usize, 16), pair.logits.bytes);
    try std.testing.expectEqual(TestMetal.ResourceOptions.shared, pair.logits.opts);
    pair.kv.deinit();
    pair.logits.deinit();
    try std.testing.expectEqual(@as(usize, 2), st.deinits);

    st = .{ .fail_at = 1 };
    try std.testing.expectError(error.OutOfMemory, Helper.allocKvLogits(dev, 64, 64));
    try std.testing.expectEqual(@as(usize, 1), st.allocs);
    try std.testing.expectEqual(@as(usize, 1), st.deinits);
}

test "kv_cache initFields/deinitFields and initSlice/deinitSlice roll back partial allocations" {
    const Helper = For(TestMetal);
    const names = [_][]const u8{ "a", "b", "c" };
    const Holder = struct { a: TestMetal.Buffer, b: TestMetal.Buffer, c: TestMetal.Buffer };

    var st: TestMetal.State = .{ .fail_at = 2 };
    const dev: TestMetal.Device = .{ .state = &st };
    var h: Holder = undefined;
    try std.testing.expectError(error.OutOfMemory, Helper.initFields(&names, &h, dev, .{ 16, 32, 64 }, TestMetal.ResourceOptions.shared));
    try std.testing.expectEqual(@as(usize, 2), st.allocs);
    try std.testing.expectEqual(@as(usize, 2), st.deinits);

    st = .{};
    try Helper.initFields(&names, &h, dev, .{ 16, 32, 64 }, TestMetal.ResourceOptions.shared);
    try std.testing.expectEqual(@as(usize, 32), h.b.bytes);
    Helper.deinitFields(&names, &h);
    try std.testing.expectEqual(@as(usize, 3), st.deinits);

    st = .{ .fail_at = 2 };
    try std.testing.expectError(error.OutOfMemory, Helper.initSlice(std.testing.allocator, dev, 4, 256, TestMetal.ResourceOptions.private));
    try std.testing.expectEqual(@as(usize, 2), st.allocs);
    try std.testing.expectEqual(@as(usize, 2), st.deinits);

    st = .{};
    const bufs = try Helper.initSlice(std.testing.allocator, dev, 3, 256, TestMetal.ResourceOptions.private);
    try std.testing.expectEqual(@as(usize, 3), bufs.len);
    Helper.deinitSlice(std.testing.allocator, bufs);
    try std.testing.expectEqual(@as(usize, 3), st.deinits);
}

test "kv_cache setResident rebinds direct buffer fields cleanly" {
    const Helper = For(TestMetal);
    const Owner = struct {
        kv: TestMetal.Buffer,
        logits: TestMetal.Buffer,
        extra: ?TestMetal.Buffer = null,
        follow: ?TestMetal.ResidencySet.Follow = null,
    };
    var st: TestMetal.State = .{};
    const dev: TestMetal.Device = .{ .state = &st };
    const pair = try Helper.allocKvLogits(dev, 64, 32);
    var owner: Owner = .{ .kv = pair.kv, .logits = pair.logits, .extra = try dev.buffer(16, TestMetal.ResourceOptions.private) };
    defer {
        Helper.setResident(&owner, null);
        owner.extra.?.deinit();
        owner.logits.deinit();
        owner.kv.deinit();
    }
    const h1: TestMetal.ResidencySet.Follow = .{ .ctx = &st, .join = testJoin, .leave = testLeave };
    const h2: TestMetal.ResidencySet.Follow = .{ .ctx = &st, .join = testJoin, .leave = testLeave };

    Helper.setResident(&owner, h1);
    try std.testing.expectEqual(@as(usize, 3), st.joins);
    try std.testing.expectEqual(@as(usize, 0), st.leaves);

    Helper.setResident(&owner, h2);
    try std.testing.expectEqual(@as(usize, 6), st.joins);
    try std.testing.expectEqual(@as(usize, 3), st.leaves);

    Helper.setResident(&owner, null);
    try std.testing.expectEqual(@as(usize, 6), st.joins);
    try std.testing.expectEqual(@as(usize, 6), st.leaves);
}
