//! Metal bindings for Qwen4's per-layer TFP6 expert sidecars. The shared expert uses the last slot.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const core = @import("core");
const format = core.tfq6_format;
const layout = core.tfq6_moe_layout;

const projections = 3;
const expert_count = moe.experts + 1;
const descriptor_bytes = projections * expert_count * @sizeOf(ExpertDesc);
pub const shared_id = moe.experts;
pub const Projection = enum(usize) { gate, up, down };

// Matches Tfq6ExpertDesc in TensorFold's TFQ6 Metal kernels (E717).
pub const ExpertDesc = extern struct {
    word_off: u64,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    rate_x2: u32,
    flags: u32,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ExpertDesc) != 40) @compileError("Metal TFP6 descriptor ABI changed");
}

pub fn descriptor(m: *align(1) const format.Tfp6TensorMeta) !ExpertDesc {
    if (!m.hasA8()) return error.Qwen4Tfq6ExpectedA8;
    if (m.isMixed() or m.r != m.origR() or m.c != m.origC())
        return error.Qwen4Tfq6UnsupportedGeometry;
    return .{
        .word_off = m.word_off,
        .sc_off = m.sc_off,
        .su_off = m.su_off,
        .sv_off = m.sv_off,
        .rate_x2 = m.rate_x2,
        .flags = m.flags,
    };
}

pub fn shardName(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}

pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, problem: *cfg.Problem) !usize {
    try moe.geometry(c);
    var total: usize = 0;
    for (0..c.layers) |layer| {
        var buf: [48]u8 = undefined;
        const name = try shardName(&buf, layer);
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| return moe.fileError(problem, name, err);
        if (stat.kind != .file or stat.size < format.align_16k or stat.size % format.align_16k != 0)
            return moe.fileError(problem, name, error.InvalidTfq6Shard);
        total = try std.math.add(usize, total, std.math.cast(usize, stat.size) orelse return error.Qwen4Tfq6TooLarge);
        total = try std.math.add(usize, total, descriptor_bytes);
    }
    return total;
}

/// The Metal buffer borrows the file map. The engine must drain before destroying the layer.
pub fn Layer(comptime M: type) type {
    return struct {
        const Self = @This();
        mapping: std.Io.File.MemoryMap,
        sidecar: M.Buffer,
        descs: M.Buffer,
        scales_offset: usize,
        vectors_offset: usize,
        words_offset: usize,

        pub fn offset(_: Self, projection: Projection) usize {
            return @backingInt(projection) * expert_count * @sizeOf(ExpertDesc);
        }

        pub fn residentBytes(self: *const Self) usize {
            return self.mapping.memory.len + descriptor_bytes;
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, b: *@import("metal_storage.zig").Backend(M), dir: []const u8, layer: usize, c: *const cfg.Config, budget: usize, problem: *cfg.Problem) !Self {
            var buf: [48]u8 = undefined;
            const name = try shardName(&buf, layer);
            return open(a, io, b, dir, name, c, budget) catch |err| return moe.fileError(problem, name, err);
        }

        fn open(a: std.mem.Allocator, io: std.Io, b: *@import("metal_storage.zig").Backend(M), dir: []const u8, name: []const u8, c: *const cfg.Config, budget: usize) !Self {
            try moe.geometry(c);
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            const f = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer f.close(io);
            const stat = try f.stat(io);
            const len = std.math.cast(usize, stat.size) orelse return error.Qwen4Tfq6TooLarge;
            if (stat.kind != .file or len < format.align_16k or len % format.align_16k != 0) return error.InvalidTfq6Shard;
            if (try std.math.add(usize, len, descriptor_bytes) > budget) return error.Qwen4PathDoesNotFit;
            var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
            errdefer map.destroy(io);
            const views = try layout.read(a, map.memory, .{
                .experts = @intCast(c.experts),
                .hidden = @intCast(c.hidden),
                .intermediate = @intCast(c.intermediate),
                .shared_intermediate = @intCast(c.intermediate),
            });
            defer views.deinit(a);
            var descs: [projections][expert_count]ExpertDesc = undefined;
            for (views.routed, 0..) |expert, i| try fill(&descs, expert, i);
            try fill(&descs, views.shared orelse return error.MissingTfq6ExpertProjection, shared_id);
            const sidecar = try b.device.bufferNoCopy(map.memory.ptr, map.memory.len, M.ResourceOptions.shared);
            errdefer sidecar.deinit();
            const descriptors = try b.upload(std.mem.asBytes(&descs));
            const header = views.shard.header;
            return .{
                .mapping = map,
                .sidecar = sidecar,
                .descs = descriptors,
                .scales_offset = @intCast(header.off_scales),
                .vectors_offset = @intCast(header.off_su_sv),
                .words_offset = @intCast(header.off_weights),
            };
        }

        pub fn deinit(self: *Self, io: std.Io) void {
            self.descs.deinit();
            self.sidecar.deinit();
            self.mapping.destroy(io);
        }
    };
}

fn fill(descs: *[projections][expert_count]ExpertDesc, expert: layout.Expert, i: usize) !void {
    descs[@backingInt(Projection.gate)][i] = try descriptor(expert.gate);
    descs[@backingInt(Projection.up)][i] = try descriptor(expert.up);
    descs[@backingInt(Projection.down)][i] = try descriptor(expert.down);
}

test "Qwen4 Metal TFP6 binding preserves the tensor activation flag and rejects fallback" {
    var m = std.mem.zeroes(format.Tfp6TensorMeta);
    m.r = 512;
    m.c = 2048;
    m.flags = format.flag_a8_hadamard | format.flag_has_su | format.flag_has_sv;
    m.rate_x2 = 7;
    m.word_off = 123;
    const desc = try descriptor(&m);
    try std.testing.expectEqual(m.flags, desc.flags);
    try std.testing.expectEqual(m.rate_x2, desc.rate_x2);
    try std.testing.expectEqual(m.word_off, desc.word_off);
    m.flags &= ~format.flag_a8_hadamard;
    try std.testing.expectError(error.Qwen4Tfq6ExpectedA8, descriptor(&m));
    m.flags |= format.flag_a8_hadamard | format.flag_per_rowblk_rate;
    try std.testing.expectError(error.Qwen4Tfq6UnsupportedGeometry, descriptor(&m));
}
