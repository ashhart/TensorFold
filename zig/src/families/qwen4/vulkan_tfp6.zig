//! The native Vulkan provider of owning sidecar buffers and uniform Qwen4 projection ranges.
const std = @import("std");
const core = @import("core");
const vk = @import("vulkan");
const format = core.tfq6_format;
const layout = core.tfq6_moe_layout;
const op = vk.tfq6_a8;
const Allocator = std.mem.Allocator;

const layers = 40;
const geometry: layout.Geometry = .{ .experts = 256, .hidden = 2048, .intermediate = 512, .shared_intermediate = 512 };

pub const Role = enum(usize) { gate, up, down };

/// Copy of the validated tensor metadata; device buffers are selected by the owning layer.
pub const Descriptor = struct {
    weight_offset: u64,
    scale_offset: u64,
    su_offset: ?u64,
    sv_offset: ?u64,
    k: u32,
    n: u32,
    rate_x2: u32,
    flags: u32,

    fn from(h: format.Tfp6Header, m: *align(1) const format.Tfp6TensorMeta) !Descriptor {
        if (!m.hasA8()) return error.VulkanTfq6RequiresA8;
        if (m.isMixed() or m.rate_x2 < 7 or m.rate_x2 > 12 or m.r != m.origR() or m.c != m.origC())
            return error.VulkanTfq6UnsupportedFormat;
        return .{
            .weight_offset = try byteOffset(h.off_weights, m.word_off, 4),
            .scale_offset = try byteOffset(h.off_scales, m.sc_off, 2),
            .su_offset = if (m.hasSu()) try byteOffset(h.off_su_sv, m.su_off, 2) else null,
            .sv_offset = if (m.hasSv()) try byteOffset(h.off_su_sv, m.sv_off, 2) else null,
            .k = m.c,
            .n = m.r,
            .rate_x2 = m.rate_x2,
            .flags = m.flags,
        };
    }

    pub fn prepare(d: Descriptor, rows: u32, stride: u32) op.Prepare {
        return .{ .rows = rows, .cols = d.k, .original_cols = d.k, .stride = stride, .tensor_flags = d.flags };
    }

    pub fn project(d: Descriptor, rows: u32, stride: u32) op.Project {
        return .{
            .rows = rows,
            .cols = d.k,
            .out_cols = d.n,
            .original_out_cols = d.n,
            .out_stride = stride,
            .rate_x2 = d.rate_x2,
            .tensor_flags = d.flags,
        };
    }
};

fn byteOffset(start: u64, elem: u64, width: u64) !u64 {
    return std.math.add(u64, start, try std.math.mul(u64, elem, width));
}

fn pair(h: format.Tfp6Header, e: layout.Expert) ![3]Descriptor {
    return .{ try Descriptor.from(h, e.gate), try Descriptor.from(h, e.up), try Descriptor.from(h, e.down) };
}

pub const Layer = struct {
    a: Allocator,
    device: vk.Buffer,
    experts: [][3]Descriptor,

    fn init(a: Allocator, io: std.Io, dev: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, path: []const u8, room: u64, timeout: u64) !Layer {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer {
            core.checkpoint_file_cache.release(f.handle);
            f.close(io);
        }
        const len = try shardSize(try f.stat(io));
        if (len > room) return error.VulkanTfq6NoRoom;
        var map = try std.Io.File.MemoryMap.create(io, f, .{
            .len = std.math.cast(usize, len) orelse return error.VulkanTfq6TooLarge,
            .protection = .{ .read = true, .write = false },
            .populate = false,
        });
        defer map.destroy(io);
        const v = try layout.read(a, map.memory, geometry);
        defer v.deinit(a);
        const experts = try a.alloc([3]Descriptor, geometry.experts + 1);
        errdefer a.free(experts);
        for (v.routed, experts[0..geometry.experts]) |e, *out| out.* = try pair(v.shard.header, e);
        experts[geometry.experts] = try pair(v.shard.header, v.shared orelse return error.MissingTfq6ExpertProjection);
        var device = try vk.Buffer.init(dev, .device, len);
        errdefer device.deinit();
        try vk.orExit(vk.upload(cmd, device, 0, staging, map.memory, timeout));
        return .{ .a = a, .device = device, .experts = experts };
    }

    pub fn descriptor(l: *const Layer, expert: usize, role: Role) !Descriptor {
        if (expert >= l.experts.len) return error.VulkanTfq6ExpertOutOfRange;
        return l.experts[expert][@backingInt(role)];
    }

    pub fn region(l: *const Layer, offset: u64) op.Region {
        return .{ .buffer = &l.device, .byte_offset = offset };
    }

    fn deinit(l: *Layer) void {
        l.device.deinit();
        l.a.free(l.experts);
    }
};

fn shardSize(stat: std.Io.File.Stat) !u64 {
    if (stat.kind != .file or stat.size < format.align_16k or stat.size % format.align_16k != 0)
        return error.InvalidTfq6Shard;
    return stat.size;
}

fn shardPath(a: Allocator, dir: []const u8, layer: usize) ![]const u8 {
    var name: [32]u8 = undefined;
    return std.fs.path.join(a, &.{ dir, try std.fmt.bufPrint(&name, "moe_L{d:0>2}.tffp6", .{layer}) });
}

/// A checkpoint's aggregate shard bytes before opening any device resources.
pub fn weightBytes(a: Allocator, io: std.Io, dir: []const u8) !u64 {
    var total: u64 = 0;
    for (0..layers) |i| {
        const path = try shardPath(a, dir, i);
        defer a.free(path);
        const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
        total = try std.math.add(u64, total, try shardSize(stat));
    }
    return total;
}

pub const Provider = struct {
    a: Allocator,
    owned: []Layer,
    pub const shared_expert = geometry.experts;

    /// One rank has the full routed and shared inventory. room is what remains after the admitted dense path.
    pub fn init(a: Allocator, io: std.Io, dev: *const vk.Device, cmd: *vk.Commands, staging: vk.Buffer, dir: []const u8, room: u64, ranks: u32, timeout: u64) !Provider {
        if (ranks != 1) return error.VulkanTfq6RequiresSingleRank;
        if (try weightBytes(a, io, dir) > room) return error.VulkanTfq6NoRoom;
        const out = try a.alloc(Layer, layers);
        errdefer a.free(out);
        var loaded: usize = 0;
        errdefer for (out[0..loaded]) |*layer| layer.deinit();
        var left = room;
        for (out, 0..) |*layer, i| {
            const path = try shardPath(a, dir, i);
            defer a.free(path);
            layer.* = try Layer.init(a, io, dev, cmd, staging, path, left, timeout);
            left -= layer.device.len;
            loaded += 1;
        }
        return .{ .a = a, .owned = out };
    }

    /// The owner drains its queued work before destroying the immutable sidecar buffers.
    pub fn deinit(p: *Provider) void {
        for (p.owned) |*layer| layer.deinit();
        p.a.free(p.owned);
    }
};

test "Vulkan TFP6 descriptor binds the exact packed and calibration offsets and refuses A16 or mixed layout" {
    var h = std.mem.zeroes(format.Tfp6Header);
    h.off_weights = 49152;
    h.off_scales = 16384;
    h.off_su_sv = 32768;
    var m = std.mem.zeroes(format.Tfp6TensorMeta);
    m.r = 512;
    m.c = 2048;
    m.word_off = 160;
    m.sc_off = 11;
    m.su_off = 3;
    m.sv_off = 2071;
    m.flags = format.flag_has_su | format.flag_has_sv | format.flag_a8_hadamard;
    m.rate_x2 = 9;
    const d = try Descriptor.from(h, &m);
    try std.testing.expectEqual(@as(u64, 49792), d.weight_offset);
    try std.testing.expectEqual(@as(u64, 16406), d.scale_offset);
    try std.testing.expectEqual(@as(?u64, 32774), d.su_offset);
    try std.testing.expectEqual(@as(?u64, 36910), d.sv_offset);
    try std.testing.expectEqual(@as(u32, 1024), (try d.prepare(2, 2048).plan()).quant);
    try std.testing.expectEqual(@as(u32, 147456), (try d.project(2, 512).plan()).words);
    m.flags &= ~format.flag_a8_hadamard;
    try std.testing.expectError(error.VulkanTfq6RequiresA8, Descriptor.from(h, &m));
    m.flags |= format.flag_a8_hadamard | format.flag_per_rowblk_rate;
    try std.testing.expectError(error.VulkanTfq6UnsupportedFormat, Descriptor.from(h, &m));
}
