//! Complete single-device CUDA storage for the split Qwen4 TFP6 checkpoint.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");

pub fn marked(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var entries = dir.iterate();
    while (entries.next(io) catch null) |entry| {
        if (std.mem.startsWith(u8, entry.name, "moe_L") and std.mem.endsWith(u8, entry.name, ".tffp6")) return true;
    }
    return false;
}

fn shardName(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}

pub fn Pack(comptime C: type) type {
    const T = C.tfq6;
    const F = C.tfq6_format;
    const L = C.tfq6_moe_layout;
    const metadata_bytes = (moe.experts + 1) * @sizeOf(F.ExpertMeta);
    return struct {
        const Self = @This();
        payload: C.DeviceBuffer,
        descriptors: C.DeviceBuffer,
        routed: T.MoeLayer,
        shared: T.MoeLayer,

        fn inspect(io: std.Io, file: std.Io.File) !usize {
            const stat = try file.stat(io);
            const len = std.math.cast(usize, stat.size) orelse return error.InvalidTfq6Shard;
            const tensors = (moe.experts + 1) * 3;
            const minimum = @sizeOf(F.Tfp6Header) + tensors * @sizeOf(F.Tfp6TensorMeta);
            if (stat.kind != .file or len < minimum or len % F.align_16k != 0) return error.InvalidTfq6Shard;
            var header: [@sizeOf(F.Tfp6Header)]u8 = undefined;
            if (try file.readPositionalAll(io, &header, 0) != header.len) return error.InvalidTfq6Shard;
            const h = std.mem.bytesToValue(F.Tfp6Header, &header);
            if (h.magic != F.magic_tfp6 or h.version != F.format_version or h.num_tensors != tensors)
                return error.InvalidTfq6Shard;
            if ((h.flags & ~F.valid_hdr_flags) != 0 or h.off_weights >= len) return error.InvalidTfq6Shard;
            return len;
        }

        fn checkProjection(meta: *align(1) const F.Tfp6TensorMeta) !void {
            if (!meta.hasA8()) return error.Qwen4Tfq6ExpectedA8;
            if (meta.isMixed() or meta.r != meta.origR() or meta.c != meta.origC())
                return error.Qwen4Tfq6UnsupportedGeometry;
            if (!F.validRateX2(meta.rate_x2)) return error.InvalidTfq6Rate;
        }

        fn preflight(io: std.Io, file: std.Io.File, len: usize, name: []const u8, p: *cfg.Problem) !void {
            var raw: [@sizeOf(F.Tfp6Header)]u8 = undefined;
            if (try file.readPositionalAll(io, &raw, 0) != raw.len) return error.InvalidTfq6Shard;
            const h = std.mem.bytesToValue(F.Tfp6Header, &raw);
            var metas: [(moe.experts + 1) * 3]F.Tfp6TensorMeta = undefined;
            const metadata = std.mem.sliceAsBytes(&metas);
            if (h.off_meta < raw.len or h.off_meta > len or metadata.len > len - h.off_meta or
                h.off_meta > h.off_scales or metadata.len > h.off_scales - h.off_meta)
                return error.InvalidTfq6Shard;
            if (try file.readPositionalAll(io, metadata, h.off_meta) != metadata.len) return error.InvalidTfq6Shard;
            for (&metas) |*meta| checkProjection(meta) catch |err| {
                var detail: [256]u8 = undefined;
                return p.reject(try std.fmt.bufPrint(&detail, "{s}/{s}: {s}", .{ name, meta.nameSlice(), @errorName(err) }));
            };
        }

        fn fileBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, v2b: bool, p: *cfg.Problem) !usize {
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            const file = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer {
                if (comptime @import("builtin").os.tag == .linux) _ = std.os.linux.fadvise(file.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
                file.close(io);
            }
            const len = try inspect(io, file);
            if (v2b) try preflight(io, file, len, name, p);
            return std.math.add(usize, len, metadata_bytes);
        }

        pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !usize {
            try moe.geometry(c);
            var total: usize = 0;
            for (0..c.layers) |layer| {
                var buffer: [48]u8 = undefined;
                const name = try shardName(&buffer, layer);
                const n = fileBytes(a, io, dir, name, c.tfq_v2b, p) catch |err| {
                    if (err == error.UnsupportedQwen4) return err;
                    return moe.fileError(p, name, err);
                };
                total = try std.math.add(usize, total, n);
            }
            return total;
        }

        fn descriptor(expert: L.Expert) !F.ExpertMeta {
            for ([_]*align(1) const F.Tfp6TensorMeta{ expert.gate, expert.up, expert.down }) |projection| {
                try checkProjection(projection);
            }
            return T.moe_rt.expertMeta(expert.gate, expert.up, expert.down);
        }

        pub fn load(a: std.mem.Allocator, io: std.Io, d: *const C.Driver, dir: []const u8, layer: usize, c: *const cfg.Config, remaining: *usize, p: *cfg.Problem) !Self {
            var buffer: [48]u8 = undefined;
            const name = try shardName(&buffer, layer);
            return open(a, io, d, dir, name, c, remaining) catch |err| return moe.fileError(p, name, err);
        }

        fn open(a: std.mem.Allocator, io: std.Io, d: *const C.Driver, dir: []const u8, name: []const u8, c: *const cfg.Config, remaining: *usize) !Self {
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            const file = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer {
                if (comptime @import("builtin").os.tag == .linux) _ = std.os.linux.fadvise(file.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
                file.close(io);
            }
            const len = try inspect(io, file);
            const cost = try std.math.add(usize, len, metadata_bytes);
            if (cost > remaining.*) return error.Qwen4WeightsDoNotFit;

            var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
            defer map.destroy(io);
            const views = try L.read(a, map.memory, .{
                .experts = moe.experts,
                .hidden = @intCast(c.hidden),
                .intermediate = @intCast(c.intermediate),
                .shared_intermediate = @intCast(c.intermediate),
            });
            defer views.deinit(a);
            var metas: [moe.experts + 1]F.ExpertMeta = undefined;
            for (views.routed, 0..) |expert, i| metas[i] = try descriptor(expert);
            metas[moe.experts] = try descriptor(views.shared orelse return error.MissingTfq6ExpertProjection);

            // Both expert groups borrow the single uploaded payload, preserving checkpoint S_u and S_v offsets.
            var payload = try C.DeviceBuffer.fromHost(d, map.memory);
            errdefer payload.free();
            var descs = try C.DeviceBuffer.fromHost(d, std.mem.asBytes(&metas));
            errdefer descs.free();
            const h = views.shard.header;
            const routed: T.MoeLayer = .{
                .words = try payload.at(@intCast(h.off_weights)),
                .scales = try payload.at(@intCast(h.off_scales)),
                .su_sv = try payload.at(@intCast(h.off_su_sv)),
                .metas = descs.ptr,
                .dims = @intCast(c.hidden),
                .inter = @intCast(c.intermediate),
                .experts = moe.experts,
                .has_gate = true,
                .prefers_a8 = true,
            };
            var shared = routed;
            shared.metas = try descs.at(moe.experts * @sizeOf(F.ExpertMeta));
            shared.experts = 1;
            remaining.* -= cost;
            return .{ .payload = payload, .descriptors = descs, .routed = routed, .shared = shared };
        }

        pub fn deinit(self: *Self) void {
            self.descriptors.free();
            self.payload.free();
        }
    };
}

test "Qwen4 TFP6 intent cannot fall back when the first numbered sidecar is absent" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try std.testing.expect(!marked(io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp5", .data = "" });
    try std.testing.expect(!marked(io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try std.testing.expect(marked(io, dir));
}
