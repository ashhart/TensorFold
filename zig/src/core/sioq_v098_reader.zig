//! Pure-Zig read-only SiOQ v0.9.8 direct multi-shard mmap reader (model-00000.sioq).

const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const t = @import("sioq_v098_types.zig");
const v = @import("sioq_v098_validate.zig");

pub const supported = builtin.os.tag == .macos or builtin.os.tag == .linux;

const LoaderError = t.LoaderError;
const FileHeader = t.FileHeader;
const TensorDesc = t.TensorDesc;
const TensorViews = t.TensorViews;
const ShardMapping = t.ShardMapping;
const MemoryPolicy = t.MemoryPolicy;
const KvProfile = t.KvProfile;
const KvChannelMeanHeader = t.KvChannelMeanHeader;

fn fdStatSize(fd: std.c.fd_t) ?u64 {
    if (comptime !supported) return null;
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        if (std.c.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .SIZE = true }, &stx) != 0) return null;
        return stx.size;
    } else {
        var sb: std.c.Stat = undefined;
        if (std.c.fstat(fd, &sb) != 0 or sb.size < 0) return null;
        return @intCast(sb.size);
    }
}

fn mapShard(dir_path: []const u8, shard_idx: u32) LoaderError!ShardMapping {
    if (comptime !supported) return error.Unsupported;
    if (std.mem.indexOfScalar(u8, dir_path, 0) != null) return error.InvalidArg;
    var path_buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir_path, shard_idx }) catch
        return error.InvalidArg;
    path_buf[s.len] = 0;
    const path: [:0]const u8 = path_buf[0..s.len :0];
    var flags: std.c.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
    if (@hasField(std.c.O, "CLOEXEC")) flags.CLOEXEC = true;
    const fd = std.c.open(path.ptr, flags, @as(std.c.mode_t, 0));
    if (fd < 0) return error.IoError;
    defer _ = std.c.close(fd);
    const fsize_u64 = fdStatSize(fd) orelse return error.BadMagic;
    if (fsize_u64 < @sizeOf(FileHeader)) return error.BadMagic;
    const fsize = std.math.cast(usize, fsize_u64) orelse return error.Overflow;
    const mapped = posix.mmap(null, fsize, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch
        return error.IoError;
    return .{ .mem = mapped };
}

fn validateUniqueTensorNames(descs: []const TensorDesc) LoaderError!void {
    if (descs.len <= 2048) {
        var table: [4096]u32 = @splat(0);
        for (descs, 0..) |*d, i| {
            const name = d.nameSlice();
            const h = std.hash.Wyhash.hash(0, name);
            var slot: usize = @intCast(h & (table.len - 1));
            while (table[slot] != 0) {
                const prev_idx = table[slot] - 1;
                if (std.mem.eql(u8, descs[prev_idx].nameSlice(), name)) return error.InvalidArg;
                slot = (slot + 1) & (table.len - 1);
            }
            table[slot] = @intCast(i + 1);
        }
    } else {
        for (descs, 0..) |*d, i| {
            const name = d.nameSlice();
            for (descs[0..i]) |*prev| {
                if (std.mem.eql(u8, prev.nameSlice(), name)) return error.InvalidArg;
            }
        }
    }
}

pub const KvChannelMeanView = struct {
    header: KvChannelMeanHeader,
    blob: []const u8,
};

pub const SioqLoader = struct {
    header: FileHeader,
    payload_align: u32,
    policy: MemoryPolicy,
    shards: [t.MAX_SHARDS]?ShardMapping,
    shard_count: u32,
    descs: []const TensorDesc,

    pub fn open(dir_path: []const u8) LoaderError!SioqLoader {
        return openWithCapsMinor(dir_path, t.VERSION_MAJOR_V9, t.VERSION_MINOR, t.AUX_KNOWN_MASK_V097, false);
    }

    pub fn openWithCaps(
        dir_path: []const u8,
        max_version_major: u16,
        known_aux_mask: u32,
        zero_copy_opt_in: bool,
    ) LoaderError!SioqLoader {
        const eff_minor: u16 = if (max_version_major == t.VERSION_MAJOR_V9) t.VERSION_MINOR else 0xFFFF;
        return openWithCapsMinor(dir_path, max_version_major, eff_minor, known_aux_mask, zero_copy_opt_in);
    }

    pub fn openWithCapsMinor(
        dir_path: []const u8,
        max_version_major: u16,
        max_version_minor: u16,
        known_aux_mask: u32,
        zero_copy_opt_in: bool,
    ) LoaderError!SioqLoader {
        if (comptime !supported) return error.Unsupported;
        if (dir_path.len == 0) return error.InvalidArg;

        var loader = SioqLoader{
            .header = undefined,
            .payload_align = 16384,
            .policy = .metal_no_copy_16k,
            .shards = @splat(null),
            .shard_count = 0,
            .descs = &.{},
        };
        errdefer loader.close();

        loader.shards[0] = try mapShard(dir_path, 0);
        loader.shard_count = 1;

        const hdr0 = try v.validateShardHeader(loader.shards[0].?.mem, 0);
        if (hdr0.version_major > max_version_major or
            (hdr0.version_major == max_version_major and hdr0.version_minor > max_version_minor))
        {
            return error.Unsupported;
        }
        if ((hdr0.abi_flags & ~t.AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
        if (max_version_major <= t.VERSION_MAJOR_V8 and
            (hdr0.layout_abi > @backingInt(t.LayoutAbi.nv_sm100) or (hdr0.flags & t.HdrFlags.CANONICAL) != 0))
        {
            return error.Unsupported;
        }

        const eff_align = if (hdr0.payload_align_bytes != 0)
            hdr0.payload_align_bytes
        else
            t.abiDefaultAlign(hdr0.layout_abi);
        if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.InvalidArg;

        const table_bytes = std.math.mul(u64, hdr0.tensor_count, @sizeOf(TensorDesc)) catch return error.Overflow;
        const table_end = std.math.add(u64, hdr0.tensor_table_offset, table_bytes) catch return error.Overflow;
        const pay0_end = std.math.add(u64, hdr0.payload_offset, hdr0.payload_bytes) catch return error.Overflow;
        if (hdr0.tensor_table_offset > loader.shards[0].?.mem.len or
            table_end > loader.shards[0].?.mem.len or
            (hdr0.tensor_table_offset & (@alignOf(TensorDesc) - 1)) != 0 or
            (hdr0.tensor_count > 0 and hdr0.tensor_table_offset < @sizeOf(FileHeader)) or
            (table_bytes > 0 and hdr0.payload_bytes > 0 and
                hdr0.tensor_table_offset < pay0_end and hdr0.payload_offset < table_end))
        {
            return error.InvalidArg;
        }

        var shard_hdrs: [t.MAX_SHARDS]FileHeader = undefined;
        shard_hdrs[0] = hdr0;

        loader.header = hdr0;
        loader.payload_align = eff_align;
        const abi: t.LayoutAbi = std.enums.fromInt(t.LayoutAbi, hdr0.layout_abi) orelse return error.InvalidArg;
        loader.policy = t.selectMemoryPolicy(abi, zero_copy_opt_in);
        if (hdr0.tensor_count > 0) {
            const raw_ptr: [*]const u8 = loader.shards[0].?.mem.ptr + @as(usize, @intCast(hdr0.tensor_table_offset));
            const desc_ptr: [*]const TensorDesc = @ptrCast(@alignCast(raw_ptr));
            loader.descs = desc_ptr[0..hdr0.tensor_count];
        }

        var s: u32 = 1;
        while (s < hdr0.shard_count) : (s += 1) {
            loader.shards[s] = try mapShard(dir_path, s);
            loader.shard_count = s + 1;
            const hdrs = try v.validateShardHeader(loader.shards[s].?.mem, s);
            if ((hdrs.abi_flags & ~t.AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
            const eff_align_s = if (hdrs.payload_align_bytes != 0)
                hdrs.payload_align_bytes
            else
                t.abiDefaultAlign(hdrs.layout_abi);
            if (hdrs.shard_count != hdr0.shard_count or
                hdrs.profile != hdr0.profile or
                hdrs.version_major != hdr0.version_major or
                hdrs.version_minor != hdr0.version_minor or
                hdrs.flags != hdr0.flags or
                hdrs.layout_abi != hdr0.layout_abi or
                hdrs.abi_flags != hdr0.abi_flags or
                hdrs.tile_m != hdr0.tile_m or
                hdrs.tile_n != hdr0.tile_n or
                hdrs.tile_k != hdr0.tile_k or
                eff_align_s != eff_align or
                !std.mem.eql(u8, &hdrs.source_sha256, &hdr0.source_sha256) or
                !std.mem.eql(u8, &hdrs.weights_sha256, &hdr0.weights_sha256) or
                !std.mem.eql(u8, &hdrs.drafter_target_sha256, &hdr0.drafter_target_sha256) or
                ((hdr0.flags & t.HdrFlags.HAS_KV_PROFILE) != 0 and
                    !std.mem.eql(u8, hdrs.reserved[0..16], hdr0.reserved[0..16])))
            {
                return error.InvalidArg;
            }
            shard_hdrs[s] = hdrs;
        }

        try validateUniqueTensorNames(loader.descs);
        for (loader.descs) |d| {
            if (d.shard_index >= loader.shard_count) return error.InvalidArg;
            const sh_mem = loader.shards[d.shard_index].?.mem;
            try v.validateTensorDesc(
                d,
                sh_mem,
                loader.shard_count,
                eff_align,
                shard_hdrs[d.shard_index],
                max_version_major,
                max_version_minor,
                known_aux_mask,
            );
        }
        return loader;
    }

    pub fn close(self: *SioqLoader) void {
        if (comptime supported) {
            var s: u32 = 0;
            while (s < self.shard_count) : (s += 1) {
                if (self.shards[s]) |sh| {
                    posix.munmap(@constCast(sh.mem));
                    self.shards[s] = null;
                }
            }
        }
        self.shard_count = 0;
        self.descs = &.{};
    }

    pub fn kvProfile(self: *const SioqLoader) ?KvProfile {
        if ((self.header.flags & t.HdrFlags.HAS_KV_PROFILE) == 0) return null;
        var p: KvProfile = undefined;
        @memcpy(std.mem.asBytes(&p), self.header.reserved[0..16]);
        return p;
    }

    pub fn isPairMajor(self: *const SioqLoader) bool {
        return (self.header.flags & t.HdrFlags.PAIR_MAJOR) != 0;
    }

    pub fn hasEpInTp(self: *const SioqLoader) bool {
        return (self.header.flags & t.HdrFlags.EP_IN_TP) != 0;
    }

    pub fn findKvChannelMean(self: *const SioqLoader) LoaderError!?KvChannelMeanView {
        for (self.descs) |*d| {
            if (d.tier == @backingInt(t.Tier.aux_blob) and
                d.auxSubtype() == @backingInt(t.AuxSubtype.kv_channel_mean))
            {
                const views = try self.tensorViews(d);
                const blob = views.data orelse return error.InvalidArg;
                const hdr = try v.validateKvChannelMean(blob);
                return .{ .header = hdr, .blob = blob };
            }
        }
        return null;
    }

    pub fn findTensor(self: *const SioqLoader, name: []const u8) ?*const TensorDesc {
        for (self.descs) |*d| {
            if (std.mem.eql(u8, d.nameSlice(), name)) return d;
        }
        return null;
    }

    pub fn tensorViews(self: *const SioqLoader, d: *const TensorDesc) LoaderError!TensorViews {
        if (d.shard_index >= self.shard_count) return error.InvalidArg;
        const sh = self.shards[d.shard_index].?.mem;
        const d_slice: ?[]const u8 = if (d.data_bytes > 0)
            sh[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)]
        else
            null;
        const s_slice: ?[]const u8 = if (d.scale_bytes > 0)
            sh[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)]
        else
            null;
        const a_slice: ?[]const u8 = if (d.aux_bytes > 0)
            sh[@intCast(d.aux_offset)..@intCast(d.aux_offset + d.aux_bytes)]
        else
            null;
        return .{ .data = d_slice, .scales = s_slice, .aux = a_slice };
    }

    pub fn verifyAll(self: *const SioqLoader) LoaderError!void {
        for (self.descs) |*d| {
            const views = try self.tensorViews(d);
            var crc: u32 = 0;
            if (views.data) |b| crc = t.crc32c(b, crc);
            if (views.scales) |b| crc = t.crc32c(b, crc);
            if (views.aux) |b| crc = t.crc32c(b, crc);
            if (crc != d.payload_crc32) return error.BadCrc;
        }
    }

    pub fn drafterMatchesTarget(drafter: *const SioqLoader, target: *const SioqLoader) bool {
        if (t.isAllZero(&drafter.header.drafter_target_sha256)) return false;
        if (!t.isAllZero(&target.header.weights_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.weights_sha256))
        {
            return true;
        }
        if (!t.isAllZero(&target.header.source_sha256) and
            std.mem.eql(u8, &drafter.header.drafter_target_sha256, &target.header.source_sha256))
        {
            return true;
        }
        return false;
    }
};
