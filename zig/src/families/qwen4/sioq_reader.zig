//! Pure-SIOQ0001 v0.9.x multi-shard zero-copy reader for Qwen4 (no safetensors required).
const std = @import("std");
const st = @import("core").safetensors;
const checkpoint = @import("core").checkpoint;
const sioq_fmt = @import("core").sioq_v098_types;
const cfg = @import("config.zig");
const ple = @import("sioq_reader_ple.zig");

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";

pub const shard0_filename = "model-00000.sioq";
pub const index_filename = "model.sioq.index.json";
pub const sioq_magic: u64 = sioq_fmt.MAGIC_V9;
pub const max_shards: u32 = @intCast(sioq_fmt.MAX_SHARDS);
pub const header_size: usize = 256;
pub const desc_size: usize = 256;

comptime {
    if (@sizeOf(sioq_fmt.FileHeader) != header_size) @compileError("sioq FileHeader size mismatch");
    if (@sizeOf(sioq_fmt.TensorDesc) != desc_size) @compileError("sioq TensorDesc size mismatch");
    if (@offsetOf(sioq_fmt.FileHeader, "profile") != 16) @compileError("profile offset");
    if (@offsetOf(sioq_fmt.FileHeader, "shard_index") != 20) @compileError("shard_index offset");
    if (@offsetOf(sioq_fmt.FileHeader, "shard_count") != 24) @compileError("shard_count offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tensor_count") != 28) @compileError("tensor_count offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tensor_table_offset") != 40) @compileError("tensor_table_offset offset");
    if (@offsetOf(sioq_fmt.FileHeader, "payload_offset") != 48) @compileError("payload_offset offset");
    if (@offsetOf(sioq_fmt.FileHeader, "payload_bytes") != 56) @compileError("payload_bytes offset");
    if (@offsetOf(sioq_fmt.FileHeader, "flags") != 64) @compileError("flags offset");
    if (@offsetOf(sioq_fmt.FileHeader, "header_crc32") != 68) @compileError("header_crc32 offset");
    if (@offsetOf(sioq_fmt.FileHeader, "weights_sha256") != 104) @compileError("weights_sha256 offset");
    if (@offsetOf(sioq_fmt.FileHeader, "drafter_target_sha256") != 136) @compileError("drafter_target_sha256 offset");
    if (@offsetOf(sioq_fmt.FileHeader, "layout_abi") != 168) @compileError("layout_abi offset");
    if (@offsetOf(sioq_fmt.FileHeader, "payload_align_bytes") != 172) @compileError("payload_align_bytes offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tile_m") != 176) @compileError("tile_m offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tile_n") != 178) @compileError("tile_n offset");
    if (@offsetOf(sioq_fmt.FileHeader, "tile_k") != 180) @compileError("tile_k offset");
    if (@offsetOf(sioq_fmt.FileHeader, "abi_flags") != 182) @compileError("abi_flags offset");
}

const tier_native_bf16: u32 = @backingInt(sioq_fmt.Tier.native_bf16);
const tier_native_fp16: u32 = @backingInt(sioq_fmt.Tier.native_fp16);
const tier_native_fp32: u32 = @backingInt(sioq_fmt.Tier.native_fp32);
const tier_aux_blob: u32 = @backingInt(sioq_fmt.Tier.aux_blob);
const aux_ple_subtype: u8 = @backingInt(sioq_fmt.AuxSubtype.ple_table);
const ple_enc_nf4_row: u8 = @backingInt(sioq_fmt.PleEncoding.nf4_row);
const aux_meta_subtype: u8 = 0x10;
const sioq_meta_name = "__sioq_tensor_meta__";

pub const ple_table_marker = ple.ple_table_marker;
pub const missing_ple_msg = ple.missing_ple_msg;
pub const resolvePleDir = ple.resolvePleDir;

pub const ShardMap = struct {
    bytes: [*]align(std.heap.page_size_min) const u8,
    size: usize,

    pub fn slice(self: ShardMap) []const u8 {
        return self.bytes[0..self.size];
    }

    pub fn deinit(self: *ShardMap) void {
        if (self.size > 0) std.posix.munmap(self.bytes[0..self.size]);
        self.* = .{ .bytes = undefined, .size = 0 };
    }
};

pub const Entry = struct {
    shard_idx: u32,
    tier: u32,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,
    data_off: usize,
    data_bytes: usize,
    scale_off: usize = 0,
    scale_bytes: usize = 0,
    scale_mode: u32 = 0,
    desc_idx: u32 = 0,
    quantized: bool,
    external_ple: bool,
};

pub const HeaderInfo = struct {
    ver_major: u16,
    ver_minor: u16,
    profile: u32 = 0,
    shard_index: u32,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    payload_off: u64,
    payload_bytes: u64,
    flags: u32 = 0,
    weights_sha256: [32]u8 = @splat(0),
    drafter_target_sha256: [32]u8 = @splat(0),
    layout_abi: u32,
    eff_align: u32,
    tile_m: u16 = 0,
    tile_n: u16 = 0,
    tile_k: u16 = 0,
    abi_flags: u16 = 0,
    file_size: u64,
};

pub fn shardPath(buf: []u8, dir: []const u8, idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, idx });
}

fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    const end = std.mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..end];
}

pub fn readAndValidateHeader(io: std.Io, path: []const u8, expect_idx: u32) !HeaderInfo {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const fsize = try f.length(io);
    if (fsize < header_size) return error.BadSioqHeader;
    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return error.BadSioqHeader;

    if (readU64(&hdr, 0) != sioq_magic) return error.BadSioqHeader;
    const ver_major = readU16(&hdr, 8);
    const ver_minor = readU16(&hdr, 10);
    if (ver_major < 6 or ver_major > 9) return error.UnsupportedSioqVersion;
    if (readU32(&hdr, 12) != header_size) return error.BadSioqHeader;

    var copy = hdr;
    @memset(copy[68..72], 0);
    if (Crc32c.hash(&copy) != readU32(&hdr, 68)) return error.BadSioqHeader;

    const shard_index = readU32(&hdr, 20);
    const shard_count = readU32(&hdr, 24);
    const tensor_count = readU32(&hdr, 28);
    const table_off = readU64(&hdr, 40);
    const payload_off = readU64(&hdr, 48);
    const payload_bytes = readU64(&hdr, 56);
    var weights_sha256: [32]u8 = undefined;
    @memcpy(&weights_sha256, hdr[104..136]);
    var drafter_target_sha256: [32]u8 = undefined;
    @memcpy(&drafter_target_sha256, hdr[136..168]);
    const layout_abi = readU32(&hdr, 168);
    const align_raw = readU32(&hdr, 172);
    const eff_align: u32 = if (align_raw != 0) align_raw else sioq_fmt.abiDefaultAlign(layout_abi);

    if (shard_count == 0 or shard_count > max_shards or shard_index != expect_idx) return error.BadSioqHeader;
    if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.BadSioqHeader;
    const table_bytes = std.math.mul(u64, tensor_count, desc_size) catch return error.BadSioqHeader;
    if (tensor_count > 0 and (table_off < header_size or table_off > fsize or table_bytes > fsize - table_off)) return error.BadSioqHeader;
    if (payload_off < header_size or payload_off > fsize or payload_bytes > fsize - payload_off) return error.BadSioqHeader;

    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .profile = readU32(&hdr, 16),
        .shard_index = shard_index,
        .shard_count = shard_count,
        .tensor_count = tensor_count,
        .table_off = table_off,
        .payload_off = payload_off,
        .payload_bytes = payload_bytes,
        .flags = readU32(&hdr, 64),
        .weights_sha256 = weights_sha256,
        .drafter_target_sha256 = drafter_target_sha256,
        .layout_abi = layout_abi,
        .eff_align = eff_align,
        .tile_m = readU16(&hdr, 176),
        .tile_n = readU16(&hdr, 178),
        .tile_k = readU16(&hdr, 180),
        .abi_flags = readU16(&hdr, 182),
        .file_size = fsize,
    };
}

fn dirHasSafetensors(io: std.Io, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch return false) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (std.mem.endsWith(u8, e.name, ".safetensors") or
            std.mem.eql(u8, e.name, "model.safetensors.index.json"))
        {
            return true;
        }
    }
    return false;
}

fn hasMetaAuxBlob(io: std.Io, path0: []const u8, h0: HeaderInfo) bool {
    const f = std.Io.Dir.cwd().openFile(io, path0, .{}) catch return false;
    defer f.close(io);
    var desc: [desc_size]u8 = undefined;
    for (0..h0.tensor_count) |i| {
        const off = h0.table_off + i * desc_size;
        if ((f.readPositionalAll(io, &desc, off) catch return false) != desc_size) return false;
        if (readU32(&desc, 132) == tier_aux_blob and desc[248] == aux_meta_subtype and
            std.mem.eql(u8, descName(&desc), sioq_meta_name))
        {
            return true;
        }
    }
    return false;
}

/// Returns true iff `dir` is a pure raw SIOQ0001 pack without safetensors or metadata aux blobs.
pub fn hasPureSioq(io: std.Io, dir: []const u8) bool {
    if (dirHasSafetensors(io, dir)) return false;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const p0 = shardPath(&path_buf, dir, 0) catch return false;
    const h0 = readAndValidateHeader(io, p0, 0) catch return false;
    return !hasMetaAuxBlob(io, p0, h0);
}

fn mmapReadOnly(io: std.Io, path: []const u8, size: usize) !ShardMap {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const ptr = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    return .{ .bytes = ptr.ptr, .size = size };
}

fn shouldSkipName(name: []const u8) bool {
    return std.mem.eql(u8, name, sioq_meta_name) or
        std.mem.startsWith(u8, name, "model.visual.") or
        std.mem.startsWith(u8, name, "mtp.") or
        std.mem.indexOf(u8, name, ".mlp.experts.") != null;
}

const ShapeInfo = struct { rank: u8, shape: [st.max_rank]usize };
fn inferShape(name: []const u8, rows: usize, cols: usize) ShapeInfo {
    if (std.mem.endsWith(u8, name, ".shared_expert_gate.weight")) return .{ .rank = 2, .shape = .{ rows, cols, 1, 1, 1 } };
    if (rows == 1) return .{ .rank = 1, .shape = .{ cols, 1, 1, 1, 1 } };
    if (std.mem.endsWith(u8, name, ".conv1d.weight")) return .{ .rank = 3, .shape = .{ rows, 1, cols, 1, 1 } };
    return .{ .rank = 2, .shape = .{ rows, cols, 1, 1, 1 } };
}

fn validateIndexJsonIfPresent(a: std.mem.Allocator, io: std.Io, dir: []const u8, shard_count: u32, p: *cfg.Problem) !void {
    const idx_path = try std.fs.path.join(a, &.{ dir, index_filename });
    defer a.free(idx_path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(1 << 26)) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer a.free(text);
    const parsed = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return p.reject(index_filename);
    defer parsed.deinit();
    if (parsed.value != .object) return p.reject(index_filename);
    const wm = parsed.value.object.get("weight_map") orelse return p.reject(index_filename);
    if (wm != .object) return p.reject(index_filename);
    var it = wm.object.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .string) return p.reject(index_filename);
        const file = kv.value_ptr.string;
        if (!std.mem.startsWith(u8, file, "model-") or !std.mem.endsWith(u8, file, ".sioq")) return p.reject(file);
        const num_s = file["model-".len .. file.len - ".sioq".len];
        const idx = std.fmt.parseInt(u32, num_s, 10) catch return p.reject(file);
        if (idx >= shard_count) return p.reject(file);
    }
}

pub const Store = struct {
    a: std.mem.Allocator,
    shards: []ShardMap,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
    owned_keys: std.ArrayList([]u8) = .empty,
    ple_checkpoint: ?checkpoint.Checkpoint = null,
    header_info: HeaderInfo,
    shard_count: u32,
    total_bytes: u64,

    pub fn tableSlice(self: *const Store) []const u8 {
        const raw0 = self.shards[0].slice();
        const off: usize = @intCast(self.header_info.table_off);
        const len: usize = @as(usize, self.header_info.tensor_count) * desc_size;
        return raw0[off..][0..len];
    }

    pub fn descAt(self: *const Store, idx: usize) []const u8 {
        return self.tableSlice()[idx * desc_size ..][0..desc_size];
    }

    pub fn shardSlice(self: *const Store, idx: u32) ![]const u8 {
        if (idx >= self.shard_count) return error.BadSioqShardIndex;
        return self.shards[idx].slice();
    }

    /// 1-based descriptor-table index (desc_idx + 1) for a quantized tensor, or null if missing/native.
    pub fn quantDescId(self: *const Store, name: []const u8) ?u32 {
        const e = self.entries.get(name) orelse return null;
        return if (e.quantized) e.desc_idx + 1 else null;
    }

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, ple_dir_opt: ?[]const u8, header: *st.Header, p: *cfg.Problem) !Store {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const p0 = shardPath(&path_buf, dir, 0) catch return p.reject(shard0_filename);
        const h0 = readAndValidateHeader(io, p0, 0) catch return p.reject(shard0_filename);
        if (hasMetaAuxBlob(io, p0, h0)) return p.reject(shard0_filename);
        try validateIndexJsonIfPresent(a, io, dir, h0.shard_count, p);

        const shards = try a.alloc(ShardMap, h0.shard_count);
        var mapped_count: usize = 0;
        errdefer {
            for (shards[0..mapped_count]) |*s| s.deinit();
            a.free(shards);
        }

        var total_bytes: u64 = 0;
        for (0..h0.shard_count) |si| {
            const sp = shardPath(&path_buf, dir, @intCast(si)) catch return p.reject(shard0_filename);
            const hi = if (si == 0) h0 else readAndValidateHeader(io, sp, @intCast(si)) catch return p.reject(shard0_filename);
            if (hi.shard_count != h0.shard_count) return p.reject(shard0_filename);
            const fsize_usize = std.math.cast(usize, hi.file_size) orelse return p.reject(shard0_filename);
            shards[si] = try mmapReadOnly(io, sp, fsize_usize);
            mapped_count += 1;
            total_bytes = try std.math.add(u64, total_bytes, hi.file_size);
        }

        var store: Store = .{ .a = a, .shards = shards, .header_info = h0, .shard_count = h0.shard_count, .total_bytes = total_bytes };
        errdefer {
            store.entries.deinit(a);
            for (store.owned_keys.items) |k| a.free(k);
            store.owned_keys.deinit(a);
            if (store.ple_checkpoint) |*ck| ck.close();
        }

        const raw0 = shards[0].slice();
        const table_off: usize = @intCast(h0.table_off);
        var has_ple_tables = false;
        for (0..h0.tensor_count) |i| {
            const desc = raw0[table_off + i * desc_size ..][0..desc_size];
            const tier = readU32(desc, 132);
            const is_ple_nf4_aux = (tier == tier_aux_blob and desc[248] == aux_ple_subtype and desc[251] == ple_enc_nf4_row);
            if (tier == tier_aux_blob and !is_ple_nf4_aux) continue;

            const raw_name = descName(desc);
            if (raw_name.len == 0 or shouldSkipName(raw_name)) continue;

            const shard_idx = readU32(desc, 128);
            if (shard_idx >= h0.shard_count) return p.reject(raw_name);
            const sraw = shards[shard_idx].slice();
            const rows: usize = readU32(desc, 156);
            const cols: usize = readU32(desc, 160);
            const scale_mode = readU32(desc, 144);
            const data_off_u64 = readU64(desc, 172);
            const data_bytes_u64 = readU64(desc, 180);
            const scale_off_u64 = readU64(desc, 188);
            const scale_bytes_u64 = readU64(desc, 196);
            if (scale_bytes_u64 > 0 and (scale_off_u64 > sraw.len or scale_bytes_u64 > sraw.len - scale_off_u64)) return p.reject(raw_name);
            if (data_off_u64 > sraw.len or data_bytes_u64 > sraw.len - data_off_u64) return p.reject(raw_name);
            if (data_bytes_u64 > 0 and (data_off_u64 & 15) != 0) return p.reject(raw_name);
            const data_off: usize = @intCast(data_off_u64);
            const data_bytes: usize = @intCast(data_bytes_u64);
            if (rows == 0 or cols == 0) return p.reject(raw_name);
            const elems = std.math.mul(usize, rows, cols) catch return p.reject(raw_name);

            const is_native = (tier == tier_native_bf16 or tier == tier_native_fp16 or tier == tier_native_fp32 or is_ple_nf4_aux);
            const canonical_name = if (std.mem.eql(u8, raw_name, "lm_head")) "lm_head.weight" else raw_name;
            if (std.mem.indexOf(u8, canonical_name, ple_table_marker) != null and std.mem.endsWith(u8, canonical_name, ".shard_0.weight")) has_ple_tables = true;

            const dtype: st.DType = if (is_ple_nf4_aux)
                .u8
            else if (!is_native)
                .bf16
            else if (ple.isInt64MetaName(canonical_name) and data_bytes == elems * 8)
                .i64
            else if (tier == tier_native_fp32 or (tier == tier_native_bf16 and data_bytes == elems * 4))
                .f32
            else if (tier == tier_native_fp16)
                .f16
            else if (data_bytes == elems * 2)
                .bf16
            else
                return p.reject(canonical_name);

            if (is_native and !is_ple_nf4_aux) {
                const want_bytes = std.math.mul(usize, elems, dtype.size()) catch return p.reject(canonical_name);
                if (data_bytes != want_bytes) return p.reject(canonical_name);
            }
            const shp: ShapeInfo = if (is_ple_nf4_aux) .{ .rank = 1, .shape = .{ data_bytes, 1, 1, 1, 1 } } else inferShape(canonical_name, rows, cols);
            const logical_bytes: usize = if (is_native) data_bytes else std.math.mul(usize, elems, 2) catch return p.reject(canonical_name);
            const key = try a.dupe(u8, canonical_name);
            try store.owned_keys.append(a, key);
            if ((try store.entries.getOrPut(a, key)).found_existing) return p.reject(canonical_name);
            store.entries.getPtr(key).?.* = .{
                .shard_idx = shard_idx,
                .tier = tier,
                .dtype = dtype,
                .rank = shp.rank,
                .shape = shp.shape,
                .data_off = data_off,
                .data_bytes = data_bytes,
                .scale_off = @intCast(scale_off_u64),
                .scale_bytes = @intCast(scale_bytes_u64),
                .scale_mode = scale_mode,
                .desc_idx = @intCast(i),
                .quantized = !is_native,
                .external_ple = false,
            };
            if ((try header.getOrPut(a, key)).found_existing) return p.reject(canonical_name);
            header.getPtr(key).?.* = .{
                .dtype = dtype,
                .rank = shp.rank,
                .shape = shp.shape,
                .begin = if (is_native) data_off else 0,
                .end = if (is_native) data_off + data_bytes else logical_bytes,
            };
        }

        if (c.ple_count > 0 and !has_ple_tables) try ple.loadExternalPle(a, io, &store, ple_dir_opt, header, p);
        return store;
    }

    pub fn close(self: *Store) void {
        if (self.ple_checkpoint) |*ck| ck.close();
        self.entries.deinit(self.a);
        for (self.owned_keys.items) |k| self.a.free(k);
        self.owned_keys.deinit(self.a);
        for (self.shards) |*s| s.deinit();
        self.a.free(self.shards);
        self.* = undefined;
    }

    pub fn get(self: *Store, name: []const u8) !st.Tensor {
        const e = self.entries.get(name) orelse {
            std.log.err("pure-SiOQ checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (e.quantized) return error.SioqQuantizedTensor;
        if (e.external_ple) return self.ple_checkpoint.?.get(name);
        return .{ .dtype = e.dtype, .rank = e.rank, .shape = e.shape, .bytes = self.shards[e.shard_idx].slice()[e.data_off..][0..e.data_bytes] };
    }

    pub fn isQuantized(self: *const Store, name: []const u8) bool {
        const e = self.entries.get(name) orelse return false;
        return e.quantized;
    }

    pub fn isMxfp8Ple(self: *const Store, name: []const u8) bool {
        return ple.isMxfp8Ple(self, name);
    }

    pub fn mxfp8PleRowBytes(self: *const Store, name: []const u8, id: usize, len: usize, n_parts: usize) !?[]const u8 {
        return ple.mxfp8PleRowBytes(self, name, id, len, n_parts);
    }

    pub fn lookupMxfp8Ple(self: *const Store, name: []const u8, id: usize, out: []u16, n_parts: usize) !bool {
        return ple.lookupMxfp8Ple(self, name, id, out, n_parts);
    }
};

test {
    _ = @import("sioq_reader_test.zig");
}
