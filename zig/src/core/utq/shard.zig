//! Strict `utq.v1` `.safetensors` shard validator & parser (zero-gap framing, version/feature/ABI gates).

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");
const expert = @import("expert_rates.zig");
const fchecks = @import("feature_checks.zig");
const smeta = @import("shard_meta.zig");

pub const max_header_bytes: usize = 100_000_000;
pub const max_rank: usize = 8;

pub const Error = error{
    FileTooSmall,
    InvalidHeaderLength,
    InvalidHeaderJson,
    InvalidMetadata,
    UnsupportedReaderVersion,
    UnsupportedRequiredFeature,
    InvalidAbiFlag,
    InvalidMulConst,
    InvalidBitOrder,
    MissingCodebookMetadata,
    InvalidDType,
    InvalidShape,
    InvalidDataOffsets,
    ByteSpanMismatch,
    NonContiguousPayload,
    PayloadLengthMismatch,
    InvalidTrellisTensor,
    InvalidScalesTensor,
    InvalidSignsTensor,
    MissingCompanionTensor,
    ConflictingSignsAlias,
    InvalidCodebookMap,
    ConflictingCodebook,
    InvalidRateMetadata,
    ConflictingRate,
    InvalidRateCodebook,
    InvalidKindMap,
    KindRankMismatch,
    InvalidOrigShape,
    UnalignedPayload,
};

pub const DType = enum {
    bool,
    u8,
    i8,
    f8_e4m3,
    f8_e5m2,
    f8_e8m0,
    u16,
    i16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    u64,
    i64,
    f64,

    pub fn parse(s: []const u8) ?DType {
        const pairs = .{
            .{ "BOOL", .bool },       .{ "U8", .u8 },           .{ "I8", .i8 },
            .{ "F8_E4M3", .f8_e4m3 }, .{ "F8_E5M2", .f8_e5m2 }, .{ "F8_E8M0", .f8_e8m0 },
            .{ "U16", .u16 },         .{ "I16", .i16 },         .{ "F16", .f16 },
            .{ "BF16", .bf16 },       .{ "U32", .u32 },         .{ "I32", .i32 },
            .{ "F32", .f32 },         .{ "U64", .u64 },         .{ "I64", .i64 },
            .{ "F64", .f64 },
        };
        inline for (pairs) |p| {
            if (std.mem.eql(u8, s, p[0])) return p[1];
        }
        return null;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .bool, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }
};

pub const TensorEntry = struct {
    name: []const u8,
    dtype: DType,
    rank: u8,
    shape: [max_rank]usize,
    begin: u64,
    end: u64,

    pub fn shapeSlice(self: *const TensorEntry) []const usize {
        return self.shape[0..self.rank];
    }
};

pub const TrellisTensor = struct {
    prefix: []const u8,
    kind: ?fmt.Kind,
    codebook: ?luts.CodebookId,
    bpw_x2: u8,
    per_expert: ?expert.Rates = null,
    is_moe: bool,
    experts: usize,
    n_rt: usize,
    n_cb: usize,
    orig_rank: u8,
    orig_shape: [3]usize,
    trellis: TensorEntry,
    scales: TensorEntry,
    signs_name: []const u8,
    signs_alias: ?[]const u8,
    signs: TensorEntry,
    signs_per_expert: bool,
    tied_weights: ?bool,
};

pub const VerifyOptions = struct {
    // Standalone headers may declare any supported feature. Directories supply the manifest set.
    aux_features: std.EnumSet(@import("auxiliary.zig").Kind) = .full,
    strict_utq: bool = true,
    strict_align: bool = false,
};

pub const ShardInfo = struct {
    arena: std.heap.ArenaAllocator,
    data_start: u64,
    file_bytes: u64,
    inode: ?std.Io.File.INode = null,
    aligned_16kb: bool,
    warning_unaligned: bool,
    is_passthrough: bool,
    has_rate_high: bool = false,
    tensors: std.StringArrayHashMapUnmanaged(TensorEntry),
    trellis_tensors: std.StringArrayHashMapUnmanaged(TrellisTensor),
    metadata: std.StringHashMapUnmanaged([]const u8),
    meta_cb: ?luts.CodebookId,

    pub fn deinit(self: *ShardInfo) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

const Span = struct { begin: u64, end: u64 };

fn isUpstreamPassthroughFormat(s: []const u8) bool {
    for ([_][]const u8{ "pt", "np", "tf", "flax", "mlx", "paddle" }) |tag| {
        if (std.mem.eql(u8, s, tag)) return true;
    }
    return false;
}

fn checkDims(experts: usize, n_rt: usize, n_cb: usize) !void {
    if (experts == 0 or n_rt == 0 or n_cb == 0) return error.InvalidTrellisTensor;
    if (experts > std.math.maxInt(i32)) return error.InvalidTrellisTensor;
    if (n_rt > std.math.maxInt(i32) / fmt.tile_rows) return error.InvalidTrellisTensor;
    if (n_cb > std.math.maxInt(i32) / fmt.tile_cols) return error.InvalidTrellisTensor;
}

/// Validates a `utq.v1` safetensors JSON header against `data_start` and total `file_bytes` without loading payload.
pub fn validateHeaderBytes(
    gpa: std.mem.Allocator,
    header_json: []const u8,
    data_start: u64,
    file_bytes: u64,
    opts: VerifyOptions,
) !ShardInfo {
    return validate(gpa, header_json, data_start, file_bytes, opts, .header);
}

fn validate(gpa: std.mem.Allocator, header_json: []const u8, data_start: u64, file_bytes: u64, opts: VerifyOptions, source: expert.Source) !ShardInfo {
    if (file_bytes < 16 or data_start < 9 or data_start > file_bytes) return error.InvalidHeaderLength;
    const payload_len: u64 = file_bytes - data_start;
    const aligned_16kb = (data_start % fmt.align_16k) == 0;
    if (!aligned_16kb and opts.strict_align) return error.UnalignedPayload;

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, header_json, .{}) catch return error.InvalidHeaderJson;
    if (parsed != .object) return error.InvalidHeaderJson;
    const hdr = parsed.object;

    const empty_meta: std.json.ObjectMap = .empty;
    const meta = if (hdr.get("__metadata__")) |mv| blk: {
        if (mv != .object) return error.InvalidMetadata;
        break :blk mv.object;
    } else empty_meta;

    var tensors: std.StringArrayHashMapUnmanaged(TensorEntry) = .empty;
    var spans: std.ArrayList(Span) = .empty;
    var has_trellis = false;
    var has_flat = false;
    var shard_flags: fchecks.ShardFlags = .{};

    var it = hdr.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        if (std.mem.endsWith(u8, name, ".trellis_flat")) {
            has_trellis = true;
            has_flat = true;
        }
        if (std.mem.endsWith(u8, name, ".trellis")) has_trellis = true;
        if (kv.value_ptr.* != .object) return error.InvalidHeaderJson;
        const obj = kv.value_ptr.object;
        const dt_v = obj.get("dtype") orelse return error.InvalidDType;
        if (dt_v != .string) return error.InvalidDType;
        const dtype = DType.parse(dt_v.string) orelse return error.InvalidDType;
        const sh_v = obj.get("shape") orelse return error.InvalidShape;
        if (sh_v != .array or sh_v.array.items.len > max_rank) return error.InvalidShape;
        var shape: [max_rank]usize = @splat(0);
        var expected: u64 = dtype.byteSize();
        for (sh_v.array.items, 0..) |dv, di| {
            if (dv != .integer or dv.integer < 0) return error.InvalidShape;
            const dim: usize = std.math.cast(usize, dv.integer) orelse return error.InvalidShape;
            shape[di] = dim;
            expected = std.math.mul(u64, expected, @intCast(dim)) catch return error.InvalidShape;
        }
        const off_v = obj.get("data_offsets") orelse return error.InvalidDataOffsets;
        if (off_v != .array or off_v.array.items.len != 2) return error.InvalidDataOffsets;
        const o0 = off_v.array.items[0];
        const o1 = off_v.array.items[1];
        if (o0 != .integer or o1 != .integer or o0.integer < 0 or o1.integer < o0.integer) {
            return error.InvalidDataOffsets;
        }
        const begin = std.math.cast(u64, o0.integer) orelse return error.InvalidDataOffsets;
        const end = std.math.cast(u64, o1.integer) orelse return error.InvalidDataOffsets;
        if (end > payload_len) return error.InvalidDataOffsets;
        if (end - begin != expected) return error.ByteSpanMismatch;

        if (std.mem.endsWith(u8, name, ".signs") and dtype != .u32) return error.InvalidSignsTensor;

        try spans.append(a, .{ .begin = begin, .end = end });
        try tensors.put(a, name, .{
            .name = name,
            .dtype = dtype,
            .rank = @intCast(sh_v.array.items.len),
            .shape = shape,
            .begin = begin,
            .end = end,
        });
    }

    for (tensors.keys()) |name| {
        for ([_][]const u8{ ".expert_bpw_x2", ".expert_codebook_id" }) |suffix| {
            if (!std.mem.endsWith(u8, name, suffix)) continue;
            const flat_name = try std.mem.concat(a, u8, &.{ name[0 .. name.len - suffix.len], ".trellis_flat" });
            if (!tensors.contains(flat_name)) return error.InvalidTrellisTensor;
        }
    }
    try smeta.checkAbiFlags(meta);
    if (meta.get("format_version")) |fv| if ((smeta.strictIntFromValue(fv) catch return error.InvalidMetadata) != 1) return error.InvalidMetadata;
    const has_utq_meta = smeta.hasUtqMetadata(meta);
    if (meta.get("format")) |fv| {
        if (fv != .string) return error.InvalidMetadata;
        const ok_passthrough = !opts.strict_utq and !has_trellis and !has_utq_meta and isUpstreamPassthroughFormat(fv.string);
        if (!std.mem.eql(u8, fv.string, fmt.schema_version) and !ok_passthrough) return error.InvalidMetadata;
    }
    if (opts.strict_utq or has_trellis or has_utq_meta) {
        if (meta.get("schema_version")) |sv| if (sv != .string or !std.mem.eql(u8, sv.string, fmt.schema_version)) return error.InvalidMetadata;
        if (meta.get("min_reader_version")) |mv| {
            const ver = smeta.strictIntFromValue(mv) catch return error.UnsupportedReaderVersion;
            if (ver < 1 or ver > fmt.max_reader_version) return error.UnsupportedReaderVersion;
        }
        if (meta.get("required_features_json")) |fv| {
            if (fv != .string) return error.UnsupportedRequiredFeature;
            shard_flags = try fchecks.parseShardFeatures(a, fv.string, opts.aux_features);
        }
        if (has_flat and !shard_flags.per_expert) return error.InvalidTrellisTensor;
        if (opts.strict_utq) {
            const mc = smeta.metaStr(meta, "mul_const") orelse return error.InvalidMulConst;
            if ((try smeta.parseHexOrDecU32(mc)) != fmt.mul_const) return error.InvalidMulConst;
            const bo = smeta.metaStr(meta, "bit_order") orelse return error.InvalidBitOrder;
            if (!std.mem.eql(u8, bo, fmt.bit_order)) return error.InvalidBitOrder;
            if (!has_flat and meta.get("codebook_id") == null and meta.get("codebook_map_json") == null) {
                return error.MissingCodebookMetadata;
            }
        }
    }

    std.mem.sort(Span, spans.items, {}, struct {
        fn lt(_: void, x: Span, y: Span) bool {
            return x.begin < y.begin or (x.begin == y.begin and x.end < y.end);
        }
    }.lt);
    var cur: u64 = 0;
    for (spans.items) |sp| {
        if (sp.begin != cur) return error.NonContiguousPayload;
        cur = sp.end;
    }
    if (cur != payload_len) return error.PayloadLengthMismatch;

    const maps = try smeta.parseMetaMaps(a, meta);

    var trellis_tensors: std.StringArrayHashMapUnmanaged(TrellisTensor) = .empty;
    var tit = tensors.iterator();
    while (tit.next()) |tkv| {
        const name = tkv.key_ptr.*;
        const flat = std.mem.endsWith(u8, name, ".trellis_flat");
        if (!flat and !std.mem.endsWith(u8, name, ".trellis")) continue;
        const te = tkv.value_ptr.*;
        const suffix: []const u8 = if (flat) ".trellis_flat" else ".trellis";
        const pfx = name[0 .. name.len - suffix.len];
        if (pfx.len == 0 or te.dtype != .u32) return error.InvalidTrellisTensor;
        if (flat) {
            if (te.rank != 1 or tensors.contains(try std.mem.concat(a, u8, &.{ pfx, ".trellis" })))
                return error.InvalidTrellisTensor;
            if (maps.meta_rate != null or (maps.rate_map != null and maps.rate_map.?.contains(pfx)))
                return error.ConflictingRate;
            if (maps.meta_cb != null or (maps.cb_map != null and maps.cb_map.?.contains(pfx)))
                return error.ConflictingCodebook;
        } else {
            if (te.rank != 3 and te.rank != 4) return error.InvalidTrellisTensor;
            const dims = te.shape;
            try checkDims(if (te.rank == 4) dims[0] else 1, dims[te.rank - 3], dims[te.rank - 2]);
        }
        const scales_name = try std.fmt.allocPrint(a, "{s}.scales", .{pfx});
        const scales = tensors.get(scales_name) orelse return error.MissingCompanionTensor;
        if (scales.dtype != .f32) return error.InvalidScalesTensor;
        const signs_direct = try std.fmt.allocPrint(a, "{s}.signs", .{pfx});
        const has_direct = tensors.contains(signs_direct);
        if (maps.signs_aliases.get(pfx)) |al| {
            if (has_direct or std.mem.eql(u8, al, signs_direct)) return error.ConflictingSignsAlias;
        }
        const signs_name = if (has_direct) signs_direct else (maps.signs_aliases.get(pfx) orelse return error.MissingCompanionTensor);
        if (!std.mem.endsWith(u8, signs_name, ".signs")) return error.InvalidSignsTensor;
        const signs_t = tensors.get(signs_name) orelse return error.MissingCompanionTensor;
        if (signs_t.dtype != .u32) return error.InvalidSignsTensor;
        if (flat and (scales.rank != 2 or scales.shape[1] % fmt.tile_rows != 0)) return error.InvalidScalesTensor;
        if (flat and (signs_t.rank < 1 or signs_t.rank > 2)) return error.InvalidSignsTensor;
        const is_moe = flat or te.rank == 4;
        const experts = if (flat) scales.shape[0] else if (is_moe) te.shape[0] else 1;
        const n_rt = if (flat) scales.shape[1] / fmt.tile_rows else te.shape[te.rank - 3];
        const n_cb = if (flat) try std.math.mul(usize, signs_t.shape[signs_t.rank - 1], 4) else te.shape[te.rank - 2];
        const nw = if (flat) 0 else te.shape[te.rank - 1];
        if (flat) try checkDims(experts, n_rt, n_cb);
        if (!flat and (nw % 4 != 0 or nw < 8 or nw > 64)) return error.InvalidTrellisTensor;
        const rx2: u8 = @intCast(nw / 4);
        const n_rows = std.math.mul(usize, n_rt, fmt.tile_rows) catch return error.InvalidTrellisTensor;
        const k_cols = std.math.mul(usize, n_cb, fmt.tile_cols) catch return error.InvalidTrellisTensor;
        if (k_cols % fmt.hadamard_block != 0) return error.InvalidTrellisTensor;

        const explicit_kind = maps.kind_map.get(pfx);
        if (explicit_kind) |km| {
            if (km == .moe and !is_moe) return error.KindRankMismatch;
            if ((km == .dense or km == .embedding) and is_moe) return error.KindRankMismatch;
        }
        const kind: fmt.Kind = fmt.inferKind(pfx, is_moe, explicit_kind);

        var orig_rank: u8 = 0;
        var orig_shape: [3]usize = .{ 0, 0, 0 };
        if (maps.orig_shapes.get(pfx)) |ov| {
            if (ov != .array) return error.InvalidOrigShape;
            const exp_rank: usize = if (is_moe) 3 else 2;
            if (ov.array.items.len != exp_rank) return error.InvalidOrigShape;
            const padded = if (is_moe) [3]usize{ experts, n_rows, k_cols } else [3]usize{ n_rows, k_cols, 0 };
            for (ov.array.items, 0..) |dv, di| {
                if (dv != .integer or dv.integer <= 0) return error.InvalidOrigShape;
                const d: usize = std.math.cast(usize, dv.integer) orelse return error.InvalidOrigShape;
                if (d > padded[di]) return error.InvalidOrigShape;
                orig_shape[di] = d;
            }
            if (is_moe and orig_shape[0] != experts) return error.InvalidOrigShape;
            orig_rank = @intCast(exp_rank);
        }

        if (is_moe) {
            if (scales.rank != 2 or scales.shape[0] != experts or scales.shape[1] != n_rows) return error.InvalidScalesTensor;
        } else {
            if (scales.rank != 1 or scales.shape[0] != n_rows) return error.InvalidScalesTensor;
        }

        const k_words = k_cols / 32;
        var signs_per_expert = false;
        if (signs_t.rank == 1 and signs_t.shape[0] == k_words) {
            signs_per_expert = false;
        } else if (is_moe and signs_t.rank == 2 and signs_t.shape[0] == experts and signs_t.shape[1] == k_words) {
            signs_per_expert = true;
        } else {
            return error.InvalidSignsTensor;
        }

        if (maps.meta_rate) |mr| if (mr != rx2) return error.ConflictingRate;
        if (maps.rate_map) |*rm| if (rm.get(pfx)) |pr| if (pr != rx2) return error.ConflictingRate;

        const resolved_cb: ?luts.CodebookId = if (maps.cb_map) |*cm| cm.get(pfx) else maps.meta_cb;
        const per_expert = if (flat) try source.read(a, &tensors, pfx, experts, n_rt, n_cb, te.shape[0]) else null;
        if (!flat and opts.strict_utq) {
            const cid = resolved_cb orelse return error.MissingCodebookMetadata;
            if (!luts.validRateCodebook(rx2, cid)) return error.InvalidRateCodebook;
        }

        try trellis_tensors.put(a, pfx, .{
            .prefix = pfx,
            .kind = kind,
            .codebook = resolved_cb,
            .bpw_x2 = rx2,
            .per_expert = per_expert,
            .is_moe = is_moe,
            .experts = experts,
            .n_rt = n_rt,
            .n_cb = n_cb,
            .orig_rank = orig_rank,
            .orig_shape = orig_shape,
            .trellis = te,
            .scales = scales,
            .signs_name = signs_name,
            .signs_alias = maps.signs_aliases.get(pfx),
            .signs = signs_t,
            .signs_per_expert = signs_per_expert,
            .tied_weights = maps.tied_weights.get(pfx),
        });
    }
    try smeta.reconcileMetaMaps(&maps, &trellis_tensors, &tensors);
    var has_rate_high = false;
    for (trellis_tensors.values()) |tt| {
        if (tt.per_expert) |r| {
            if ((r.pair_mask & fchecks.rate_high_pair_mask) != 0) has_rate_high = true;
        } else if (tt.bpw_x2 >= 13) {
            has_rate_high = true;
        }
    }
    if (opts.strict_utq or has_trellis or has_utq_meta) {
        try fchecks.checkShardRateHigh(has_rate_high, shard_flags.rate_high);
    }

    if (meta.get("utq_role")) |rv| {
        if (rv != .string) return error.InvalidMetadata;
        const role = std.mem.trim(u8, rv.string, " \t\r\n");
        if (std.mem.eql(u8, role, "passthrough")) {
            if (trellis_tensors.count() > 0) return error.InvalidMetadata;
        } else if (std.mem.eql(u8, role, "utq") or
            std.mem.eql(u8, role, "embed") or
            std.mem.eql(u8, role, "lm_head"))
        {
            if (trellis_tensors.count() == 0) return error.InvalidMetadata;
        } else return error.InvalidMetadata;
    }
    var metadata_copy: std.StringHashMapUnmanaged([]const u8) = .empty;
    var mit = meta.iterator();
    while (mit.next()) |mkv| {
        if (mkv.value_ptr.* != .string) return error.InvalidMetadata;
        try metadata_copy.put(a, mkv.key_ptr.*, mkv.value_ptr.string);
    }
    const is_passthrough = trellis_tensors.count() == 0;
    return .{
        .arena = arena,
        .data_start = data_start,
        .file_bytes = file_bytes,
        .aligned_16kb = aligned_16kb,
        .warning_unaligned = !aligned_16kb,
        .is_passthrough = is_passthrough,
        .has_rate_high = has_rate_high,
        .tensors = tensors,
        .trellis_tensors = trellis_tensors,
        .metadata = metadata_copy,
        .meta_cb = maps.meta_cb,
    };
}

/// Validates a `utq.v1` safetensors byte slice and returns owned header/trellis descriptors.
pub fn validateBytes(gpa: std.mem.Allocator, raw: []const u8, opts: VerifyOptions) !ShardInfo {
    if (raw.len < 16) return error.FileTooSmall;
    const hdr_len_u64 = std.mem.readInt(u64, raw[0..8], .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > max_header_bytes or hdr_len_u64 > raw.len - 8) {
        return error.InvalidHeaderLength;
    }
    const hdr_len: usize = @intCast(hdr_len_u64);
    const data_start: u64 = 8 + hdr_len_u64;
    return validate(gpa, raw[8 .. 8 + hdr_len], data_start, raw.len, opts, .{ .bytes = raw[8 + hdr_len ..] });
}

/// Validates an open `.safetensors` file handle with bounded reads of its header and any expert tables.
pub fn validateFileHandle(gpa: std.mem.Allocator, io: std.Io, file: std.Io.File, opts: VerifyOptions) !ShardInfo {
    const st = try file.stat(io);
    const file_bytes = st.size;
    if (file_bytes < 16) return error.FileTooSmall;
    var len_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_buf, 0) != 8) return error.FileTooSmall;
    const hdr_len_u64 = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > max_header_bytes or hdr_len_u64 > file_bytes - 8) {
        return error.InvalidHeaderLength;
    }
    const hdr_len: usize = @intCast(hdr_len_u64);
    const hdr_buf = try gpa.alloc(u8, hdr_len);
    defer gpa.free(hdr_buf);
    if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.InvalidHeaderLength;
    var header = try validate(gpa, hdr_buf, 8 + hdr_len_u64, file_bytes, opts, .{ .disk = .{ .io = io, .file = file, .start = 8 + hdr_len_u64 } });
    header.inode = st.inode;
    return header;
}

/// Validates a `.safetensors` shard file on disk without loading its weight planes.
pub fn validateFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8, opts: VerifyOptions) !ShardInfo {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    return validateFileHandle(gpa, io, file, opts);
}

test "utq shard: rejects truncated header and empty buffer" {
    try std.testing.expectError(error.FileTooSmall, validateBytes(std.testing.allocator, "short", .{}));
    var bad_hdr: [16]u8 = @splat(0);
    std.mem.writeInt(u64, bad_hdr[0..8], 999, .little);
    try std.testing.expectError(error.InvalidHeaderLength, validateBytes(std.testing.allocator, &bad_hdr, .{}));
}
