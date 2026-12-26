//! JSON manifest codec for 4 KiB-aligned DeepSeek-V4.1 SSD routed-expert packs (EXL3 and native MXFP4).
const std = @import("std");
const espa = @import("core").espa_expert_stream;
const Io = std.Io;

pub const format_name = "dsv41-ssd-expert-pack";
pub const manifest_version: u32 = 1;

/// Per-projection metadata for one EXL3 expert row (`w1`, `w3`, `w2` order).
pub const Exl3ProjMeta = struct {
    k2: u16 = 0,
    byte_len: u64 = 0,
};

/// Owned manifest state loaded from or written to `experts-r<R>of<W>.manifest.json`.
pub const Loaded = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    world: u32,
    layer_indices: []u32,
    pack_manifest: espa.RowPackManifest,
    exl3_meta: ?[][3]Exl3ProjMeta = null,

    pub fn deinit(self: *Loaded) void {
        if (self.exl3_meta) |m| self.allocator.free(m);
        self.pack_manifest.deinit();
        self.allocator.free(self.layer_indices);
        self.* = undefined;
    }
};

pub const ManifestError = error{
    BadManifest,
    UnsupportedManifestVersion,
    UnsupportedWeightFormat,
    RowCountMismatch,
    LayerCountMismatch,
    InvalidHexDigest,
};

pub fn fileName(buf: []u8, rank: u32, world: u32) ![]u8 {
    return std.fmt.bufPrint(buf, "experts-r{d}of{d}.manifest.json", .{ rank, world });
}

fn formatTag(fmt: espa.WeightFormat) ManifestError![]const u8 {
    return switch (fmt) {
        .exl3 => "exl3",
        .mxfp4 => "mxfp4",
        else => error.UnsupportedWeightFormat,
    };
}

fn parseFormatTag(tag: []const u8) ManifestError!espa.WeightFormat {
    if (std.mem.eql(u8, tag, "exl3")) return .exl3;
    if (std.mem.eql(u8, tag, "mxfp4")) return .mxfp4;
    return error.UnsupportedWeightFormat;
}

/// Renders a deterministic JSON manifest for `pack_manifest`, `layer_indices`, and optional EXL3 row metadata.
pub fn render(
    allocator: std.mem.Allocator,
    rank: u32,
    world: u32,
    layer_indices: []const u32,
    pack_manifest: *const espa.RowPackManifest,
    exl3_meta: ?[]const [3]Exl3ProjMeta,
) ![]u8 {
    const layout = pack_manifest.layout;
    if (layer_indices.len != layout.num_layers) return error.LayerCountMismatch;
    const total: usize = @intCast(layout.total_experts);
    if (exl3_meta) |m| {
        if (layout.format != .exl3 or m.len != total) return error.RowCountMismatch;
    } else if (layout.format == .exl3) {
        return error.BadManifest;
    }
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print(
        "{{\"format\":\"{s}\",\"version\":{d},\"weight_format\":\"{s}\",\"rank\":{d},\"world\":{d}," ++
            "\"num_layers\":{d},\"experts_per_layer\":{d},\"base_offset\":{d},\"payload_bytes\":{d}," ++
            "\"stride_bytes\":{d},\"total_bytes\":{d},\"layer_indices\":[",
        .{
            format_name,
            manifest_version,
            try formatTag(layout.format),
            rank,
            world,
            layout.num_layers,
            layout.experts_per_layer,
            layout.base_offset,
            layout.payload_bytes,
            layout.stride_bytes,
            layout.total_bytes,
        },
    );
    for (layer_indices, 0..) |layer_id, i| {
        if (i != 0) try w.writeByte(',');
        try w.print("{d}", .{layer_id});
    }
    try w.writeAll("],\"tensors\":[");
    for (0..layout.tensor_count) |i| {
        if (i != 0) try w.writeByte(',');
        const span = layout.tensor_spans[i];
        try w.print(
            "{{\"offset\":{d},\"byte_len\":{d},\"align_bytes\":{d}}}",
            .{ span.offset, span.byte_len, span.align_bytes },
        );
    }
    try w.writeAll("],\"rows\":[");
    for (0..total) |idx| {
        const id = try layout.expertFromFlat(idx);
        const digest = try pack_manifest.getDigest(id);
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (idx != 0) try w.writeByte(',');
        if (exl3_meta) |m| {
            const row_m = m[idx];
            try w.print(
                "{{\"sha256\":\"{s}\",\"exl3\":[[{d},{d}],[{d},{d}],[{d},{d}]]}}",
                .{
                    &hex,
                    row_m[0].k2,
                    row_m[0].byte_len,
                    row_m[1].k2,
                    row_m[1].byte_len,
                    row_m[2].k2,
                    row_m[2].byte_len,
                },
            );
        } else {
            try w.print("{{\"sha256\":\"{s}\"}}", .{&hex});
        }
    }
    try w.writeAll("]}\n");
    return out.toOwnedSlice();
}

pub const max_staging_attempts: usize = 16;

pub const StagedFile = struct {
    file: Io.File,
    name: []const u8,
};

pub const PublishFault = enum { none, fail_manifest_stage, fail_manifest_rename };

pub fn formatUniqueName(io: Io, out_buf: []u8, base: []const u8, tag: []const u8) ![]const u8 {
    var nonce: [8]u8 = undefined;
    io.random(&nonce);
    const hex = std.fmt.bytesToHex(nonce, .lower);
    return std.fmt.bufPrint(out_buf, ".{s}.{s}.{s}", .{ base, tag, &hex });
}

/// Creates a unique exclusive staging file in `dir`, retrying on name collisions.
pub fn createExclusiveStage(io: Io, dir: Io.Dir, base: []const u8, tag: []const u8, out_buf: []u8) !StagedFile {
    for (0..max_staging_attempts) |_| {
        const cand = try formatUniqueName(io, out_buf, base, tag);
        const file = dir.createFile(io, cand, .{ .exclusive = true, .truncate = true }) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        return .{ .file = file, .name = cand };
    }
    return error.PathAlreadyExists;
}

/// Stages and syncs the JSON manifest to a unique exclusive temporary file without touching the published manifest.
pub fn stageExclusive(
    allocator: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    rank: u32,
    world: u32,
    layer_indices: []const u32,
    pack_manifest: *const espa.RowPackManifest,
    exl3_meta: ?[]const [3]Exl3ProjMeta,
    stage_buf: []u8,
) ![]const u8 {
    const json = try render(allocator, rank, world, layer_indices, pack_manifest, exl3_meta);
    defer allocator.free(json);
    var name_buf: [64]u8 = undefined;
    const name = try fileName(&name_buf, rank, world);
    const staged = try createExclusiveStage(io, dir, name, "tmp", stage_buf);
    var closed = false;
    errdefer {
        if (!closed) staged.file.close(io);
        dir.deleteFile(io, staged.name) catch {};
    }
    try staged.file.writePositionalAll(io, json, 0);
    try staged.file.sync(io);
    staged.file.close(io);
    closed = true;
    return staged.name;
}

/// Publishes staged binary and manifest files as a pair, restoring the previous binary if manifest publish fails.
pub fn publishPair(
    io: Io,
    dir: Io.Dir,
    bin_stage: []const u8,
    bin_final: []const u8,
    man_stage: []const u8,
    man_final: []const u8,
    fault: PublishFault,
) !void {
    var bak_buf: [128]u8 = undefined;
    var bak_name: []const u8 = &.{};
    var have_backup = false;
    for (0..max_staging_attempts) |_| {
        const cand = try formatUniqueName(io, &bak_buf, bin_final, "bak");
        dir.access(io, cand, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                bak_name = cand;
                break;
            },
            else => return err,
        };
    }
    if (bak_name.len == 0) return error.PathAlreadyExists;

    dir.rename(bin_final, dir, bak_name, io) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
    if (dir.access(io, bak_name, .{})) |_| {
        have_backup = true;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    dir.rename(bin_stage, dir, bin_final, io) catch |err| {
        if (have_backup) dir.rename(bak_name, dir, bin_final, io) catch {};
        return err;
    };

    const man_res: anyerror!void = if (fault == .fail_manifest_rename)
        error.ManifestPublishFailed
    else
        dir.rename(man_stage, dir, man_final, io);

    man_res catch |err| {
        if (have_backup) {
            dir.rename(bak_name, dir, bin_final, io) catch {};
        } else {
            dir.deleteFile(io, bin_final) catch {};
        }
        return err;
    };

    if (have_backup) dir.deleteFile(io, bak_name) catch {};
}

/// Writes the JSON manifest atomically via a unique exclusive staged file and rename.
pub fn writeAtomic(
    allocator: std.mem.Allocator,
    io: Io,
    dir: Io.Dir,
    rank: u32,
    world: u32,
    layer_indices: []const u32,
    pack_manifest: *const espa.RowPackManifest,
    exl3_meta: ?[]const [3]Exl3ProjMeta,
) !void {
    var name_buf: [64]u8 = undefined;
    const name = try fileName(&name_buf, rank, world);
    var stage_buf: [128]u8 = undefined;
    const staged = try stageExclusive(allocator, io, dir, rank, world, layer_indices, pack_manifest, exl3_meta, &stage_buf);
    errdefer dir.deleteFile(io, staged) catch {};
    try dir.rename(staged, dir, name, io);
}

fn reqInt(comptime T: type, obj: std.json.ObjectMap, key: []const u8) ManifestError!T {
    const v = obj.get(key) orelse return error.BadManifest;
    if (v != .integer or v.integer < 0) return error.BadManifest;
    return std.math.cast(T, v.integer) orelse error.BadManifest;
}

fn reqStr(obj: std.json.ObjectMap, key: []const u8) ManifestError![]const u8 {
    const v = obj.get(key) orelse return error.BadManifest;
    return if (v == .string) v.string else error.BadManifest;
}

fn reqArr(obj: std.json.ObjectMap, key: []const u8) ManifestError![]const std.json.Value {
    const v = obj.get(key) orelse return error.BadManifest;
    return if (v == .array) v.array.items else error.BadManifest;
}

fn parseHexDigest(hex: []const u8) ManifestError![32]u8 {
    if (hex.len != 64) return error.InvalidHexDigest;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, hex) catch return error.InvalidHexDigest;
    return out;
}

/// Parses and validates a JSON manifest back into an owned `Loaded` manifest structure.
pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !Loaded {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return error.BadManifest;
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadManifest;
    const root = parsed.value.object;
    if (!std.mem.eql(u8, try reqStr(root, "format"), format_name)) return error.BadManifest;
    if (try reqInt(u32, root, "version") != manifest_version) return error.UnsupportedManifestVersion;

    const fmt = try parseFormatTag(try reqStr(root, "weight_format"));
    const rank = try reqInt(u32, root, "rank");
    const world = try reqInt(u32, root, "world");
    if (world == 0 or rank >= world) return error.BadManifest;
    const num_layers = try reqInt(u16, root, "num_layers");
    const experts_per_layer = try reqInt(u16, root, "experts_per_layer");
    const base_offset = try reqInt(u64, root, "base_offset");
    const want_payload = try reqInt(u64, root, "payload_bytes");
    const want_stride = try reqInt(u64, root, "stride_bytes");
    const want_total = try reqInt(u64, root, "total_bytes");

    const layer_vals = try reqArr(root, "layer_indices");
    if (layer_vals.len != num_layers) return error.LayerCountMismatch;
    const layer_indices = try allocator.alloc(u32, num_layers);
    errdefer allocator.free(layer_indices);
    for (layer_vals, layer_indices) |v, *dst| {
        if (v != .integer or v.integer < 0) return error.BadManifest;
        dst.* = std.math.cast(u32, v.integer) orelse return error.BadManifest;
    }

    const tensor_vals = try reqArr(root, "tensors");
    const want_tensors: usize = if (fmt == .exl3) 3 else 6;
    if (tensor_vals.len != want_tensors) return error.BadManifest;
    var specs: [espa.max_tensors_per_expert]espa.TensorSpec = undefined;
    for (tensor_vals, 0..) |tv, i| {
        if (tv != .object) return error.BadManifest;
        specs[i] = .{
            .byte_len = try reqInt(u64, tv.object, "byte_len"),
            .align_bytes = try reqInt(u32, tv.object, "align_bytes"),
        };
    }
    const layout = try espa.RowLayout.init(.{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .format = fmt,
        .base_offset = base_offset,
        .tensors = specs[0..tensor_vals.len],
    });
    if (layout.payload_bytes != want_payload or layout.stride_bytes != want_stride or layout.total_bytes != want_total) {
        return error.BadManifest;
    }
    for (tensor_vals, 0..) |tv, i| {
        if (try reqInt(u64, tv.object, "offset") != layout.tensor_spans[i].offset) return error.BadManifest;
    }

    var pack_manifest = try espa.RowPackManifest.init(allocator, layout);
    errdefer pack_manifest.deinit();
    const row_vals = try reqArr(root, "rows");
    const total: usize = @intCast(layout.total_experts);
    if (row_vals.len != total) return error.RowCountMismatch;

    var exl3_meta: ?[][3]Exl3ProjMeta = null;
    errdefer if (exl3_meta) |m| allocator.free(m);
    if (fmt == .exl3) exl3_meta = try allocator.alloc([3]Exl3ProjMeta, total);

    for (row_vals, 0..) |rv, idx| {
        if (rv != .object) return error.BadManifest;
        const digest = try parseHexDigest(try reqStr(rv.object, "sha256"));
        try pack_manifest.setDigest(try layout.expertFromFlat(idx), digest);
        if (exl3_meta) |m| {
            const ev = try reqArr(rv.object, "exl3");
            if (ev.len != 3) return error.BadManifest;
            for (ev, 0..) |pair, p_i| {
                if (pair != .array or pair.array.items.len != 2) return error.BadManifest;
                const a = pair.array.items[0];
                const b = pair.array.items[1];
                if (a != .integer or b != .integer or a.integer <= 0 or b.integer <= 0) return error.BadManifest;
                const k2 = std.math.cast(u16, a.integer) orelse return error.BadManifest;
                const blen = std.math.cast(u64, b.integer) orelse return error.BadManifest;
                if (blen > layout.tensor_spans[p_i].byte_len) return error.BadManifest;
                m[idx][p_i] = .{ .k2 = k2, .byte_len = blen };
            }
        }
    }
    return .{
        .allocator = allocator,
        .rank = rank,
        .world = world,
        .layer_indices = layer_indices,
        .pack_manifest = pack_manifest,
        .exl3_meta = exl3_meta,
    };
}

/// Reads and validates `experts-r<R>of<W>.manifest.json` from `dir`.
pub fn read(allocator: std.mem.Allocator, io: Io, dir: Io.Dir, rank: u32, world: u32) !Loaded {
    var name_buf: [64]u8 = undefined;
    const name = try fileName(&name_buf, rank, world);
    const bytes = try dir.readFileAlloc(io, name, allocator, .limited(128 << 20));
    defer allocator.free(bytes);
    const loaded = try parse(allocator, bytes);
    if (loaded.rank != rank or loaded.world != world) {
        var tmp = loaded;
        tmp.deinit();
        return error.BadManifest;
    }
    return loaded;
}
