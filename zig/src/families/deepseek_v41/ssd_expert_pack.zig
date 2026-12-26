//! 4 KiB-aligned SSD routed-expert pack layout, streaming builder, SHA-256 verifier, and opt-in env config.
const std = @import("std");
const core = @import("core");
const espa = core.espa_expert_stream;
const environment = @import("sys").environment;
const plan = @import("plan.zig");
const Pack = @import("pack.zig").Pack;
const names = @import("names.zig");
const reads = @import("pack_read.zig");
const stage_release = @import("stage_release.zig");
const Share = @import("partition.zig").Share;
pub const manifest = @import("ssd_expert_manifest.zig");
pub const Exl3ProjMeta = manifest.Exl3ProjMeta;

const Io = std.Io;

pub const header_magic = "TFESPA01";
pub const header_version: u32 = 1;
pub const header_bytes: usize = @intCast(espa.page_align);
pub const tensor_align: u32 = 64;
const bytes_per_gib: f64 = 1024.0 * 1024.0 * 1024.0;

/// Canonical projection order inside a packed expert row: gate (w1), up (w3), down (w2).
const proj_order = [_]usize{ 0, 2, 1 };

pub const PackError = error{
    InvalidSsdBudget,
    NoRoutedLayers,
    UnsupportedExpertFormat,
    InconsistentExpertLayout,
    BadHeader,
    UnsupportedHeaderVersion,
    HeaderMismatch,
    SourceByteMismatch,
    PackSizeMismatch,
};

/// Opt-in SSD expert residency settings read from the process environment (unset keeps resident path unchanged).
pub const SsdConfig = struct {
    gib: f64 = 0.0,
    dir: ?[]const u8 = null,

    pub fn fromEnv() !SsdConfig {
        const gib = try environment.read(f64, "TF_DSV41_SSD_EXPERTS_GIB", 0.0);
        const dir = try environment.path(
            "TF_DSV41_SSD_EXPERTS_DIR",
            environment.Process.get(.{}, "TF_DSV41_SSD_EXPERTS_DIR"),
        );
        return .{ .gib = gib, .dir = dir };
    }

    /// Resolves unified-memory cache sizing; returns `.disabled` when off or `.fallback_unconfigured` if dir is unset.
    pub fn resolve(self: SsdConfig, layout: espa.RowLayout, min_active_slots: u32) !SsdResolution {
        if (!std.math.isFinite(self.gib) or self.gib < 0.0) return error.InvalidSsdBudget;
        if (self.gib == 0.0) return .disabled;
        const dir = self.dir orelse return .{ .fallback_unconfigured = self.gib };
        const raw = self.gib * bytes_per_gib;
        if (!std.math.isFinite(raw) or raw >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) {
            return error.InvalidSsdBudget;
        }
        const budget_bytes: u64 = @intFromFloat(@floor(raw));
        const cache = try espa.CacheConfig.fromBudgets(
            layout.num_layers,
            layout.experts_per_layer,
            layout.stride_bytes,
            budget_bytes,
            budget_bytes,
            true,
        );
        if (min_active_slots > 0 and cache.gpu_slots < min_active_slots) return error.InsufficientTierCapacity;
        return .{ .active = .{ .dir = dir, .budget_bytes = budget_bytes, .cache = cache } };
    }
};

pub const ActiveSsdTier = struct {
    dir: []const u8,
    budget_bytes: u64,
    cache: espa.CacheConfig,
};

pub const SsdResolution = union(enum) {
    disabled,
    fallback_unconfigured: f64,
    active: ActiveSsdTier,
};

pub fn packFileName(buf: []u8, rank: u32, world: u32) ![]u8 {
    return std.fmt.bufPrint(buf, "experts-r{d}of{d}.bin", .{ rank, world });
}

/// Fixed 4 KiB binary header placed at offset 0 of `experts-r<R>of<W>.bin`.
pub const Header = struct {
    rank: u32,
    world: u32,
    layout: espa.RowLayout,

    pub fn encode(self: Header) [header_bytes]u8 {
        var b: [header_bytes]u8 = @splat(0);
        @memcpy(b[0..8], header_magic);
        std.mem.writeInt(u32, b[8..12], header_version, .little);
        b[12] = @backingInt(self.layout.format);
        b[13] = self.layout.tensor_count;
        std.mem.writeInt(u16, b[14..16], self.layout.num_layers, .little);
        std.mem.writeInt(u16, b[16..18], self.layout.experts_per_layer, .little);
        std.mem.writeInt(u32, b[20..24], self.rank, .little);
        std.mem.writeInt(u32, b[24..28], self.world, .little);
        std.mem.writeInt(u64, b[32..40], self.layout.base_offset, .little);
        std.mem.writeInt(u64, b[40..48], self.layout.payload_bytes, .little);
        std.mem.writeInt(u64, b[48..56], self.layout.stride_bytes, .little);
        std.mem.writeInt(u64, b[56..64], self.layout.total_bytes, .little);
        for (0..self.layout.tensor_count) |i| {
            const at = 64 + i * 24;
            const span = self.layout.tensor_spans[i];
            std.mem.writeInt(u64, b[at..][0..8], span.offset, .little);
            std.mem.writeInt(u64, b[at + 8 ..][0..8], span.byte_len, .little);
            std.mem.writeInt(u32, b[at + 16 ..][0..4], span.align_bytes, .little);
        }
        return b;
    }

    pub fn parse(raw: []const u8, file_size: u64) !Header {
        if (raw.len != header_bytes) return error.BadHeader;
        if (!std.mem.eql(u8, raw[0..8], header_magic)) return error.BadHeader;
        if (std.mem.readInt(u32, raw[8..12], .little) != header_version) return error.UnsupportedHeaderVersion;
        const fmt = std.enums.fromInt(espa.WeightFormat, raw[12]) orelse return error.BadHeader;
        const want_tensors: u8 = switch (fmt) {
            .exl3 => 3,
            .mxfp4 => 6,
            else => return error.UnsupportedExpertFormat,
        };
        const tensor_count = raw[13];
        if (tensor_count != want_tensors) return error.BadHeader;
        if (raw[18] != 0 or raw[19] != 0) return error.BadHeader;
        if (std.mem.readInt(u32, raw[28..32], .little) != 0) return error.BadHeader;
        const num_layers = std.mem.readInt(u16, raw[14..16], .little);
        const experts_per_layer = std.mem.readInt(u16, raw[16..18], .little);
        const rank = std.mem.readInt(u32, raw[20..24], .little);
        const world = std.mem.readInt(u32, raw[24..28], .little);
        if (world == 0 or rank >= world) return error.BadHeader;
        const base_offset = std.mem.readInt(u64, raw[32..40], .little);
        if (base_offset != header_bytes) return error.BadHeader;
        const want_payload = std.mem.readInt(u64, raw[40..48], .little);
        const want_stride = std.mem.readInt(u64, raw[48..56], .little);
        const want_total = std.mem.readInt(u64, raw[56..64], .little);

        var specs: [espa.max_tensors_per_expert]espa.TensorSpec = undefined;
        var span_offsets: [espa.max_tensors_per_expert]u64 = undefined;
        for (0..tensor_count) |i| {
            const at = 64 + i * 24;
            span_offsets[i] = std.mem.readInt(u64, raw[at..][0..8], .little);
            const byte_len = std.mem.readInt(u64, raw[at + 8 ..][0..8], .little);
            const align_bytes = std.mem.readInt(u32, raw[at + 16 ..][0..4], .little);
            if (std.mem.readInt(u32, raw[at + 20 ..][0..4], .little) != 0) return error.BadHeader;
            specs[i] = .{ .byte_len = byte_len, .align_bytes = align_bytes };
        }
        const tail_start = 64 + @as(usize, tensor_count) * 24;
        if (!std.mem.allEqual(u8, raw[tail_start..header_bytes], 0)) return error.BadHeader;

        const layout = try espa.RowLayout.init(.{
            .num_layers = num_layers,
            .experts_per_layer = experts_per_layer,
            .format = fmt,
            .base_offset = base_offset,
            .tensors = specs[0..tensor_count],
        });
        if (layout.payload_bytes != want_payload or layout.stride_bytes != want_stride or layout.total_bytes != want_total) {
            return error.BadHeader;
        }
        for (0..tensor_count) |i| {
            if (layout.tensor_spans[i].offset != span_offsets[i]) return error.BadHeader;
        }
        const expected_size = std.math.add(u64, base_offset, layout.total_bytes) catch return error.Overflow;
        if (file_size != expected_size) return error.PackSizeMismatch;
        return .{ .rank = rank, .world = world, .layout = layout };
    }
};

/// Resolved 4 KiB-aligned row layout and per-layer/per-expert metadata derived from a `plan.Plan`.
pub const PlanLayout = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    world: u32,
    layout: espa.RowLayout,
    layer_indices: []u32,
    exl3_meta: ?[][3]Exl3ProjMeta = null,

    pub fn deinit(self: *PlanLayout) void {
        if (self.exl3_meta) |m| self.allocator.free(m);
        self.allocator.free(self.layer_indices);
        self.* = undefined;
    }
};

fn validateProjOrder(lp: *const plan.LayerPlan) PackError!void {
    if (lp.experts[0].proj != .w1 or lp.experts[1].proj != .w2 or lp.experts[2].proj != .w3) {
        return error.InconsistentExpertLayout;
    }
}

/// Derives a 4 KiB-aligned `espa.RowLayout` covering all routed layers in `pl` (both EXL3 and MXFP4).
pub fn layoutFromPlan(allocator: std.mem.Allocator, pl: *const plan.Plan) !PlanLayout {
    if (pl.layers.len == 0) return error.NoRoutedLayers;
    const num_layers = std.math.cast(u16, pl.layers.len) orelse return error.Overflow;
    const layer_indices = try allocator.alloc(u32, pl.layers.len);
    errdefer allocator.free(layer_indices);

    try validateProjOrder(&pl.layers[0]);
    const is_exl3 = switch (pl.layers[0].experts[0].form) {
        .exl3 => true,
        .mxfp4 => false,
        .tfq6 => return error.UnsupportedExpertFormat,
    };

    if (is_exl3) {
        const count = pl.layers[0].experts[0].form.exl3.layout.count();
        const experts_per_layer = std.math.cast(u16, count) orelse return error.Overflow;
        var max_bytes = [3]u64{ 0, 0, 0 };
        for (pl.layers, layer_indices) |*lp, *lid| {
            try validateProjOrder(lp);
            lid.* = lp.index;
            for (proj_order, 0..) |pi, slot| {
                const ex = switch (lp.experts[pi].form) {
                    .exl3 => |x| x,
                    else => return error.UnsupportedExpertFormat,
                };
                if (ex.parts.len != count) return error.InconsistentExpertLayout;
                for (ex.parts) |part| max_bytes[slot] = @max(max_bytes[slot], part.trellis.bytes());
            }
        }
        const specs = [_]espa.TensorSpec{
            .{ .byte_len = max_bytes[0], .align_bytes = tensor_align },
            .{ .byte_len = max_bytes[1], .align_bytes = tensor_align },
            .{ .byte_len = max_bytes[2], .align_bytes = tensor_align },
        };
        const layout = try espa.RowLayout.init(.{
            .num_layers = num_layers,
            .experts_per_layer = experts_per_layer,
            .format = .exl3,
            .base_offset = header_bytes,
            .tensors = &specs,
        });
        const meta = try allocator.alloc([3]Exl3ProjMeta, @intCast(layout.total_experts));
        errdefer allocator.free(meta);
        for (pl.layers, 0..) |*lp, li| {
            for (0..count) |e| {
                const flat = try layout.flatIndex(.{ .layer = @intCast(li), .expert = @intCast(e) });
                for (proj_order, 0..) |pi, slot| {
                    const part = lp.experts[pi].form.exl3.parts[e];
                    meta[flat][slot] = .{
                        .k2 = @intCast(part.group.k2()),
                        .byte_len = part.trellis.bytes(),
                    };
                }
            }
        }
        return .{
            .allocator = allocator,
            .rank = pl.rank,
            .world = pl.world,
            .layout = layout,
            .layer_indices = layer_indices,
            .exl3_meta = meta,
        };
    }

    const first_m = pl.layers[0].experts[0].form.mxfp4;
    const experts_per_layer = std.math.cast(u16, first_m.ids.len) orelse return error.Overflow;
    var specs: [6]espa.TensorSpec = undefined;
    for (proj_order, 0..) |pi, slot| {
        const m = switch (pl.layers[0].experts[pi].form) {
            .mxfp4 => |x| x,
            else => return error.UnsupportedExpertFormat,
        };
        const one = @as(u64, m.rows.len) * m.cols.len;
        specs[slot * 2] = .{ .byte_len = one / 2, .align_bytes = tensor_align };
        specs[slot * 2 + 1] = .{ .byte_len = one / 32, .align_bytes = tensor_align };
    }
    for (pl.layers, layer_indices) |*lp, *lid| {
        try validateProjOrder(lp);
        lid.* = lp.index;
        for (proj_order, 0..) |pi, slot| {
            const m = switch (lp.experts[pi].form) {
                .mxfp4 => |x| x,
                else => return error.UnsupportedExpertFormat,
            };
            const one = @as(u64, m.rows.len) * m.cols.len;
            if (m.ids.len != first_m.ids.len or one / 2 != specs[slot * 2].byte_len or one / 32 != specs[slot * 2 + 1].byte_len) {
                return error.InconsistentExpertLayout;
            }
        }
    }
    const layout = try espa.RowLayout.init(.{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .format = .mxfp4,
        .base_offset = header_bytes,
        .tensors = &specs,
    });
    return .{
        .allocator = allocator,
        .rank = pl.rank,
        .world = pl.world,
        .layout = layout,
        .layer_indices = layer_indices,
    };
}

fn divShare(s: Share, d: u32) Share {
    return .{ .lo = s.lo / d, .len = s.len / d };
}

pub fn readExl3Expert(
    allocator: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    lp: *const plan.LayerPlan,
    e: usize,
    bufs: *[3][]u8,
    scratch: *reads.Scratch,
) ![3][]const u8 {
    var out: [3][]const u8 = undefined;
    var nb: [256]u8 = undefined;
    for (proj_order, 0..) |pi, slot| {
        const ex = lp.experts[pi].form.exl3;
        const part = ex.parts[e];
        const len: usize = @intCast(part.trellis.bytes());
        const tr = try pack.need(try std.fmt.bufPrint(&nb, "{s}.trellis", .{ex.prefixes[e]}));
        try pack.readScratch(io, tr, part.trellis, bufs[slot][0..len], scratch, allocator);
        out[slot] = bufs[slot][0..len];
    }
    return out;
}

pub fn readMxfp4Expert(
    allocator: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    lp: *const plan.LayerPlan,
    slot_idx: usize,
    bufs: *[6][]u8,
) ![6][]const u8 {
    var out: [6][]const u8 = undefined;
    var nb: [160]u8 = undefined;
    var tb: [176]u8 = undefined;
    for (proj_order, 0..) |pi, slot| {
        const ep = lp.experts[pi];
        const f = ep.form.mxfp4;
        const e = f.ids.lo + slot_idx;
        const prefix = try names.expertName(lp.prefix, @intCast(e), ep.proj, &nb);
        const wi = try pack.need(try std.fmt.bufPrint(&tb, "{s}.weight", .{prefix}));
        const si = try pack.need(try std.fmt.bufPrint(&tb, "{s}.scale", .{prefix}));
        try stage_release.cut(io, pack, allocator, wi, f.k / 2, f.rows, divShare(f.cols, 2), bufs[slot * 2]);
        try stage_release.cut(io, pack, allocator, si, f.k / 32, f.rows, divShare(f.cols, 32), bufs[slot * 2 + 1]);
        out[slot * 2] = bufs[slot * 2];
        out[slot * 2 + 1] = bufs[slot * 2 + 1];
    }
    return out;
}

pub const PackSummary = struct {
    format: espa.WeightFormat,
    num_layers: u16,
    experts_per_layer: u16,
    stride_bytes: u64,
    total_bytes: u64,
    rows_written: u64,
};

/// Streams routed experts from `pack` / `pl` into a 4 KiB-aligned pack binary and SHA-256 manifest in `out_dir`.
pub fn packFromPlan(
    allocator: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    pl: *const plan.Plan,
    out_dir: Io.Dir,
) !PackSummary {
    return packFromPlanWithFault(allocator, io, pack, pl, out_dir, .none);
}

/// Pack builder accepting a deterministic publication fault hook for replacement-rollback host tests.
pub fn packFromPlanWithFault(
    allocator: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    pl: *const plan.Plan,
    out_dir: Io.Dir,
    fault: manifest.PublishFault,
) !PackSummary {
    var pl_layout = try layoutFromPlan(allocator, pl);
    defer pl_layout.deinit();
    const layout = pl_layout.layout;

    var row_manifest = try espa.RowPackManifest.init(allocator, layout);
    defer row_manifest.deinit();

    var name_buf: [64]u8 = undefined;
    const name = try packFileName(&name_buf, pl.rank, pl.world);
    var stage_buf: [128]u8 = undefined;
    const staged = try manifest.createExclusiveStage(io, out_dir, name, "part", &stage_buf);
    var closed = false;
    errdefer {
        if (!closed) staged.file.close(io);
        out_dir.deleteFile(io, staged.name) catch {};
    }

    const head = (Header{ .rank = pl.rank, .world = pl.world, .layout = layout }).encode();
    try staged.file.writePositionalAll(io, &head, 0);

    const row_buf = try allocator.alloc(u8, @intCast(layout.stride_bytes));
    defer allocator.free(row_buf);

    var bufs: [6][]u8 = @splat(&.{});
    defer for (bufs) |b| if (b.len != 0) allocator.free(b);
    for (0..layout.tensor_count) |i| {
        bufs[i] = try allocator.alloc(u8, @intCast(layout.tensor_spans[i].byte_len));
    }
    var scratch: reads.Scratch = .{};
    defer scratch.deinit(allocator);

    for (pl.layers, 0..) |*lp, li| {
        for (0..layout.experts_per_layer) |e| {
            const id: espa.ExpertId = .{ .layer = @intCast(li), .expert = @intCast(e) };
            const digest = if (layout.format == .exl3) blk: {
                const slices = try readExl3Expert(allocator, io, pack, lp, e, bufs[0..3], &scratch);
                break :blk try layout.packRowPadded(row_buf, &slices);
            } else blk: {
                const slices = try readMxfp4Expert(allocator, io, pack, lp, e, &bufs);
                break :blk try layout.packRow(row_buf, &slices);
            };
            try row_manifest.setDigest(id, digest);
            try staged.file.writePositionalAll(io, row_buf, try layout.rowOffset(id));
        }
    }

    try staged.file.sync(io);
    staged.file.close(io);
    closed = true;

    if (fault == .fail_manifest_stage) return error.ManifestStageFailed;
    var man_stage_buf: [128]u8 = undefined;
    const man_stage = try manifest.stageExclusive(
        allocator,
        io,
        out_dir,
        pl.rank,
        pl.world,
        pl_layout.layer_indices,
        &row_manifest,
        pl_layout.exl3_meta,
        &man_stage_buf,
    );
    errdefer out_dir.deleteFile(io, man_stage) catch {};

    var man_name_buf: [64]u8 = undefined;
    const man_name = try manifest.fileName(&man_name_buf, pl.rank, pl.world);
    try manifest.publishPair(io, out_dir, staged.name, name, man_stage, man_name, fault);
    return .{
        .format = layout.format,
        .num_layers = layout.num_layers,
        .experts_per_layer = layout.experts_per_layer,
        .stride_bytes = layout.stride_bytes,
        .total_bytes = layout.total_bytes,
        .rows_written = layout.total_experts,
    };
}

fn layoutsEqual(a: espa.RowLayout, b: espa.RowLayout) bool {
    if (a.num_layers != b.num_layers or a.experts_per_layer != b.experts_per_layer or
        a.format != b.format or a.base_offset != b.base_offset or
        a.tensor_count != b.tensor_count or a.payload_bytes != b.payload_bytes or
        a.stride_bytes != b.stride_bytes or a.total_bytes != b.total_bytes) return false;
    for (0..a.tensor_count) |i| {
        const sa = a.tensor_spans[i];
        const sb = b.tensor_spans[i];
        if (sa.offset != sb.offset or sa.byte_len != sb.byte_len or sa.align_bytes != sb.align_bytes) return false;
    }
    return true;
}

/// Validates a packed binary and its manifest: header, exact file length, zero padding, and every row SHA-256.
pub fn verifyPack(allocator: std.mem.Allocator, io: Io, dir: Io.Dir, rank: u32, world: u32) !manifest.Loaded {
    var loaded = try manifest.read(allocator, io, dir, rank, world);
    errdefer loaded.deinit();

    var name_buf: [64]u8 = undefined;
    const name = try packFileName(&name_buf, rank, world);
    const file = try dir.openFile(io, name, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (stat.size < header_bytes) return error.PackSizeMismatch;

    var head_raw: [header_bytes]u8 = undefined;
    const got = try file.readPositionalAll(io, &head_raw, 0);
    if (got != header_bytes) return error.BadHeader;
    const hdr = try Header.parse(&head_raw, stat.size);
    if (hdr.rank != rank or hdr.world != world or !layoutsEqual(hdr.layout, loaded.pack_manifest.layout)) {
        return error.HeaderMismatch;
    }

    const layout = hdr.layout;
    const row_buf = try allocator.alloc(u8, @intCast(layout.stride_bytes));
    defer allocator.free(row_buf);
    for (0..layout.num_layers) |li| {
        for (0..layout.experts_per_layer) |e| {
            const id: espa.ExpertId = .{ .layer = @intCast(li), .expert = @intCast(e) };
            const n = try file.readPositionalAll(io, row_buf, try layout.rowOffset(id));
            if (n != row_buf.len) return error.PackSizeMismatch;
            try loaded.pack_manifest.verifyExpertRow(id, row_buf);
        }
    }
    return loaded;
}

/// Verifies a pack against its manifest AND asserts verbatim byte equality against the source checkpoint shards.
pub fn verifyAgainstPlan(
    allocator: std.mem.Allocator,
    io: Io,
    pack: *const Pack,
    pl: *const plan.Plan,
    dir: Io.Dir,
) !u64 {
    var loaded = try verifyPack(allocator, io, dir, pl.rank, pl.world);
    defer loaded.deinit();
    var pl_layout = try layoutFromPlan(allocator, pl);
    defer pl_layout.deinit();
    if (!layoutsEqual(loaded.pack_manifest.layout, pl_layout.layout)) return error.HeaderMismatch;
    if (!std.mem.eql(u32, loaded.layer_indices, pl_layout.layer_indices)) return error.HeaderMismatch;

    var name_buf: [64]u8 = undefined;
    const file = try dir.openFile(io, try packFileName(&name_buf, pl.rank, pl.world), .{});
    defer file.close(io);

    const layout = loaded.pack_manifest.layout;
    const row_buf = try allocator.alloc(u8, @intCast(layout.stride_bytes));
    defer allocator.free(row_buf);
    var bufs: [6][]u8 = @splat(&.{});
    defer for (bufs) |b| if (b.len != 0) allocator.free(b);
    for (0..layout.tensor_count) |i| {
        bufs[i] = try allocator.alloc(u8, @intCast(layout.tensor_spans[i].byte_len));
    }
    var scratch: reads.Scratch = .{};
    defer scratch.deinit(allocator);

    var checked: u64 = 0;
    for (pl.layers, 0..) |*lp, li| {
        for (0..layout.experts_per_layer) |e| {
            const id: espa.ExpertId = .{ .layer = @intCast(li), .expert = @intCast(e) };
            const n = try file.readPositionalAll(io, row_buf, try layout.rowOffset(id));
            if (n != row_buf.len) return error.PackSizeMismatch;
            if (layout.format == .exl3) {
                const flat = try layout.flatIndex(id);
                const meta = loaded.exl3_meta.?[flat];
                const want_meta = pl_layout.exl3_meta.?[flat];
                const src = try readExl3Expert(allocator, io, pack, lp, e, bufs[0..3], &scratch);
                for (0..3) |t_i| {
                    if (meta[t_i].k2 != want_meta[t_i].k2 or meta[t_i].byte_len != want_meta[t_i].byte_len) {
                        return error.HeaderMismatch;
                    }
                    const got = try layout.tensorSliceLen(row_buf, @intCast(t_i), meta[t_i].byte_len);
                    if (!std.mem.eql(u8, got, src[t_i])) return error.SourceByteMismatch;
                }
            } else {
                const src = try readMxfp4Expert(allocator, io, pack, lp, e, &bufs);
                for (0..6) |t_i| {
                    const got = try layout.tensorSlice(row_buf, @intCast(t_i));
                    if (!std.mem.eql(u8, got, src[t_i])) return error.SourceByteMismatch;
                }
            }
            checked += 1;
        }
    }
    return checked;
}
