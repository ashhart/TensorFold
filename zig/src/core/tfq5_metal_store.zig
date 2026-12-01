//! Metal `TFP5` v5 shard loader (`pw_v5_tables.bin`, dense/mixed `.tffp5`, and `moe_L{ll}.tffp5` with TP slicing).
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("tfq3_format");
const tfq5 = fmt.tfq5;
const tp = fmt.tfq_tp;
const m5 = @import("tfq5_metal.zig");

/// Strips common HF/MLX prefixes and trailing `.weight` so tensor lookups match across converters.
pub fn canonicalName(raw: []const u8) []const u8 {
    var s = raw;
    for ([_][]const u8{ "language_model.model.", "model.language_model.", "language_model.", "model." }) |p| {
        if (std.mem.startsWith(u8, s, p)) {
            s = s[p.len..];
            break;
        }
    }
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    return s;
}

/// Returns true if `dir/pw_v5_tables.bin` exists and starts with a valid `PWV5` v5 header.
pub fn hasTables(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" }) catch return false;
    defer gpa.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    var hdr: [16]u8 = undefined;
    if ((f.readPositionalAll(io, &hdr, 0) catch return false) != hdr.len) return false;
    return std.mem.readInt(u32, hdr[0..4], .little) == tfq5.magic_pwv5 and
        std.mem.readInt(u32, hdr[4..8], .little) == tfq5.format_version;
}

/// Returns true if `dir` has `pw_v5_tables.bin` and at least one `.tffp5` shard (excluding `moe_L*.tffp5`).
pub fn hasDense(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (!hasTables(gpa, io, dir)) return false;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file and ent.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, ent.name, ".tffp5")) continue;
        if (std.mem.startsWith(u8, ent.name, "moe_L") or std.mem.startsWith(u8, ent.name, "moe_mtp")) continue;
        return true;
    }
    return false;
}

fn checkMoeShard(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, fname: []const u8) ?[]u8 {
    const path = std.fs.path.join(gpa, &.{ dir, fname }) catch return null;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
        gpa.free(path);
        return null;
    };
    defer f.close(io);
    var hdr: [16]u8 = undefined;
    const ok = (f.readPositionalAll(io, &hdr, 0) catch 0) == hdr.len and
        std.mem.readInt(u32, hdr[0..4], .little) == tfq5.magic_tfp5 and
        std.mem.readInt(u32, hdr[4..8], .little) == tfq5.format_version and
        std.mem.readInt(u32, hdr[8..12], .little) > 0;
    if (ok) return path;
    gpa.free(path);
    return null;
}

/// Resolves `dir/moe_L{layer:0>2}.tffp5` (or fallback `dir/layer_{layer:0>2}.tffp5`) if present with `TFP5` v5 magic.
pub fn findMoeShard(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) ?[]u8 {
    var name_buf: [40]u8 = undefined;
    if (std.fmt.bufPrint(&name_buf, "moe_L{d:0>2}.tffp5", .{layer})) |f0| {
        if (checkMoeShard(gpa, io, dir, f0)) |p| return p;
    } else |_| {}
    if (std.fmt.bufPrint(&name_buf, "layer_{d:0>2}.tffp5", .{layer})) |f1| {
        if (checkMoeShard(gpa, io, dir, f1)) |p| return p;
    } else |_| {}
    return null;
}

pub fn hasMoeLayer(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) bool {
    const p = findMoeShard(gpa, io, dir, layer) orelse return false;
    gpa.free(p);
    return true;
}

fn uploadShared(device: mtl.Device, raw: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(raw.len, 16), mtl.ResourceOptions.shared);
    if (raw.len > 0) @memcpy(b.contents()[0..raw.len], raw);
    return b;
}

/// Loads and validates `dir/pw_v5_tables.bin` into a shared Metal buffer (`lut_fp16` sits at byte offset 64).
pub fn loadTables(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !mtl.Buffer {
    const path = try std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(32 << 10));
    defer gpa.free(bytes);
    _ = try tfq5.validatePwV5Tables(bytes);
    return uploadShared(device, bytes);
}

/// Owned Metal `TFP5` dense shard collection with O(1) canonical tensor lookup (uniform + `FLAG_PER_ROWBLK_RATE`).
pub const Tfp5MetalStore = struct {
    gpa: std.mem.Allocator,
    tables: mtl.Buffer,
    buffers: std.ArrayList(mtl.Buffer) = .empty,
    tensors: std.StringHashMapUnmanaged(m5.Weight) = .empty,
    bytes: usize = 0,

    pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !Tfp5MetalStore {
        const tbl = try loadTables(gpa, io, device, dir);
        var store: Tfp5MetalStore = .{ .gpa = gpa, .tables = tbl, .bytes = tfq5.align_16k };
        errdefer store.deinit();

        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var paths: std.ArrayList([]u8) = .empty;
        defer {
            for (paths.items) |p| gpa.free(p);
            paths.deinit(gpa);
        }
        var it = d.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind != .file and ent.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, ent.name, ".tffp5")) continue;
            if (std.mem.startsWith(u8, ent.name, "moe_L") or std.mem.startsWith(u8, ent.name, "moe_mtp")) continue;
            try paths.append(gpa, try std.fs.path.join(gpa, &.{ dir, ent.name }));
        }
        std.mem.sort([]u8, paths.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        if (paths.items.len == 0) return error.InvalidTfq5Shard;
        for (paths.items) |p| try store.addFile(io, device, p);
        return store;
    }

    pub fn addFile(store: *Tfp5MetalStore, io: std.Io, device: mtl.Device, path: []const u8) !void {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const stat = try f.stat(io);
        const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const parsed = try tfq5.validateTfp5Shard(map.memory);
        const h = parsed.header;

        const sc_raw = map.memory[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2];
        const susv_raw = map.memory[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
        const w_raw = map.memory[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4];

        const b_sc = try uploadShared(device, sc_raw);
        errdefer b_sc.deinit();
        const b_susv: ?mtl.Buffer = if (susv_raw.len > 0) try uploadShared(device, susv_raw) else null;
        errdefer if (b_susv) |b| b.deinit();
        const b_w = try uploadShared(device, w_raw);
        errdefer b_w.deinit();

        try store.buffers.append(store.gpa, b_sc);
        if (b_susv) |b| try store.buffers.append(store.gpa, b);
        try store.buffers.append(store.gpa, b_w);
        store.bytes += sc_raw.len + susv_raw.len + w_raw.len;

        const lut_ref: m5.Ref = .{ .buf = store.tables, .off = tfq5.lut_fp16_offset };
        for (parsed.metas) |*m| {
            const name = canonicalName(m.nameSlice());
            if (store.tensors.contains(name)) return error.DuplicateTfq5Tensor;
            var rb_rates_ref: ?m5.Ref = null;
            var rb_offs_ref: ?m5.Ref = null;
            if (m.isMixed()) {
                const rm = parsed.rowblkMeta(m) orelse return error.InvalidTfq5Shard;
                const br_buf = try uploadShared(device, rm.rates);
                errdefer br_buf.deinit();
                const bo_buf = try uploadShared(device, std.mem.sliceAsBytes(rm.word_offs));
                errdefer bo_buf.deinit();
                try store.buffers.append(store.gpa, br_buf);
                try store.buffers.append(store.gpa, bo_buf);
                store.bytes += rm.rates.len + rm.word_offs.len * 8;
                rb_rates_ref = .{ .buf = br_buf, .off = 0 };
                rb_offs_ref = .{ .buf = bo_buf, .off = 0 };
            }
            const owned = try store.gpa.dupe(u8, name);
            errdefer store.gpa.free(owned);
            try store.tensors.put(store.gpa, owned, .{
                .words = .{ .buf = b_w, .off = @intCast(m.word_off * 4) },
                .scales = .{ .buf = b_sc, .off = @as(usize, m.sc_off) * 2 },
                .lut_fp16 = lut_ref,
                .su = if (m.hasSu()) .{ .buf = b_susv.?, .off = @as(usize, m.su_off) * 2 } else null,
                .sv = if (m.hasSv()) .{ .buf = b_susv.?, .off = @as(usize, m.sv_off) * 2 } else null,
                .rowblk_rates = rb_rates_ref,
                .rowblk_word_offs = rb_offs_ref,
                .n = m.r,
                .k = m.c,
                .rate_x2 = m.rate_x2,
            });
        }
    }

    pub fn get(store: *const Tfp5MetalStore, name: []const u8) ?m5.Weight {
        return store.tensors.get(canonicalName(name));
    }

    pub fn residentBytes(store: *const Tfp5MetalStore) usize {
        return store.bytes;
    }

    pub fn deinit(store: *Tfp5MetalStore) void {
        var it = store.tensors.keyIterator();
        while (it.next()) |key| store.gpa.free(key.*);
        store.tensors.deinit(store.gpa);
        for (store.buffers.items) |b| b.deinit();
        store.buffers.deinit(store.gpa);
        store.tables.deinit();
        store.* = undefined;
    }
};

/// Owned Metal TFQ5 MoE layer loaded from `moe_L{ll}.tffp5` for TP rank `rank` of `world`.
pub const OwnedMoeLayer = struct {
    layer: m5.MoeLayer,
    w_buf: mtl.Buffer,
    s_buf: mtl.Buffer,
    susv_buf: mtl.Buffer,
    m_buf: mtl.Buffer,
    bytes: usize,
    mapped: ?[]align(std.heap.page_size_min) u8 = null,
    dummy_susv: bool = false,

    pub fn deinit(self: *OwnedMoeLayer) void {
        self.m_buf.deinit();
        if (!self.dummy_susv) self.susv_buf.deinit();
        self.s_buf.deinit();
        self.w_buf.deinit();
        if (self.mapped) |mem| std.posix.munmap(mem);
        self.* = undefined;
    }
};

/// Byte spans `[lo, hi)` within the shard's weights, scales, and `su_sv` sections covering a rank's local experts.
pub const MoeSliceBounds = struct {
    w_lo: usize,
    w_hi: usize,
    s_lo: usize,
    s_hi: usize,
    sv_lo: usize,
    sv_hi: usize,
    dummy_susv: bool,
};

/// Computes aligned `[lo, hi)` byte spans for `metas` and rebases every local `ExpertMeta` offset relative to `lo`.
pub fn rebaseMoeMetas(
    metas: []tfq5.ExpertMeta,
    hidden: u32,
    inter: u32,
    w_align: usize,
    h_align: usize,
) !MoeSliceBounds {
    if (metas.len == 0 or w_align < 4 or (w_align % 4) != 0 or h_align < 2 or (h_align % 2) != 0) {
        return error.InvalidTfq5Geometry;
    }
    var w_min: u64 = std.math.maxInt(u64);
    var w_max: u64 = 0;
    var s_min: u64 = std.math.maxInt(u64);
    var s_max: u64 = 0;
    var sv_min: u64 = std.math.maxInt(u64);
    var sv_max: u64 = 0;
    const sc_cnt: u64 = tfq5.matScales(inter, hidden);
    for (metas) |em| {
        const g_wc = try tfq5.tensorU32Words(inter, hidden, em.gate_rate_x2);
        const u_wc = try tfq5.tensorU32Words(inter, hidden, em.up_rate_x2);
        const d_wc = try tfq5.tensorU32Words(hidden, inter, em.down_rate_x2);
        w_min = @min(w_min, @min(em.gate_word_off, @min(em.up_word_off, em.down_word_off)));
        w_max = @max(w_max, @max(em.gate_word_off + g_wc, @max(em.up_word_off + u_wc, em.down_word_off + d_wc)));
        s_min = @min(s_min, @min(em.gate_sc_off, @min(em.up_sc_off, em.down_sc_off)));
        s_max = @max(s_max, @max(@as(u64, em.gate_sc_off) + sc_cnt, @max(@as(u64, em.up_sc_off) + sc_cnt, @as(u64, em.down_sc_off) + sc_cnt)));
        inline for (.{
            .{ (em.flags & (1 << 0)) != 0, em.gate_su_off, hidden },
            .{ (em.flags & (1 << 1)) != 0, em.gate_sv_off, inter },
            .{ (em.flags & (1 << 2)) != 0, em.up_su_off, hidden },
            .{ (em.flags & (1 << 3)) != 0, em.up_sv_off, inter },
            .{ (em.flags & (1 << 4)) != 0, em.down_su_off, inter },
            .{ (em.flags & (1 << 5)) != 0, em.down_sv_off, hidden },
        }) |sp| {
            if (sp[0]) {
                sv_min = @min(sv_min, sp[1]);
                sv_max = @max(sv_max, @as(u64, sp[1]) + sp[2]);
            }
        }
    }

    const w_lo = std.mem.alignBackward(usize, @intCast(w_min * 4), w_align);
    const w_hi = std.mem.alignForward(usize, @max(@as(usize, @intCast(w_max * 4)), w_lo + w_align), w_align);
    const w_base_words: u64 = @intCast(w_lo / 4);

    const s_lo = std.mem.alignBackward(usize, @intCast(s_min * 2), h_align);
    const s_hi = std.mem.alignForward(usize, @max(@as(usize, @intCast(s_max * 2)), s_lo + h_align), h_align);
    const s_base_halfs: u32 = @intCast(s_lo / 2);

    const dummy_susv = sv_max <= sv_min;
    const sv_lo: usize = if (dummy_susv) 0 else std.mem.alignBackward(usize, @intCast(sv_min * 2), h_align);
    const sv_hi: usize = if (dummy_susv) 0 else std.mem.alignForward(usize, @max(@as(usize, @intCast(sv_max * 2)), sv_lo + h_align), h_align);
    const sv_base_halfs: u32 = @intCast(sv_lo / 2);

    for (metas) |*em| {
        em.gate_word_off -= w_base_words;
        em.up_word_off -= w_base_words;
        em.down_word_off -= w_base_words;
        em.gate_sc_off -= s_base_halfs;
        em.up_sc_off -= s_base_halfs;
        em.down_sc_off -= s_base_halfs;
        if ((em.flags & (1 << 0)) != 0) em.gate_su_off -= sv_base_halfs;
        if ((em.flags & (1 << 1)) != 0) em.gate_sv_off -= sv_base_halfs;
        if ((em.flags & (1 << 2)) != 0) em.up_su_off -= sv_base_halfs;
        if ((em.flags & (1 << 3)) != 0) em.up_sv_off -= sv_base_halfs;
        if ((em.flags & (1 << 4)) != 0) em.down_su_off -= sv_base_halfs;
        if ((em.flags & (1 << 5)) != 0) em.down_sv_off -= sv_base_halfs;
    }

    return .{
        .w_lo = w_lo,
        .w_hi = w_hi,
        .s_lo = s_lo,
        .s_hi = s_hi,
        .sv_lo = sv_lo,
        .sv_hi = sv_hi,
        .dummy_susv = dummy_susv,
    };
}

/// Zero-copy `mmap` + `bufferNoCopy` load of `moe_L{ll}.tffp5` for rank `rank` of `world` (O(1) load, no copy RAM).
pub fn loadMoeLayerRankZeroCopy(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    path: []const u8,
    tables_buf: mtl.Buffer,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    world: u32,
    rank: u32,
) !OwnedMoeLayer {
    const range = try tp.computeExpertRange(num_experts, world, rank);
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
    const ps = std.heap.pageSize();
    if (ps > tfq5.align_16k) return error.InvalidTfq5Shard;
    const map_len = std.mem.alignForward(usize, @max(len, ps), ps);
    const mapped = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE }, f.handle, 0);
    errdefer std.posix.munmap(mapped);

    const parsed = try tfq5.validateTfp5ShardLayout(mapped[0..len]);
    const metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, num_experts, hidden, inter, range.start, range.count);
    defer gpa.free(metas);

    const b = try rebaseMoeMetas(metas, hidden, inter, ps, ps);
    const h = parsed.header;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const w_len = b.w_hi - b.w_lo;
    const s_len = b.s_hi - b.s_lo;
    const sv_len = if (b.dummy_susv) 0 else b.sv_hi - b.sv_lo;
    const w_buf = try device.bufferNoCopy(@ptrCast(mapped.ptr + @as(usize, @intCast(h.off_weights)) + b.w_lo), w_len, opts);
    errdefer w_buf.deinit();
    const s_buf = try device.bufferNoCopy(@ptrCast(mapped.ptr + @as(usize, @intCast(h.off_scales)) + b.s_lo), s_len, opts);
    errdefer s_buf.deinit();
    const susv_buf = if (b.dummy_susv) tables_buf else try device.bufferNoCopy(
        @ptrCast(mapped.ptr + @as(usize, @intCast(h.off_su_sv)) + b.sv_lo),
        sv_len,
        opts,
    );
    errdefer if (!b.dummy_susv) susv_buf.deinit();
    const m_buf = try uploadShared(device, std.mem.sliceAsBytes(metas));
    errdefer m_buf.deinit();

    return .{
        .layer = .{
            .words = .{ .buf = w_buf },
            .scales = .{ .buf = s_buf },
            .su_sv = .{ .buf = susv_buf },
            .metas = .{ .buf = m_buf },
            .lut_fp16 = .{ .buf = tables_buf, .off = tfq5.lut_fp16_offset },
            .num_experts = range.count,
            .expert_first = range.start,
            .dims = hidden,
            .inter = inter,
            .uniform_rate_x2 = uniformMoeRate(metas),
        },
        .w_buf = w_buf,
        .s_buf = s_buf,
        .susv_buf = susv_buf,
        .m_buf = m_buf,
        .bytes = w_len + s_len + sv_len + metas.len * @sizeOf(tfq5.ExpertMeta),
        .mapped = mapped,
        .dummy_susv = b.dummy_susv,
    };
}

fn uniformMoeRate(metas: []const tfq5.ExpertMeta) u32 {
    if (metas.len == 0) return 0;
    const r0 = metas[0].gate_rate_x2;
    if (!tfq5.validRateX2(r0)) return 0;
    for (metas) |m| {
        if (m.gate_rate_x2 != r0 or m.up_rate_x2 != r0 or m.down_rate_x2 != r0) return 0;
    }
    return r0;
}

/// Loads `moe_L{ll}.tffp5` for rank `rank` of `world`, validating every expert and slicing to `[first, first+count)`.
pub fn loadMoeLayerRank(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    path: []const u8,
    tables_buf: mtl.Buffer,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    world: u32,
    rank: u32,
) !OwnedMoeLayer {
    const range = try tp.computeExpertRange(num_experts, world, rank);
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
    var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const parsed = try tfq5.validateTfp5Shard(map.memory);
    const metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, num_experts, hidden, inter, range.start, range.count);
    defer gpa.free(metas);

    const b = try rebaseMoeMetas(metas, hidden, inter, 4, 2);
    const h = parsed.header;
    const w_raw = map.memory[@intCast(h.off_weights)..][b.w_lo..b.w_hi];
    const sc_raw = map.memory[@intCast(h.off_scales)..][b.s_lo..b.s_hi];
    const susv_raw = if (b.dummy_susv) &.{} else map.memory[@intCast(h.off_su_sv)..][b.sv_lo..b.sv_hi];

    const w_buf = try uploadShared(device, w_raw);
    errdefer w_buf.deinit();
    const s_buf = try uploadShared(device, sc_raw);
    errdefer s_buf.deinit();
    const susv_buf = if (b.dummy_susv) tables_buf else try uploadShared(device, susv_raw);
    errdefer if (!b.dummy_susv) susv_buf.deinit();
    const m_buf = try uploadShared(device, std.mem.sliceAsBytes(metas));
    errdefer m_buf.deinit();

    return .{
        .layer = .{
            .words = .{ .buf = w_buf },
            .scales = .{ .buf = s_buf },
            .su_sv = .{ .buf = susv_buf },
            .metas = .{ .buf = m_buf },
            .lut_fp16 = .{ .buf = tables_buf, .off = tfq5.lut_fp16_offset },
            .num_experts = range.count,
            .expert_first = range.start,
            .dims = hidden,
            .inter = inter,
            .uniform_rate_x2 = uniformMoeRate(metas),
        },
        .w_buf = w_buf,
        .s_buf = s_buf,
        .susv_buf = susv_buf,
        .m_buf = m_buf,
        .bytes = w_raw.len + sc_raw.len + susv_raw.len + metas.len * @sizeOf(tfq5.ExpertMeta),
        .dummy_susv = b.dummy_susv,
    };
}

fn buildSyntheticMoeShard(
    alloc: std.mem.Allocator,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    rates: [3]u32,
    with_susv: bool,
    with_shared: bool,
    reverse_order: bool,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(0x54465135_02);
    const rng = prng.random();
    const sc_cnt: u64 = tfq5.matScales(inter, hidden);
    const g_wc = try tfq5.tensorU32Words(inter, hidden, rates[0]);
    const u_wc = try tfq5.tensorU32Words(inter, hidden, rates[1]);
    const d_wc = try tfq5.tensorU32Words(hidden, inter, rates[2]);

    const num_tensors: usize = @as(usize, num_experts) * 3 + if (with_shared) @as(usize, 3) else 0;
    const total_scales: u64 = @as(u64, num_tensors) * sc_cnt;
    const total_words: u64 = @as(u64, num_experts + @as(u32, @intFromBool(with_shared))) * (g_wc + u_wc + d_wc);
    const per_exp_susv: u64 = if (with_susv) 3 * (@as(u64, hidden) + inter) else 0;
    const total_susv_halfs: u64 = @as(u64, num_experts + @as(u32, @intFromBool(with_shared))) * per_exp_susv;

    const off_meta: u64 = 64;
    const off_scales: u64 = tfq5.alignUp16k(off_meta + @as(u64, num_tensors) * @sizeOf(tfq5.Tfp5TensorMeta));
    const off_su_sv: u64 = tfq5.alignUp16k(off_scales + total_scales * 2);
    const off_weights: u64 = tfq5.alignUp16k(off_su_sv + total_susv_halfs * 2);
    const total_bytes: usize = @intCast(tfq5.alignUp16k(off_weights + total_words * 4));

    const buf = try alloc.alloc(u8, total_bytes);
    errdefer alloc.free(buf);
    @memset(buf, 0);

    const hdr: tfq5.Tfp5Header = .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(num_tensors),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_scales,
        .total_weight_words = total_words,
    };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));

    const scales_u16 = std.mem.bytesAsSlice(u16, buf[@intCast(off_scales)..][0..@intCast(total_scales * 2)]);
    for (scales_u16) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.2)));
    if (total_susv_halfs > 0) {
        const susv_u16 = std.mem.bytesAsSlice(u16, buf[@intCast(off_su_sv)..][0..@intCast(total_susv_halfs * 2)]);
        for (susv_u16) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    }
    const words_u32 = std.mem.bytesAsSlice(u32, buf[@intCast(off_weights)..][0..@intCast(total_words * 4)]);
    for (words_u32) |*w| w.* = rng.int(u32);

    var cur_meta: usize = 0;
    var cur_w: u64 = 0;
    var cur_sc: u32 = 0;
    var cur_sv: u32 = 0;

    const proj_names = [3][]const u8{ "gate", "up", "down" };
    const proj_wcs = [3]u64{ g_wc, u_wc, d_wc };
    for (0..num_experts) |idx| {
        const e: u32 = if (reverse_order) num_experts - 1 - @as(u32, @intCast(idx)) else @intCast(idx);
        for (0..3) |pi| {
            var meta: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            var nb: [56]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "e{d:0>3}.{s}", .{ e, proj_names[pi] });
            @memcpy(meta.name[0..nm.len], nm);
            meta.r = if (pi == 2) hidden else inter;
            meta.c = if (pi == 2) inter else hidden;
            meta.orig_r = meta.r;
            meta.orig_c = meta.c;
            meta.rate_x2 = rates[pi];
            meta.sc_off = cur_sc;
            cur_sc += @intCast(sc_cnt);
            if (with_susv) {
                meta.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
                meta.su_off = cur_sv;
                cur_sv += meta.c;
                meta.sv_off = cur_sv;
                cur_sv += meta.r;
            } else {
                meta.su_off = tfq5.no_vec;
                meta.sv_off = tfq5.no_vec;
            }
            meta.word_off = cur_w;
            meta.word_count = proj_wcs[pi];
            cur_w += proj_wcs[pi];
            const wb = buf[@intCast(off_weights + meta.word_off * 4)..][0..@intCast(meta.word_count * 4)];
            meta.weight_xxh64 = std.hash.XxHash64.hash(0, wb);
            @memcpy(buf[@intCast(off_meta + cur_meta * 128)..][0..128], std.mem.asBytes(&meta));
            cur_meta += 1;
        }
    }
    if (with_shared) {
        for (0..3) |pi| {
            var meta: tfq5.Tfp5TensorMeta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
            var nb: [56]u8 = undefined;
            const nm = try std.fmt.bufPrint(&nb, "shared.{s}", .{proj_names[pi]});
            @memcpy(meta.name[0..nm.len], nm);
            meta.r = if (pi == 2) hidden else inter;
            meta.c = if (pi == 2) inter else hidden;
            meta.orig_r = meta.r;
            meta.orig_c = meta.c;
            meta.rate_x2 = rates[pi];
            meta.sc_off = cur_sc;
            cur_sc += @intCast(sc_cnt);
            if (with_susv) {
                meta.flags = tfq5.flag_has_su | tfq5.flag_has_sv;
                meta.su_off = cur_sv;
                cur_sv += meta.c;
                meta.sv_off = cur_sv;
                cur_sv += meta.r;
            } else {
                meta.su_off = tfq5.no_vec;
                meta.sv_off = tfq5.no_vec;
            }
            meta.word_off = cur_w;
            meta.word_count = proj_wcs[pi];
            cur_w += proj_wcs[pi];
            const wb = buf[@intCast(off_weights + meta.word_off * 4)..][0..@intCast(meta.word_count * 4)];
            meta.weight_xxh64 = std.hash.XxHash64.hash(0, wb);
            @memcpy(buf[@intCast(off_meta + cur_meta * 128)..][0..128], std.mem.asBytes(&meta));
            cur_meta += 1;
        }
    }
    return buf;
}

test "rebaseMoeMetas: per-rank sub-slicing trims unused experts/shared tail and matches CPU f64 parity" {
    const alloc = std.testing.allocator;
    const pw = tfq5.buildCanonicalPwV5();
    const num_experts: u32 = 4;
    const hidden: u32 = 128;
    const inter: u32 = 256;

    var x: [hidden]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.01;

    const cases = .{
        .{ [3]u32{ 9, 9, 9 }, true, true, false },
        .{ [3]u32{ 3, 6, 10 }, true, true, true },
        .{ [3]u32{ 8, 8, 8 }, false, false, false },
    };
    inline for (cases) |tc| {
        const buf = try buildSyntheticMoeShard(alloc, num_experts, hidden, inter, tc[0], tc[1], tc[2], tc[3]);
        defer alloc.free(buf);
        const shard = try tfq5.validateTfp5Shard(buf);
        const h = shard.header;

        const full_metas = try tfq5.mixed.buildMoeMetas(alloc, shard, num_experts, hidden, inter, 0, num_experts);
        defer alloc.free(full_metas);

        var y_full: [hidden]f64 = @splat(0.0);
        var y_tmp: [hidden]f64 = undefined;
        for (full_metas) |em| {
            try tfq5.mixed.moeExpertRef(alloc, shard.weights, shard.scales, shard.su_sv, em, hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0, 0, &y_tmp);
            for (0..hidden) |i| y_full[i] += y_tmp[i];
        }

        for ([_]u32{ 1, 2, 4 }) |world| {
            for ([_]struct { w: usize, h: usize }{ .{ .w = tfq5.align_16k, .h = tfq5.align_16k }, .{ .w = 4, .h = 2 } }) |al| {
                var y_split: [hidden]f64 = @splat(0.0);
                for (0..world) |r_usize| {
                    const rank: u32 = @intCast(r_usize);
                    const range = try tp.computeExpertRange(num_experts, world, rank);
                    const rm = try tfq5.mixed.buildMoeMetas(alloc, shard, num_experts, hidden, inter, range.start, range.count);
                    defer alloc.free(rm);
                    const b = try rebaseMoeMetas(rm, hidden, inter, al.w, al.h);

                    try std.testing.expectEqual(@as(usize, 0), b.w_lo % al.w);
                    try std.testing.expectEqual(@as(usize, 0), (b.w_hi - b.w_lo) % al.w);
                    try std.testing.expectEqual(@as(usize, 0), b.s_lo % al.h);
                    try std.testing.expectEqual(@as(usize, 0), (b.s_hi - b.s_lo) % al.h);
                    try std.testing.expectEqual(!tc[1], b.dummy_susv);
                    try std.testing.expect(@as(usize, @intCast(h.off_weights)) + b.w_hi <= buf.len);
                    try std.testing.expect(@as(usize, @intCast(h.off_scales)) + b.s_hi <= @as(usize, @intCast(h.off_su_sv)));
                    if (!b.dummy_susv) {
                        try std.testing.expect(@as(usize, @intCast(h.off_su_sv)) + b.sv_hi <= @as(usize, @intCast(h.off_weights)));
                    } else {
                        for (rm) |em| {
                            try std.testing.expectEqual(tfq5.no_vec, em.gate_su_off);
                            try std.testing.expectEqual(tfq5.no_vec, em.down_sv_off);
                        }
                    }

                    // For ordered shards with world > 1 or shared tail, verify weight slice is strictly smaller than full shard.
                    const full_w_bytes: usize = @intCast(h.total_weight_words * 4);
                    if (!tc[3] and (world > 1 or tc[2]) and al.w == 4) {
                        try std.testing.expect(b.w_hi - b.w_lo < full_w_bytes);
                    }

                    const w_slice = std.mem.bytesAsSlice(u32, buf[@intCast(h.off_weights)..][b.w_lo..b.w_hi]);
                    const s_slice = std.mem.bytesAsSlice(u16, buf[@intCast(h.off_scales)..][b.s_lo..b.s_hi]);
                    const sv_slice: []align(1) const u16 = if (b.dummy_susv) &.{} else std.mem.bytesAsSlice(u16, buf[@intCast(h.off_su_sv)..][b.sv_lo..b.sv_hi]);
                    for (rm) |em| {
                        try tfq5.mixed.moeExpertRef(alloc, w_slice, s_slice, sv_slice, em, hidden, inter, &pw.lut_fp16, &x, .swiglu_plain, 0, 0, &y_tmp);
                        for (0..hidden) |i| y_split[i] += y_tmp[i];
                    }
                }
                for (0..hidden) |i| try std.testing.expectApproxEqAbs(y_full[i], y_split[i], 1e-12);
            }
        }
    }
}
