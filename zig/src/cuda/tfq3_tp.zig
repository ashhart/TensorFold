//! CUDA TFQ3/TFQ4 Tensor Parallel (`Col-TP`, `Row-TP`, and Expert-Range TP=2/4/8) slicers and launchers.
const std = @import("std");
const builtin = @import("builtin");
const fmt = @import("tfq3_format.zig");
const tp = fmt.tfq_tp;
const tfq3 = @import("tfq3.zig");
const driver = @import("driver.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");

const Driver = driver.Driver;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

/// Sliced host buffers for an expert-range (`[first, first + count)`) shard of a hybrid `TFPW` layer.
pub const SlicedTfpwHost = struct {
    metas: []fmt.TfpwExpertMeta,
    scales: []u16,
    words: []u32,
    first: u32,
    count: u32,
    dims: u32,
    inter: u32,
    has_tfq3: bool,
    has_tfq4: bool,
    needs_e8p1024: bool,

    pub fn deinit(self: *SlicedTfpwHost, gpa: std.mem.Allocator) void {
        gpa.free(self.metas);
        gpa.free(self.scales);
        gpa.free(self.words);
        self.* = undefined;
    }
};

/// Slices a validated `TFPW` layer file to this rank's expert range `[first, first + count)`, preserving alignment.
pub fn sliceTfpwHostExperts(
    gpa: std.mem.Allocator,
    mapped: []const u8,
    full_experts: u32,
    hidden: u32,
    inter: u32,
    expected_layer: ?u32,
    world: u32,
    rank: u32,
) !SlicedTfpwHost {
    const er = try tp.computeExpertRange(full_experts, world, rank);
    const parsed = try fmt.validateTfpw(mapped, full_experts, hidden, inter, expected_layer);
    const h = parsed.header;
    const src_metas = parsed.metas[er.start..][0..er.count];
    const src_scales = std.mem.bytesAsSlice(u16, mapped[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.scale_halfs)) * 2]);
    const src_words = std.mem.bytesAsSlice(u32, mapped[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.stream_words)) * 4]);

    const sc_gu: usize = @intCast(fmt.tensorScales(inter, hidden));
    const sc_dn: usize = @intCast(fmt.tensorScales(hidden, inter));
    var total_words: usize = 0;
    var total_scales: usize = 0;
    var has_tfq3 = false;
    var has_tfq4 = false;
    var needs_e8p1024 = false;
    for (src_metas) |m| {
        has_tfq3 = has_tfq3 or (m.b_bits >= 3 and m.b_bits <= 5);
        has_tfq4 = has_tfq4 or fmt.tfq4.isTfq4Bits(m.b_bits);
        needs_e8p1024 = needs_e8p1024 or (m.b_bits == 225);
        const w_gu: usize = @intCast(fmt.tensorWords(inter, hidden, m.b_bits));
        const w_dn: usize = @intCast(fmt.tensorWords(hidden, inter, m.b_bits));
        total_words = std.mem.alignForward(usize, total_words, 4) + w_gu;
        total_words = std.mem.alignForward(usize, total_words, 4) + w_gu;
        total_words = std.mem.alignForward(usize, total_words, 4) + w_dn;
        total_scales += sc_gu + sc_gu + sc_dn;
    }

    const metas = try gpa.alloc(fmt.TfpwExpertMeta, er.count);
    errdefer gpa.free(metas);
    const scales = try gpa.alloc(u16, total_scales);
    errdefer gpa.free(scales);
    const words = try gpa.alloc(u32, total_words);
    errdefer gpa.free(words);
    @memset(words, 0);

    var w_cur: usize = 0;
    var s_cur: usize = 0;
    for (src_metas, 0..) |m, idx| {
        var nm = m;
        const w_gu: usize = @intCast(fmt.tensorWords(inter, hidden, m.b_bits));
        const w_dn: usize = @intCast(fmt.tensorWords(hidden, inter, m.b_bits));

        w_cur = std.mem.alignForward(usize, w_cur, 4);
        nm.gate_word_off = w_cur;
        for (0..w_gu) |j| words[w_cur + j] = src_words[@intCast(m.gate_word_off + j)];
        w_cur += w_gu;

        w_cur = std.mem.alignForward(usize, w_cur, 4);
        nm.up_word_off = w_cur;
        for (0..w_gu) |j| words[w_cur + j] = src_words[@intCast(m.up_word_off + j)];
        w_cur += w_gu;

        w_cur = std.mem.alignForward(usize, w_cur, 4);
        nm.down_word_off = w_cur;
        for (0..w_dn) |j| words[w_cur + j] = src_words[@intCast(m.down_word_off + j)];
        w_cur += w_dn;

        nm.gate_sc_off = @intCast(s_cur);
        for (0..sc_gu) |j| scales[s_cur + j] = src_scales[m.gate_sc_off + j];
        s_cur += sc_gu;

        nm.up_sc_off = @intCast(s_cur);
        for (0..sc_gu) |j| scales[s_cur + j] = src_scales[m.up_sc_off + j];
        s_cur += sc_gu;

        nm.down_sc_off = @intCast(s_cur);
        for (0..sc_dn) |j| scales[s_cur + j] = src_scales[m.down_sc_off + j];
        s_cur += sc_dn;

        metas[idx] = nm;
    }

    return .{
        .metas = metas,
        .scales = scales,
        .words = words,
        .first = er.start,
        .count = er.count,
        .dims = hidden,
        .inter = inter,
        .has_tfq3 = has_tfq3,
        .has_tfq4 = has_tfq4,
        .needs_e8p1024 = needs_e8p1024,
    };
}

/// Uploads one validated `TFPW` MoE layer supporting hybrid `3/4/5b` TFQ3 and `2/225` TFQ4 experts.
pub fn uploadTfpwLayerHybrid(
    io: std.Io,
    d: *const Driver,
    path: []const u8,
    tables_ptr: u64,
    tables4_lut: u64,
    table4_kind: u32,
    expect_experts: ?u32,
    expect_hidden: ?u32,
    expect_inter: ?u32,
    expect_layer: ?u32,
) !tfq3.OwnedMoeLayer {
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer {
        @import("file_cache.zig").drop(f);
        f.close(io);
    }
    const stat = try f.stat(io);
    const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq3Shard;
    var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const mapped = map.memory;
    const parsed = try fmt.validateTfpw(mapped, expect_experts, expect_hidden, expect_inter, expect_layer);
    if (parsed.has_tfq3 and tables_ptr == 0) return error.MissingTfq3Tables;
    if (parsed.has_tfq4) {
        if (tables4_lut == 0) return error.MissingTfq4Tables;
        if (table4_kind > fmt.tfq4.table_kind_max) return error.InvalidTfq4Tables;
        if (parsed.needs_e8p1024 and table4_kind != fmt.tfq4.table_kind_true_e8p1024) return error.InvalidTfq4Tables;
    }
    const h = parsed.header;
    const meta_slice = mapped[@intCast(h.off_meta)..][0 .. @as(usize, h.num_experts) * @sizeOf(fmt.TfpwExpertMeta)];
    const sc_slice = mapped[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.scale_halfs)) * 2];
    const w_slice = mapped[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.stream_words)) * 4];
    var m_buf = try DeviceBuffer.fromHost(d, meta_slice);
    errdefer m_buf.free();
    var s_buf = try DeviceBuffer.fromHost(d, sc_slice);
    errdefer s_buf.free();
    const w_buf = try DeviceBuffer.fromHost(d, w_slice);
    return .{
        .layer = .{
            .weights = w_buf.ptr,
            .scales = s_buf.ptr,
            .metas = m_buf.ptr,
            .tables = tables_ptr,
            .tables4_lut = if (parsed.has_tfq4) tables4_lut else 0,
            .table4_kind = if (parsed.has_tfq4) table4_kind else 0,
            .has_tfq4 = parsed.has_tfq4,
            .experts = h.num_experts,
            .dims = h.hidden_size,
            .inter = h.moe_inter,
        },
        .w_buf = w_buf,
        .s_buf = s_buf,
        .m_buf = m_buf,
    };
}

/// Uploads this TP rank's expert slice `[first, first + count)` of a hybrid `TFPW` layer to device memory.
pub fn uploadTfpwLayerExpertSlice(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const Driver,
    path: []const u8,
    tables_ptr: u64,
    tables4_lut: u64,
    table4_kind: u32,
    full_experts: u32,
    hidden: u32,
    inter: u32,
    expected_layer: ?u32,
    world: u32,
    rank: u32,
) !tfq3.OwnedMoeLayer {
    if (world == 1 and rank == 0) {
        return tfq3.uploadTfpwLayerHybrid(io, d, path, tables_ptr, tables4_lut, table4_kind, full_experts, hidden, inter, expected_layer);
    }
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq3Shard;
    var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);

    var sliced = try sliceTfpwHostExperts(gpa, map.memory, full_experts, hidden, inter, expected_layer, world, rank);
    defer sliced.deinit(gpa);
    if (sliced.has_tfq3 and tables_ptr == 0) return error.MissingTfq3Tables;
    if (sliced.has_tfq4 and tables4_lut == 0) return error.MissingTfq4Tables;
    if (sliced.needs_e8p1024 and table4_kind != fmt.tfq4.table_kind_true_e8p1024) return error.InvalidTfq4Tables;

    var m_buf = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sliced.metas));
    errdefer m_buf.free();
    var s_buf = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sliced.scales));
    errdefer s_buf.free();
    const w_buf = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sliced.words));
    return .{
        .layer = .{
            .weights = w_buf.ptr,
            .scales = s_buf.ptr,
            .metas = m_buf.ptr,
            .tables = tables_ptr,
            .tables4_lut = if (sliced.has_tfq4) tables4_lut else 0,
            .table4_kind = if (sliced.has_tfq4) table4_kind else 0,
            .has_tfq4 = sliced.has_tfq4,
            .experts = sliced.count,
            .dims = hidden,
            .inter = inter,
            .expert_first = sliced.first,
        },
        .w_buf = w_buf,
        .s_buf = s_buf,
        .m_buf = m_buf,
    };
}

/// Remaps global routed picks into `[0, count)` for this rank (setting non-owned ids to `-1`).
pub fn remapOwnPicks(
    k: *const tfq3.Kernels,
    stream: Stream,
    picks_in: u64,
    picks_out: u64,
    total: usize,
    first: u32,
    count: u32,
) !void {
    if (total == 0) return;
    var a: launch_.Args = .{};
    a.add(picks_in);
    a.add(picks_out);
    a.add(@as(u32, @intCast(total)));
    a.add(first);
    a.add(count);
    try launch_.launch(k.moe_own_picks, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
}

/// Runs native Row-TP TFQ3 dense projection (`k_sign_off` + optional `bc_lead` predecessor block).
pub fn denseRowTp(
    k: *const tfq3.Kernels,
    stream: Stream,
    w: tfq3.DenseWeight,
    x: u64,
    ldx: usize,
    out: u64,
    ldo: usize,
    rows: usize,
    out_f32: bool,
) !void {
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.Tfq3Shape;
    }
    const bi: usize = switch (w.bits) {
        3 => 0,
        4 => 1,
        5 => 2,
        else => return error.Tfq3Bits,
    };
    const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
    const cap_rows: usize = @min(@as(usize, 512), k.xrot_elems / w.k);
    if (cap_rows == 0) return error.Tfq3ScratchNotReserved;
    const out_elem: usize = if (out_f32) 4 else 2;
    const f32_flag: u32 = @intFromBool(out_f32);
    const n_bc: u32 = w.k >> 7;

    const use_pdl = if (builtin.is_test) false else k.pdl;
    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        const x_off = x + done * ldx * 2;
        const y_off = out + done * ldo * out_elem;
        {
            var a: launch_.Args = .{};
            a.add(x_off);
            a.add(xrot.ptr);
            a.add(w.k);
            a.add(@as(u32, @intCast(ldx)));
            a.add(w.k_sign_off);
            try launch_.launch(k.fwht_x_off, .{ .grid = .{ .x = n_bc, .y = @intCast(take) }, .block = .{ .x = 32 }, .pdl = use_pdl }, stream, &a);
        }
        {
            var a: launch_.Args = .{};
            a.add(w.words);
            a.add(w.scales);
            a.add(w.tables);
            a.add(xrot.ptr);
            a.add(y_off);
            a.add(@as(u32, @intCast(take)));
            a.add(w.k);
            a.add(@as(u32, @intCast(ldo)));
            a.add(w.sr_split);
            a.add(w.row_off);
            a.add(w.bc_lead);
            a.add(f32_flag);
            try launch_.launch(
                k.wmma_rowtp[bi],
                .{ .grid = .{ .x = w.n / 128, .y = @intCast((take + 15) / 16) }, .block = .{ .x = 256 }, .pdl = use_pdl },
                stream,
                &a,
            );
        }
        done += take;
    }
}

/// Uploads a Row-TP column-sliced copy `[0..r, col_lo..col_lo+col_count)` of a TFQ3 dense tensor from `TFPN` bytes.
pub fn uploadTfpnTensorRowSlice(
    gpa: std.mem.Allocator,
    d: *const Driver,
    mapped: []const u8,
    parsed: fmt.DenseShard,
    m: *align(1) const fmt.TfpnTensorMeta,
    tables_ptr: u64,
    col_lo: u32,
    col_count: u32,
) !struct { weight: tfq3.DenseWeight, w_buf: DeviceBuffer, s_buf: DeviceBuffer } {
    const h = parsed.header;
    const all_w = std.mem.bytesAsSlice(u32, mapped[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4]);
    const all_s = std.mem.bytesAsSlice(u16, mapped[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2]);
    const tw = all_w[@intCast(m.word_off)..][0..@intCast(m.word_count)];
    const ts = all_s[m.sc_off..][0..@intCast(fmt.tensorScales(m.r, m.c))];
    var sh = try tp.sliceTfq3Row(gpa, tw, ts, m.r, m.c, m.b_bits, .{ .start = col_lo, .count = col_count });
    defer sh.deinit(gpa);

    var w_buf = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sh.words));
    errdefer w_buf.free();
    const s_buf = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sh.scales));
    return .{
        .weight = .{
            .words = w_buf.ptr,
            .scales = s_buf.ptr,
            .tables = tables_ptr,
            .n = sh.r,
            .k = sh.c,
            .bits = @intCast(sh.b_bits),
            .k_sign_off = sh.k_sign_off,
            .bc_lead = sh.bc_lead,
        },
        .w_buf = w_buf,
        .s_buf = s_buf,
    };
}

test "CUDA TFQ3: TP=2 and TP=4 expert-range TFPW slicing reconstructs all experts bit-for-bit" {
    const gpa = std.testing.allocator;
    const bits_all = [_]u32{ 4, 3, 2, 225, 5, 4, 3, 2 };
    const n_exp: u32 = bits_all.len;
    const hidden: u32 = 128;
    const inter: u32 = 128;
    var total_words: u64 = 0;
    for (bits_all) |b| total_words += fmt.tensorWords(inter, hidden, b) * 2 + fmt.tensorWords(hidden, inter, b);
    const at: usize = @intCast(fmt.section_align);
    const file_len: usize = @intCast(std.mem.alignForward(u64, 2 * fmt.section_align + total_words * 4, fmt.section_align));
    const buf = try gpa.alloc(u8, file_len);
    defer gpa.free(buf);
    @memset(buf, 0);

    var w_cur: u64 = 0;
    var s_cur: u32 = 0;
    const raw_s = std.mem.bytesAsSlice(u16, buf[at..][0 .. n_exp * 3 * 2]);
    const raw_w = std.mem.bytesAsSlice(u32, buf[2 * at ..][0 .. @as(usize, @intCast(total_words)) * 4]);
    for (raw_s, 0..) |*s, i| s.* = @intCast(0x3800 + i);
    for (raw_w, 0..) |*w, i| w.* = @truncate(i *% 2654435761 +% 11);

    for (bits_all, 0..) |b, i| {
        const gw = fmt.tensorWords(inter, hidden, b);
        const dw = fmt.tensorWords(hidden, inter, b);
        var em = std.mem.zeroes(fmt.TfpwExpertMeta);
        em.b_bits = b;
        em.gate_word_off = w_cur;
        w_cur += gw;
        em.up_word_off = w_cur;
        w_cur += gw;
        em.down_word_off = w_cur;
        w_cur += dw;
        em.gate_sc_off = s_cur;
        s_cur += 1;
        em.up_sc_off = s_cur;
        s_cur += 1;
        em.down_sc_off = s_cur;
        s_cur += 1;
        @memcpy(buf[@sizeOf(fmt.TfpwHeader) + i * @sizeOf(fmt.TfpwExpertMeta) ..][0..@sizeOf(fmt.TfpwExpertMeta)], std.mem.asBytes(&em));
    }
    var hdr = std.mem.zeroes(fmt.TfpwHeader);
    hdr.magic = fmt.magic_tfpw;
    hdr.version = fmt.format_version;
    hdr.layer_idx = 0;
    hdr.num_experts = n_exp;
    hdr.num_tensors = n_exp * 3;
    hdr.hidden_size = hidden;
    hdr.moe_inter = inter;
    hdr.stream_words = total_words;
    hdr.scale_halfs = n_exp * 3;
    hdr.off_meta = @sizeOf(fmt.TfpwHeader);
    hdr.off_scales = fmt.section_align;
    hdr.off_weights = 2 * fmt.section_align;
    @memcpy(buf[0..@sizeOf(fmt.TfpwHeader)], std.mem.asBytes(&hdr));

    try std.testing.expectError(error.UnalignedTpShard, sliceTfpwHostExperts(gpa, buf, n_exp, hidden, inter, 0, 3, 0));

    for ([_]u32{ 2, 4 }) |world| {
        const per = n_exp / world;
        for (0..world) |rk| {
            var sl = try sliceTfpwHostExperts(gpa, buf, n_exp, hidden, inter, 0, world, @intCast(rk));
            defer sl.deinit(gpa);
            try std.testing.expectEqual(@as(u32, @intCast(rk)) * per, sl.first);
            try std.testing.expectEqual(per, sl.count);
            for (0..per) |j| {
                const ge = sl.first + @as(u32, @intCast(j));
                const orig = std.mem.bytesToValue(fmt.TfpwExpertMeta, buf[@sizeOf(fmt.TfpwHeader) + ge * @sizeOf(fmt.TfpwExpertMeta) ..][0..@sizeOf(fmt.TfpwExpertMeta)]);
                const got = sl.metas[j];
                try std.testing.expectEqual(orig.b_bits, got.b_bits);
                if (got.b_bits == 4) {
                    try std.testing.expectEqual(@as(u64, 0), got.gate_word_off % 4);
                    try std.testing.expectEqual(@as(u64, 0), got.up_word_off % 4);
                    try std.testing.expectEqual(@as(u64, 0), got.down_word_off % 4);
                }
                const gw: usize = @intCast(fmt.tensorWords(inter, hidden, orig.b_bits));
                for (0..gw) |wi| {
                    try std.testing.expectEqual(raw_w[@intCast(orig.gate_word_off + wi)], sl.words[@intCast(got.gate_word_off + wi)]);
                }
                try std.testing.expectEqual(raw_s[orig.down_sc_off], sl.scales[got.down_sc_off]);
            }
        }
    }
}
