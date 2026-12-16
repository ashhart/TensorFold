//! TFQ weights on the Metal device: dense matrices, MoE layers, mapped shards and the store over a model directory.
const tfq5 = @import("tfq5.zig");
const open = tfq5.open;
const close = tfq5.close;
const lseek = tfq5.lseek;
const mmap = tfq5.mmap;
const munmap = tfq5.munmap;
const mtl = @import("metal4.zig");
const std = @import("std");
const Buffer = tfq5.Buffer;
const BufferRef = tfq5.BufferRef;
const DenseEntry = tfq5.DenseEntry;
const DenseShard = tfq5.DenseShard;
const ExpertDesc = tfq5.ExpertDesc;
const MAP_PRIVATE = tfq5.MAP_PRIVATE;
const O_RDONLY = tfq5.O_RDONLY;
const PROT_READ = tfq5.PROT_READ;
const PROT_WRITE = tfq5.PROT_WRITE;
const SEEK_END = tfq5.SEEK_END;
const Tfp5TensorMeta = tfq5.Tfp5TensorMeta;
const align16K = tfq5.align16K;
const align16KChecked = tfq5.align16KChecked;
const allocOrCopySlice = tfq5.allocOrCopySlice;
const canonicalModule = tfq5.canonicalModule;
const flag_has_su = tfq5.flag_has_su;
const flag_has_sv = tfq5.flag_has_sv;
const flag_per_rowblk_rate = tfq5.flag_per_rowblk_rate;
const lut_fp16_byte_offset = tfq5.lut_fp16_byte_offset;
const page_size = tfq5.page_size;
const parseMoeLayerFilename = tfq5.parseMoeLayerFilename;
const parseMoeShardMetas = tfq5.parseMoeShardMetas;
const tables_bytes = tfq5.tables_bytes;
const tables_filename = tfq5.tables_filename;
const validatePwV5Tables = tfq5.validatePwV5Tables;
const validateTfp5Header = tfq5.validateTfp5Header;
const validateTfp5TensorMeta = tfq5.validateTfp5TensorMeta;

pub const Matrix = struct {
    words: BufferRef,
    scales: BufferRef,
    su: ?BufferRef = null,
    sv: ?BufferRef = null,
    lut_fp16: BufferRef,
    rb_rates: ?BufferRef = null,
    rb_woffs: ?BufferRef = null,
    n: u32, // padded multiple of 128
    k: u32, // padded multiple of 128
    orig_n: u32,
    orig_k: u32,
    rate_x2: u8, // 3..10 for uniform, 0 for FLAG_PER_ROWBLK_RATE
    flags: u32 = 0,

    pub fn hasSu(self: Matrix) bool {
        return self.su != null and (self.flags & flag_has_su) != 0;
    }

    pub fn hasSv(self: Matrix) bool {
        return self.sv != null and (self.flags & flag_has_sv) != 0;
    }

    pub fn isMixed(self: Matrix) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

pub const MappedFile = struct {
    bytes: []u8,

    pub fn map(a: std.mem.Allocator, path: []const u8) !?MappedFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        const fd = open(zpath.ptr, O_RDONLY);
        if (fd < 0) return null;
        const sz_i64 = lseek(fd, 0, SEEK_END);
        if (sz_i64 <= 0) {
            _ = close(fd);
            return error.Tfq5Truncated;
        }
        const len: usize = @intCast(sz_i64);
        const raw = mmap(null, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        _ = close(fd);
        if (raw == null or @intFromPtr(raw) == std.math.maxInt(usize)) return error.Tfq5MapFailed;
        const ptr: [*]u8 = @ptrCast(raw.?);
        return .{ .bytes = ptr[0..len] };
    }

    pub fn deinit(self: MappedFile) void {
        _ = munmap(@ptrCast(self.bytes.ptr), self.bytes.len);
    }
};

pub const MoeLayer = struct {
    layer_idx: u32,
    num_experts: u32,
    has_gate: bool,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    map: MappedFile,
    scales_buf: Buffer,
    su_sv_buf: Buffer,
    weights_buf: Buffer,
    rb_rates_buf: Buffer,
    rb_woffs_buf: Buffer,
    gate_descs_buf: ?Buffer = null,
    up_descs_buf: Buffer,
    down_descs_buf: Buffer,
    lut_fp16: BufferRef,

    pub fn deinit(self: *MoeLayer) void {
        if (self.gate_descs_buf) |b| b.deinit();
        self.down_descs_buf.deinit();
        self.up_descs_buf.deinit();
        self.rb_woffs_buf.deinit();
        self.rb_rates_buf.deinit();
        self.weights_buf.deinit();
        self.su_sv_buf.deinit();
        self.scales_buf.deinit();
        self.map.deinit();
    }
};

pub fn listTffp5Files(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
    const zdir = try a.dupeSentinel(u8, dir, 0);
    defer a.free(zdir);
    const dp = std.c.opendir(zdir.ptr) orelse return &.{};
    defer _ = std.c.closedir(dp);

    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |n| a.free(n);
        out.deinit(a);
    }

    while (std.c.readdir(dp)) |ent| {
        const name = if (@hasField(@TypeOf(ent.*), "namlen")) ent.name[0..ent.namlen] else std.mem.sliceTo(&ent.name, 0);
        if (std.mem.endsWith(u8, name, ".tffp5")) {
            try out.ensureUnusedCapacity(a, 1);
            out.appendAssumeCapacity(try a.dupe(u8, name));
        }
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

pub const ShardSpans = struct {
    meta_off: usize,
    meta_bytes: usize,
    sc_off: usize,
    sc_len: usize,
    su_sv_off: usize,
    su_sv_len: usize,
    wt_off: usize,
    wt_len: usize,
};

pub fn shardSpans(hdr: *const tfq5.Tfp5Header, file_len: usize) !ShardSpans {
    const meta_bytes = std.math.mul(usize, @as(usize, hdr.num_tensors), @sizeOf(Tfp5TensorMeta)) catch return error.Tfq5BadBounds;
    const meta_off = std.math.cast(usize, hdr.off_meta) orelse return error.Tfq5BadBounds;
    const sc_off = std.math.cast(usize, hdr.off_scales) orelse return error.Tfq5BadBounds;
    const su_sv_off = std.math.cast(usize, hdr.off_su_sv) orelse return error.Tfq5BadBounds;
    const wt_off = std.math.cast(usize, hdr.off_weights) orelse return error.Tfq5BadBounds;
    if (meta_off < @sizeOf(tfq5.Tfp5Header)) return error.Tfq5BadBounds;
    if (sc_off % page_size != 0 or su_sv_off % page_size != 0 or wt_off % page_size != 0) return error.Tfq5Unaligned;
    if (meta_off > sc_off or meta_bytes > sc_off - meta_off) return error.Tfq5BadBounds;
    if (sc_off > su_sv_off or su_sv_off > wt_off or wt_off > file_len) return error.Tfq5BadBounds;

    const sc_halfs = std.math.cast(usize, hdr.total_scale_halfs) orelse return error.Tfq5BadBounds;
    const sc_bytes = std.math.mul(usize, sc_halfs, 2) catch return error.Tfq5BadBounds;
    const sc_len = try align16KChecked(@max(sc_bytes, page_size));
    if (sc_len > su_sv_off - sc_off) return error.Tfq5BadBounds;

    const su_sv_raw = wt_off - su_sv_off;
    const su_sv_len = if (su_sv_raw >= page_size) blk: {
        const mapped = try align16KChecked(su_sv_raw);
        if (mapped > su_sv_raw) return error.Tfq5BadBounds;
        break :blk mapped;
    } else 0;

    const wt_words = std.math.cast(usize, hdr.total_weight_words) orelse return error.Tfq5BadBounds;
    const wt_bytes = std.math.mul(usize, wt_words, 4) catch return error.Tfq5BadBounds;
    const wt_len = try align16KChecked(@max(wt_bytes, page_size));
    if (wt_len > file_len - wt_off) return error.Tfq5BadBounds;

    return .{
        .meta_off = meta_off,
        .meta_bytes = meta_bytes,
        .sc_off = sc_off,
        .sc_len = sc_len,
        .su_sv_off = su_sv_off,
        .su_sv_len = su_sv_len,
        .wt_off = wt_off,
        .wt_len = wt_len,
    };
}

pub const RowblkResize = struct {
    nbr: usize,
    r_off: u32,
    w_off: u32,
    next_rates: usize,
    next_woffs: usize,
};

pub fn checkedRowblkResize(cur_rates: usize, cur_woffs: usize, rows: u32) !RowblkResize {
    if (rows == 0 or rows % 128 != 0) return error.Tfq5BadTensorMeta;
    const nbr: usize = rows / 128;
    const r_off = std.math.cast(u32, cur_rates) orelse return error.Tfq5BadBounds;
    const w_off = std.math.cast(u32, cur_woffs) orelse return error.Tfq5BadBounds;
    const next_rates = std.math.add(usize, cur_rates, nbr) catch return error.Tfq5BadBounds;
    const woffs_add = std.math.add(usize, nbr, 1) catch return error.Tfq5BadBounds;
    const next_woffs = std.math.add(usize, cur_woffs, woffs_add) catch return error.Tfq5BadBounds;
    _ = std.math.mul(usize, next_woffs, @sizeOf(u64)) catch return error.Tfq5BadBounds;
    return .{ .nbr = nbr, .r_off = r_off, .w_off = w_off, .next_rates = next_rates, .next_woffs = next_woffs };
}

/// Fills a dense shard's rowblock tables, validating each meta before its R sizes them (a forged R asks ~300 MB).
pub fn fillDenseRowblkTables(
    a: std.mem.Allocator,
    hdr: *const tfq5.Tfp5Header,
    file_bytes: []const u8,
    metas: []const Tfp5TensorMeta,
    r_offs: []u32,
    w_offs: []u32,
    rb_rates: *std.ArrayList(u8),
    rb_woffs: *std.ArrayList(u64),
) !void {
    for (metas, 0..) |*m, mi| {
        try validateTfp5TensorMeta(hdr, file_bytes, m, null, null);
        r_offs[mi] = 0;
        w_offs[mi] = 0;
        if (!m.isPerRowblkRate()) continue;
        const rb = try checkedRowblkResize(rb_rates.items.len, rb_woffs.items.len, m.R);
        r_offs[mi] = rb.r_off;
        w_offs[mi] = rb.w_off;
        try rb_rates.resize(a, rb.next_rates);
        try rb_woffs.resize(a, rb.next_woffs);
        try validateTfp5TensorMeta(hdr, file_bytes, m, rb_rates.items[rb.r_off..][0..rb.nbr], rb_woffs.items[rb.w_off..][0 .. rb.nbr + 1]);
    }
}

pub const Store = struct {
    a: std.mem.Allocator,
    tables_map: MappedFile,
    tables_buf: Buffer,
    dummy_buf: Buffer,
    shards: std.ArrayList(DenseShard) = .empty,
    index: std.StringHashMapUnmanaged(DenseEntry) = .empty,
    moe_layers: std.AutoHashMapUnmanaged(u32, MoeLayer) = .empty,
    total_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) !?Store {
        const tbl_path = try std.fs.path.join(a, &.{ dir, tables_filename });
        defer a.free(tbl_path);
        const tbl_map_init = (try MappedFile.map(a, tbl_path)) orelse return null;
        var own_tbl_map: ?MappedFile = tbl_map_init;
        errdefer if (own_tbl_map) |m| m.deinit();

        const names = try listTffp5Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) {
            own_tbl_map = null;
            tbl_map_init.deinit();
            return null;
        }

        try validatePwV5Tables(own_tbl_map.?.bytes);

        var own_tbl_buf: ?Buffer = try ctx.allocBufferNoCopy(own_tbl_map.?.bytes.ptr, align16K(tables_bytes));
        errdefer if (own_tbl_buf) |b| b.deinit();
        var own_dummy_buf: ?Buffer = try ctx.allocBuffer(64);
        errdefer if (own_dummy_buf) |b| b.deinit();
        @memset(own_dummy_buf.?.ptr[0..64], 0);

        const tbl_map = own_tbl_map.?;
        const tbl_buf = own_tbl_buf.?;
        const dummy_buf = own_dummy_buf.?;
        own_tbl_map = null;
        own_tbl_buf = null;
        own_dummy_buf = null;
        var store = Store{
            .a = a,
            .tables_map = tbl_map,
            .tables_buf = tbl_buf,
            .dummy_buf = dummy_buf,
            .total_bytes = tbl_map.bytes.len,
        };
        errdefer store.deinit();

        const lut_ref = store.tables_buf.view(lut_fp16_byte_offset);

        for (names) |fname| {
            const path = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(path);
            const mf = (try MappedFile.map(a, path)) orelse continue;
            var own_mf: ?MappedFile = mf;
            errdefer if (own_mf) |m| m.deinit();

            const hdr = try validateTfp5Header(mf.bytes);
            const spans = try shardSpans(&hdr, mf.bytes.len);
            const metas = try a.alloc(Tfp5TensorMeta, hdr.num_tensors);
            var own_metas: ?[]Tfp5TensorMeta = metas;
            errdefer if (own_metas) |ms| a.free(ms);
            @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[spans.meta_off..][0..spans.meta_bytes]);

            const sc_buf = try ctx.allocBufferNoCopy(mf.bytes.ptr + spans.sc_off, spans.sc_len);
            var own_sc_buf: ?Buffer = sc_buf;
            errdefer if (own_sc_buf) |b| b.deinit();
            const su_sv_buf = if (spans.su_sv_len >= page_size)
                try ctx.allocBufferNoCopy(mf.bytes.ptr + spans.su_sv_off, spans.su_sv_len)
            else
                try ctx.allocBuffer(64);
            var own_su_sv_buf: ?Buffer = su_sv_buf;
            errdefer if (own_su_sv_buf) |b| b.deinit();
            const wt_buf = try ctx.allocBufferNoCopy(mf.bytes.ptr + spans.wt_off, spans.wt_len);
            var own_wt_buf: ?Buffer = wt_buf;
            errdefer if (own_wt_buf) |b| b.deinit();

            if (parseMoeLayerFilename(fname)) |layer_idx| {
                var parsed = try parseMoeShardMetas(a, &hdr, mf.bytes, metas);
                defer parsed.deinit(a);
                a.free(metas);
                own_metas = null;

                const rb_r_buf = try allocOrCopySlice(ctx, u8, parsed.rb_rates);
                var own_rb_r: ?Buffer = rb_r_buf;
                errdefer if (own_rb_r) |b| b.deinit();
                const rb_w_buf = try allocOrCopySlice(ctx, u64, parsed.rb_woffs);
                var own_rb_w: ?Buffer = rb_w_buf;
                errdefer if (own_rb_w) |b| b.deinit();
                const up_d_buf = try allocOrCopySlice(ctx, ExpertDesc, parsed.up_descs);
                var own_up_d: ?Buffer = up_d_buf;
                errdefer if (own_up_d) |b| b.deinit();
                const dn_d_buf = try allocOrCopySlice(ctx, ExpertDesc, parsed.down_descs);
                var own_dn_d: ?Buffer = dn_d_buf;
                errdefer if (own_dn_d) |b| b.deinit();
                const gt_d_buf: ?Buffer = if (parsed.gate_descs) |gd| try allocOrCopySlice(ctx, ExpertDesc, gd) else null;
                var own_gt_d: ?Buffer = gt_d_buf;
                errdefer if (own_gt_d) |b| b.deinit();

                const gop = try store.moe_layers.getOrPut(a, layer_idx);
                if (gop.found_existing) return error.Tfq5DuplicateLayer;
                own_mf = null;
                own_sc_buf = null;
                own_su_sv_buf = null;
                own_wt_buf = null;
                own_rb_r = null;
                own_rb_w = null;
                own_up_d = null;
                own_dn_d = null;
                own_gt_d = null;
                gop.value_ptr.* = .{
                    .layer_idx = layer_idx,
                    .num_experts = parsed.num_experts,
                    .has_gate = parsed.has_gate,
                    .hidden_size = parsed.hidden_size,
                    .padded_hidden = parsed.padded_hidden,
                    .moe_inter = parsed.moe_inter,
                    .padded_inter = parsed.padded_inter,
                    .map = mf,
                    .scales_buf = sc_buf,
                    .su_sv_buf = su_sv_buf,
                    .weights_buf = wt_buf,
                    .rb_rates_buf = rb_r_buf,
                    .rb_woffs_buf = rb_w_buf,
                    .gate_descs_buf = gt_d_buf,
                    .up_descs_buf = up_d_buf,
                    .down_descs_buf = dn_d_buf,
                    .lut_fp16 = lut_ref,
                };
                store.total_bytes += mf.bytes.len;
            } else {
                var rb_rates: std.ArrayList(u8) = .empty;
                defer rb_rates.deinit(a);
                var rb_woffs: std.ArrayList(u64) = .empty;
                defer rb_woffs.deinit(a);
                const r_offs = try a.alloc(u32, metas.len);
                defer a.free(r_offs);
                const w_offs = try a.alloc(u32, metas.len);
                defer a.free(w_offs);

                try fillDenseRowblkTables(a, &hdr, mf.bytes, metas, r_offs, w_offs, &rb_rates, &rb_woffs);

                const rb_r_buf = try allocOrCopySlice(ctx, u8, rb_rates.items);
                var own_rb_r: ?Buffer = rb_r_buf;
                errdefer if (own_rb_r) |b| b.deinit();
                const rb_w_buf = try allocOrCopySlice(ctx, u64, rb_woffs.items);
                var own_rb_w: ?Buffer = rb_w_buf;
                errdefer if (own_rb_w) |b| b.deinit();

                const si = store.shards.items.len;
                try store.shards.append(a, .{
                    .map = mf,
                    .scales_buf = sc_buf,
                    .su_sv_buf = su_sv_buf,
                    .weights_buf = wt_buf,
                    .rb_rates_buf = rb_r_buf,
                    .rb_woffs_buf = rb_w_buf,
                    .metas = metas,
                });
                own_mf = null;
                own_metas = null;
                own_sc_buf = null;
                own_su_sv_buf = null;
                own_wt_buf = null;
                own_rb_r = null;
                own_rb_w = null;
                store.total_bytes += mf.bytes.len;

                for (store.shards.items[si].metas, 0..) |*m, mi| {
                    const key = canonicalModule(m.nameSlice());
                    if (key.len == 0) return error.Tfq5BadTensorMeta;
                    const gop = try store.index.getOrPut(a, key);
                    if (gop.found_existing) return error.Tfq5DuplicateTensor;
                    gop.value_ptr.* = .{
                        .shard_idx = si,
                        .meta_idx = mi,
                        .rb_rates_off = r_offs[mi],
                        .rb_woffs_off = w_offs[mi],
                    };
                }
            }
        }

        if (store.shards.items.len == 0 and store.moe_layers.count() == 0) {
            store.deinit();
            return null;
        }
        return store;
    }

    pub fn find(self: *const Store, module: []const u8, expected_n: usize, expected_k: usize) ?Matrix {
        const key = canonicalModule(module);
        const e = self.index.get(key) orelse return null;
        const sh = &self.shards.items[e.shard_idx];
        const m = &sh.metas[e.meta_idx];
        if (!((m.orig_R == expected_n and m.orig_C == expected_k) or (m.R == expected_n and m.C == expected_k))) {
            return null;
        }
        const w_off_u = std.math.cast(usize, m.word_off) orelse return null;
        const w_byte = std.math.mul(usize, w_off_u, 4) catch return null;
        const sc_byte = std.math.mul(usize, @as(usize, m.sc_off), 2) catch return null;
        const su_byte = std.math.mul(usize, @as(usize, m.su_off), 2) catch return null;
        const sv_byte = std.math.mul(usize, @as(usize, m.sv_off), 2) catch return null;
        const rbw_byte = std.math.mul(usize, @as(usize, e.rb_woffs_off), 8) catch return null;
        return .{
            .words = sh.weights_buf.view(w_byte),
            .scales = sh.scales_buf.view(sc_byte),
            .su = if (m.hasSu()) sh.su_sv_buf.view(su_byte) else null,
            .sv = if (m.hasSv()) sh.su_sv_buf.view(sv_byte) else null,
            .lut_fp16 = self.tables_buf.view(lut_fp16_byte_offset),
            .rb_rates = if (m.isPerRowblkRate()) sh.rb_rates_buf.view(e.rb_rates_off) else null,
            .rb_woffs = if (m.isPerRowblkRate()) sh.rb_woffs_buf.view(rbw_byte) else null,
            .n = m.R,
            .k = m.C,
            .orig_n = m.orig_R,
            .orig_k = m.orig_C,
            .rate_x2 = @intCast(m.rate_x2),
            .flags = m.flags,
        };
    }

    pub fn findMoeLayer(self: *const Store, layer_idx: usize) ?*const MoeLayer {
        const idx = std.math.cast(u32, layer_idx) orelse return null;
        return self.moe_layers.getPtr(idx);
    }

    pub fn dummyRef(self: *const Store) BufferRef {
        return self.dummy_buf.view(0);
    }

    pub fn deinit(self: *Store) void {
        self.index.deinit(self.a);
        for (self.shards.items) |*sh| sh.deinit(self.a);
        self.shards.deinit(self.a);
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| ml.deinit();
        self.moe_layers.deinit(self.a);
        self.dummy_buf.deinit();
        self.tables_buf.deinit();
        self.tables_map.deinit();
    }
};

test "tfq5_store: findMoeLayer refuses u32-overflowing layer indices without panicking" {
    var store = Store{
        .a = std.testing.allocator,
        .tables_map = .{ .bytes = &.{} },
        .tables_buf = undefined,
        .dummy_buf = undefined,
    };
    defer store.moe_layers.deinit(std.testing.allocator);
    try std.testing.expect(store.findMoeLayer(0) == null);
    if (@bitSizeOf(usize) > 32) {
        try std.testing.expect(store.findMoeLayer(@as(usize, std.math.maxInt(u32)) + 1) == null);
    }
}

test "tfq5_store: shardSpans enforces non-overlapping sections, alignment, and checked casts" {
    var hdr = std.mem.zeroes(tfq5.Tfp5Header);
    hdr.num_tensors = 1;
    hdr.off_meta = @sizeOf(tfq5.Tfp5Header);
    hdr.off_scales = page_size;
    hdr.off_su_sv = 2 * page_size;
    hdr.off_weights = 3 * page_size;
    hdr.total_scale_halfs = 64;
    hdr.total_weight_words = 128;

    const ok = try shardSpans(&hdr, 4 * page_size);
    try std.testing.expectEqual(@as(usize, page_size), ok.sc_len);
    try std.testing.expectEqual(@as(usize, page_size), ok.su_sv_len);
    try std.testing.expectEqual(@as(usize, page_size), ok.wt_len);

    // Empty su_sv span (off_su_sv == off_weights) uses 0 mapped length (dummy buffer path).
    var empty_susv = hdr;
    empty_susv.off_weights = 2 * page_size;
    const ok_empty = try shardSpans(&empty_susv, 3 * page_size);
    try std.testing.expectEqual(@as(usize, 0), ok_empty.su_sv_len);

    // Scales overlapping su_sv (off_scales == off_su_sv) must refuse instead of mapping weights.
    var sc_overlap = hdr;
    sc_overlap.off_su_sv = page_size;
    sc_overlap.total_scale_halfs = 0;
    try std.testing.expectError(error.Tfq5BadBounds, shardSpans(&sc_overlap, 4 * page_size));

    // Inverted su_sv/weights offsets must refuse instead of underflowing off_weights - off_su_sv.
    var inverted = hdr;
    inverted.off_su_sv = 3 * page_size;
    inverted.off_weights = 2 * page_size;
    try std.testing.expectError(error.Tfq5BadBounds, shardSpans(&inverted, 4 * page_size));

    // Header-overlapping off_meta, unaligned off_su_sv, and wrapping counts refuse cleanly.
    var bad_meta = hdr;
    bad_meta.off_meta = 0;
    try std.testing.expectError(error.Tfq5BadBounds, shardSpans(&bad_meta, 4 * page_size));

    var unaligned = hdr;
    unaligned.off_su_sv = 2 * page_size + 64;
    try std.testing.expectError(error.Tfq5Unaligned, shardSpans(&unaligned, 4 * page_size));

    var wrap_wt = hdr;
    wrap_wt.total_weight_words = @as(u64, 1) << 62;
    try std.testing.expectError(error.Tfq5BadBounds, shardSpans(&wrap_wt, 4 * page_size));
}

test "tfq5_store: checkedRowblkResize refuses unaligned rows and u32/usize overflows" {
    const ok = try checkedRowblkResize(10, 12, 256);
    try std.testing.expectEqual(@as(usize, 2), ok.nbr);
    try std.testing.expectEqual(@as(u32, 10), ok.r_off);
    try std.testing.expectEqual(@as(u32, 12), ok.w_off);
    try std.testing.expectEqual(@as(usize, 12), ok.next_rates);
    try std.testing.expectEqual(@as(usize, 15), ok.next_woffs);

    try std.testing.expectError(error.Tfq5BadTensorMeta, checkedRowblkResize(0, 0, 0));
    try std.testing.expectError(error.Tfq5BadTensorMeta, checkedRowblkResize(0, 0, 129));
    try std.testing.expectError(error.Tfq5BadBounds, checkedRowblkResize(std.math.maxInt(usize), 0, 128));
    try std.testing.expectError(error.Tfq5BadBounds, checkedRowblkResize(0, std.math.maxInt(usize) / 8, 128));
    if (@bitSizeOf(usize) > 32) {
        try std.testing.expectError(error.Tfq5BadBounds, checkedRowblkResize(@as(usize, std.math.maxInt(u32)) + 1, 0, 128));
    }
}

test "tfq5_store: listing releases names at every allocation refusal" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "a.tffp5", .data = "" });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    const listOne = struct {
        fn run(a: std.mem.Allocator, path: []const u8) !void {
            const names = try listTffp5Files(a, path);
            defer {
                for (names) |n| a.free(n);
                a.free(names);
            }
            try std.testing.expectEqual(@as(usize, 1), names.len);
            try std.testing.expectEqualStrings("a.tffp5", names[0]);
        }
    }.run;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, listOne, .{dir});
}
