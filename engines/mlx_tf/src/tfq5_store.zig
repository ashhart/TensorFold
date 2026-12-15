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
        const name = ent.name[0..ent.namlen];
        if (std.mem.endsWith(u8, name, ".tffp5")) {
            try out.append(a, try a.dupe(u8, name));
        }
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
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
        const tbl_opt = try MappedFile.map(a, tbl_path);
        if (tbl_opt == null) return null;

        const names = try listTffp5Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) {
            tbl_opt.?.deinit();
            return null;
        }

        var own_tbl_map: ?MappedFile = tbl_opt.?;
        errdefer if (own_tbl_map) |m| m.deinit();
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
            const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(Tfp5TensorMeta);
            const metas = try a.alloc(Tfp5TensorMeta, hdr.num_tensors);
            var own_metas: ?[]Tfp5TensorMeta = metas;
            errdefer if (own_metas) |ms| a.free(ms);
            @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0..meta_bytes]);

            const sc_off: usize = @intCast(hdr.off_scales);
            const sc_len = try align16KChecked(@max(std.math.mul(usize, @as(usize, @intCast(hdr.total_scale_halfs)), 2) catch return error.Tfq5BadBounds, page_size));
            const su_sv_off: usize = @intCast(hdr.off_su_sv);
            const su_sv_raw_len: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
            const wt_off: usize = @intCast(hdr.off_weights);
            const wt_len = try align16KChecked(@max(std.math.mul(usize, @as(usize, @intCast(hdr.total_weight_words)), 4) catch return error.Tfq5BadBounds, page_size));
            if (sc_off > mf.bytes.len or sc_len > mf.bytes.len - sc_off or
                wt_off > mf.bytes.len or wt_len > mf.bytes.len - wt_off) return error.Tfq5BadBounds;

            const sc_buf = try ctx.allocBufferNoCopy(mf.bytes.ptr + sc_off, sc_len);
            var own_sc_buf: ?Buffer = sc_buf;
            errdefer if (own_sc_buf) |b| b.deinit();
            const su_sv_buf = if (su_sv_raw_len >= page_size)
                try ctx.allocBufferNoCopy(mf.bytes.ptr + su_sv_off, align16K(su_sv_raw_len))
            else
                try ctx.allocBuffer(64);
            var own_su_sv_buf: ?Buffer = su_sv_buf;
            errdefer if (own_su_sv_buf) |b| b.deinit();
            const wt_buf = try ctx.allocBufferNoCopy(mf.bytes.ptr + wt_off, wt_len);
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

                for (metas, 0..) |*m, mi| {
                    if (m.isPerRowblkRate()) {
                        if (m.R == 0 or m.R % 128 != 0) return error.Tfq5BadTensorMeta;
                        const nbr: usize = m.R / 128;
                        r_offs[mi] = std.math.cast(u32, rb_rates.items.len) orelse return error.Tfq5BadBounds;
                        w_offs[mi] = std.math.cast(u32, rb_woffs.items.len) orelse return error.Tfq5BadBounds;
                        try rb_rates.resize(a, rb_rates.items.len + nbr);
                        try rb_woffs.resize(a, rb_woffs.items.len + nbr + 1);
                        try validateTfp5TensorMeta(
                            &hdr,
                            mf.bytes,
                            m,
                            rb_rates.items[r_offs[mi]..][0..nbr],
                            rb_woffs.items[w_offs[mi]..][0 .. nbr + 1],
                        );
                    } else {
                        r_offs[mi] = 0;
                        w_offs[mi] = 0;
                        try validateTfp5TensorMeta(&hdr, mf.bytes, m, null, null);
                    }
                }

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
        return .{
            .words = sh.weights_buf.view(@intCast(m.word_off * 4)),
            .scales = sh.scales_buf.view(@as(usize, m.sc_off) * 2),
            .su = if (m.hasSu()) sh.su_sv_buf.view(@as(usize, m.su_off) * 2) else null,
            .sv = if (m.hasSv()) sh.su_sv_buf.view(@as(usize, m.sv_off) * 2) else null,
            .lut_fp16 = self.tables_buf.view(lut_fp16_byte_offset),
            .rb_rates = if (m.isPerRowblkRate()) sh.rb_rates_buf.view(e.rb_rates_off) else null,
            .rb_woffs = if (m.isPerRowblkRate()) sh.rb_woffs_buf.view(@as(usize, e.rb_woffs_off) * 8) else null,
            .n = m.R,
            .k = m.C,
            .orig_n = m.orig_R,
            .orig_k = m.orig_C,
            .rate_x2 = @intCast(m.rate_x2),
            .flags = m.flags,
        };
    }

    pub fn findMoeLayer(self: *const Store, layer_idx: usize) ?*const MoeLayer {
        return self.moe_layers.getPtr(@intCast(layer_idx));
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
