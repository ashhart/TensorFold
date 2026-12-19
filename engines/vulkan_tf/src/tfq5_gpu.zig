//! TFQ5 on the GPU: tables, dense matrices and MoE layers uploaded from shards, and the store that loads them.

const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const flag_has_su = @import("tfq5_format.zig").flag_has_su;
const flag_has_sv = @import("tfq5_format.zig").flag_has_sv;
const flag_per_rowblk_rate = @import("tfq5_format.zig").flag_per_rowblk_rate;
const PwV5Tables = @import("tfq5_format.zig").PwV5Tables;
const Tfp5TensorMeta = @import("tfq5_format.zig").Tfp5TensorMeta;
const Tfq5ExpertMeta = @import("tfq5_format.zig").Tfq5ExpertMeta;
const alignUp16K = @import("tfq5_format.zig").alignUp16K;
const alignUp16KChecked = @import("tfq5_format.zig").alignUp16KChecked;
const rowblkMetaPadBytes = @import("tfq5_format.zig").rowblkMetaPadBytes;
const rowblkMetaBytes = @import("tfq5_format.zig").rowblkMetaBytes;
const buildCanonicalPwV5 = @import("tfq5_lut.zig").buildCanonicalPwV5;
const parsePwV5Bytes = @import("tfq5_lut.zig").parsePwV5Bytes;
const parseTfp5Bytes = @import("tfq5_shard.zig").parseTfp5Bytes;
const parseMoeShardMetas = @import("tfq5_shard.zig").parseMoeShardMetas;

const is_windows = builtin.os.tag == .windows;

// ============================================================================
// Vulkan GPU Uploaders & Runtime Types (Tfq5Tables, Tfq5Matrix, Tfq5MoeLayer, Store)
// ============================================================================
fn uploadOrImportRegion(
    ctx: *gpu.Context,
    host_ptr: [*]const u8,
    aligned_len: usize,
    force_zero_copy: bool,
    used_zc: *bool,
    zc_bytes: *usize,
) !gpu.Buffer {
    if (ctx.caps.is_uma and ctx.caps.has_ext_host_mem) {
        const zc_opt = if (force_zero_copy)
            ctx.tryAllocBufferNoCopy(host_ptr, aligned_len)
        else
            ctx.tryAllocBufferNoCopyDeviceLocal(host_ptr, aligned_len);
        if (zc_opt) |buf| {
            used_zc.* = true;
            zc_bytes.* += aligned_len;
            return buf;
        }
    }
    const db = try ctx.allocDeviceBuffer(aligned_len);
    errdefer ctx.freeBuffer(db);
    try ctx.upload(db, 0, host_ptr[0..aligned_len]);
    return db;
}

pub const Tfq5Tables = struct {
    ctx: *gpu.Context,
    lut_fp16_buf: gpu.Buffer,
    lut_e4m3_buf: gpu.Buffer,
    lut_fp16_host: [2048]u16,
    lut_e4m3_host: [2048]u8,
    payload_xxh64: u64,

    pub fn initFromTables(ctx: *gpu.Context, tbl: PwV5Tables) !Tfq5Tables {
        const fp16_buf = try ctx.allocDeviceBuffer(2048 * @sizeOf(u16));
        errdefer ctx.freeBuffer(fp16_buf);
        try ctx.upload(fp16_buf, 0, std.mem.sliceAsBytes(&tbl.lut_fp16));

        const e4m3_buf = try ctx.allocDeviceBuffer(2048 * @sizeOf(u8));
        errdefer ctx.freeBuffer(e4m3_buf);
        try ctx.upload(e4m3_buf, 0, &tbl.lut_e4m3);

        return .{
            .ctx = ctx,
            .lut_fp16_buf = fp16_buf,
            .lut_e4m3_buf = e4m3_buf,
            .lut_fp16_host = tbl.lut_fp16,
            .lut_e4m3_host = tbl.lut_e4m3,
            .payload_xxh64 = tbl.payload_xxh64,
        };
    }

    pub fn initCanonical(ctx: *gpu.Context) !Tfq5Tables {
        return initFromTables(ctx, buildCanonicalPwV5());
    }

    pub fn loadFile(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8) !Tfq5Tables {
        const raw = try os.mapFile(a, path);
        defer os.unmapFile(raw);
        const tbl = try parsePwV5Bytes(raw);
        return initFromTables(ctx, tbl);
    }

    pub fn deinit(self: *Tfq5Tables) void {
        self.ctx.freeBuffer(self.lut_e4m3_buf);
        self.ctx.freeBuffer(self.lut_fp16_buf);
    }
};

pub const Tfq5Matrix = struct {
    w_u32: gpu.BufferRef = .{},
    scales_f16: gpu.BufferRef = .{},
    su_f16: gpu.BufferRef = .{},
    sv_f16: gpu.BufferRef = .{},
    rowblk_rates_u8: gpu.BufferRef = .{},
    rowblk_word_offs_u64: gpu.BufferRef = .{},
    R: u32 = 0,
    C: u32 = 0,
    orig_R: u32 = 0,
    orig_C: u32 = 0,
    rate_x2: u32 = 0,
    flags: u32 = 0,

    pub inline fn hasSu(self: Tfq5Matrix) bool {
        return (self.flags & flag_has_su) != 0 and self.su_f16.gpu_addr != 0;
    }

    pub inline fn hasSv(self: Tfq5Matrix) bool {
        return (self.flags & flag_has_sv) != 0 and self.sv_f16.gpu_addr != 0;
    }

    pub inline fn isPerRowblkRate(self: Tfq5Matrix) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

pub const Tfq5MoeLayer = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    mapped: ?[]const u8 = null,
    weights_buf: gpu.Buffer,
    scales_buf: gpu.Buffer,
    su_sv_buf: ?gpu.Buffer = null,
    metas_buf: gpu.Buffer,
    metas: []Tfq5ExpertMeta,
    layer_idx: u32,
    num_experts: u32,
    hidden_size: u32,
    moe_inter: u32,
    orig_hidden: u32,
    orig_inter: u32,
    has_gate: bool,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn loadFromFile(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        path: []const u8,
        layer_idx: u32,
        force_zero_copy: bool,
        verify_checksums: bool,
    ) !Tfq5MoeLayer {
        const mapped = try os.mapFile(a, path);
        // Unmapped on every failure; a zero-copy layer takes the mapping only once nothing can fail.
        var keep_map = false;
        defer if (!keep_map) {
            os.unmapFile(mapped);
            os.dropFileCache(a, path);
        };

        const parsed = try parseTfp5Bytes(mapped, verify_checksums);
        const layout = try parseMoeShardMetas(a, parsed);
        errdefer a.free(layout.metas);

        const hdr = parsed.hdr;
        const sc_off: usize = @intCast(hdr.off_scales);
        const susv_off: usize = @intCast(hdr.off_su_sv);
        const wt_off: usize = @intCast(hdr.off_weights);

        const sc_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_scale_halfs, @sizeOf(u16)) catch return error.Tfq5BadBounds, 4096)));
        const susv_raw_len = wt_off - susv_off;
        const wt_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_weight_words, @sizeOf(u32)) catch return error.Tfq5BadBounds, 4096)));
        if (sc_off > susv_off or sc_len > susv_off - sc_off or wt_off > mapped.len or wt_len > mapped.len - wt_off) {
            return error.Tfq5BadBounds;
        }

        var used_zc = false;
        var zc_bytes: usize = 0;

        const scales_buf = try uploadOrImportRegion(ctx, mapped.ptr + sc_off, sc_len, force_zero_copy, &used_zc, &zc_bytes);
        errdefer ctx.freeBuffer(scales_buf);

        var su_sv_buf: ?gpu.Buffer = null;
        errdefer if (su_sv_buf) |b| ctx.freeBuffer(b);
        if (susv_raw_len > 0) {
            const susv_len: usize = @intCast(alignUp16K(@max(susv_raw_len, 4096)));
            if (susv_off > mapped.len or susv_len > mapped.len - susv_off) return error.Tfq5BadBounds;
            su_sv_buf = try uploadOrImportRegion(ctx, mapped.ptr + susv_off, susv_len, force_zero_copy, &used_zc, &zc_bytes);
        }

        const weights_buf = try uploadOrImportRegion(ctx, mapped.ptr + wt_off, wt_len, force_zero_copy, &used_zc, &zc_bytes);
        errdefer ctx.freeBuffer(weights_buf);

        const metas_bytes = std.mem.sliceAsBytes(layout.metas);
        const metas_buf = try ctx.allocDeviceBuffer(@max(metas_bytes.len, 64));
        errdefer ctx.freeBuffer(metas_buf);
        try ctx.upload(metas_buf, 0, metas_bytes);

        var total: usize = scales_buf.len + weights_buf.len + metas_buf.len;
        if (su_sv_buf) |b| total += b.len;

        keep_map = used_zc;
        return .{
            .a = a,
            .ctx = ctx,
            .mapped = if (used_zc) mapped else null,
            .weights_buf = weights_buf,
            .scales_buf = scales_buf,
            .su_sv_buf = su_sv_buf,
            .metas_buf = metas_buf,
            .metas = layout.metas,
            .layer_idx = layer_idx,
            .num_experts = layout.num_experts,
            .hidden_size = layout.hidden_size,
            .moe_inter = layout.moe_inter,
            .orig_hidden = layout.orig_hidden,
            .orig_inter = layout.orig_inter,
            .has_gate = layout.has_gate,
            .total_bytes = total,
            .zero_copy_bytes = zc_bytes,
        };
    }

    pub fn deinit(self: *Tfq5MoeLayer) void {
        self.ctx.freeBuffer(self.metas_buf);
        self.ctx.freeBuffer(self.weights_buf);
        if (self.su_sv_buf) |b| self.ctx.freeBuffer(b);
        self.ctx.freeBuffer(self.scales_buf);
        self.a.free(self.metas);
        if (self.mapped) |m| os.unmapFile(m);
    }
};

// Parse `moe_L{ll}.tffp5` filename -> layer index u32, or null if not a MoE shard filename.
pub fn parseMoeShardLayerIdx(fname: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, fname, "moe_L")) return null;
    if (!std.mem.endsWith(u8, fname, ".tffp5")) return null;
    const digits = fname["moe_L".len .. fname.len - ".tffp5".len];
    if (digits.len == 0) return null;
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

pub fn canonicalModule(name: []const u8) []const u8 {
    var s = name;
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    if (std.mem.startsWith(u8, s, "language_model.model.")) {
        s = s["language_model.model.".len..];
    } else if (std.mem.startsWith(u8, s, "model.language_model.")) {
        s = s["model.language_model.".len..];
    } else if (std.mem.startsWith(u8, s, "language_model.")) {
        s = s["language_model.".len..];
    } else if (std.mem.startsWith(u8, s, "model.")) {
        s = s["model.".len..];
    }
    return s;
}

pub fn listTffp5Files(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |n| a.free(n);
        out.deinit(a);
    }

    if (comptime is_windows) {
        const win = struct {
            const INVALID_HANDLE_VALUE: usize = @bitCast(@as(isize, -1));
            const WIN32_FIND_DATAA = extern struct {
                dwFileAttributes: u32,
                ftCreationTime: [2]u32,
                ftLastAccessTime: [2]u32,
                ftLastWriteTime: [2]u32,
                nFileSizeHigh: u32,
                nFileSizeLow: u32,
                dwReserved0: u32,
                dwReserved1: u32,
                cFileName: [260]u8,
                cAlternateFileName: [14]u8,
            };
            extern "kernel32" fn FindFirstFileA(lpFileName: [*:0]const u8, lpFindFileData: *WIN32_FIND_DATAA) callconv(.winapi) *anyopaque;
            extern "kernel32" fn FindNextFileA(hFindFile: *anyopaque, lpFindFileData: *WIN32_FIND_DATAA) callconv(.winapi) i32;
            extern "kernel32" fn FindClose(hFindFile: *anyopaque) callconv(.winapi) i32;
        };
        const pattern = try std.fmt.allocPrint(a, "{s}\\*.tffp5", .{dir});
        defer a.free(pattern);
        const zpat = try a.dupeSentinel(u8, pattern, 0);
        defer a.free(zpat);

        var fd_data: win.WIN32_FIND_DATAA = std.mem.zeroes(win.WIN32_FIND_DATAA);
        const h = win.FindFirstFileA(zpat.ptr, &fd_data);
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return out.toOwnedSlice(a);
        defer _ = win.FindClose(h);

        while (true) {
            const name = std.mem.sliceTo(&fd_data.cFileName, 0);
            if (name.len > 0 and name[0] != 0x2e and std.mem.endsWith(u8, name, ".tffp5")) {
                try out.ensureUnusedCapacity(a, 1);
                out.appendAssumeCapacity(try a.dupe(u8, name));
            }
            if (win.FindNextFileA(h, &fd_data) == 0) break;
        }
    } else {
        const zdir = try a.dupeSentinel(u8, dir, 0);
        defer a.free(zdir);
        const dp = std.c.opendir(zdir.ptr) orelse return out.toOwnedSlice(a);
        defer _ = std.c.closedir(dp);

        while (std.c.readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (name.len > 0 and name[0] != 0x2e and std.mem.endsWith(u8, name, ".tffp5")) {
                try out.ensureUnusedCapacity(a, 1);
                out.appendAssumeCapacity(try a.dupe(u8, name));
            }
        }
    }

    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

pub fn hasTfq5Files(a: std.mem.Allocator, dir: []const u8) bool {
    const names = listTffp5Files(a, dir) catch return false;
    defer {
        for (names) |n| a.free(n);
        a.free(names);
    }
    return names.len > 0;
}

const LoadedDenseShard = struct {
    mapped: ?[]const u8 = null,
    scales_buf: gpu.Buffer,
    su_sv_buf: ?gpu.Buffer = null,
    weights_buf: gpu.Buffer,
    bmeta_buf: ?gpu.Buffer = null,
    bmeta_base_file_off: u64 = 0,
    metas: []Tfp5TensorMeta,
};

const DenseIndexEntry = struct {
    shard_idx: usize,
    meta_idx: usize,
};

pub const Store = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    tables: Tfq5Tables,
    dense_shards: std.ArrayList(LoadedDenseShard) = .empty,
    dense_index: std.StringHashMapUnmanaged(DenseIndexEntry) = .empty,
    moe_layers: std.AutoHashMapUnmanaged(u32, Tfq5MoeLayer) = .empty,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *gpu.Context, dir: []const u8, force_zero_copy: bool) !?Store {
        const names = try listTffp5Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) return null;

        const pw_path = try std.fs.path.join(a, &.{ dir, "pw_v5_tables.bin" });
        defer a.free(pw_path);
        const tables = Tfq5Tables.loadFile(a, ctx, pw_path) catch |err| switch (err) {
            error.FileNotFound, error.MapFailed => try Tfq5Tables.initCanonical(ctx),
            else => return err,
        };

        var store = Store{
            .a = a,
            .ctx = ctx,
            .tables = tables,
            .total_bytes = tables.lut_fp16_buf.len + tables.lut_e4m3_buf.len,
        };
        errdefer store.deinit();

        for (names) |fname| {
            const spath = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(spath);

            if (parseMoeShardLayerIdx(fname)) |layer_idx| {
                var moe_l = try Tfq5MoeLayer.loadFromFile(a, ctx, spath, layer_idx, force_zero_copy, true);
                errdefer moe_l.deinit();
                const gop = try store.moe_layers.getOrPut(a, layer_idx);
                if (gop.found_existing) return error.Tfq5DuplicateTensor;
                gop.value_ptr.* = moe_l;
                store.total_bytes += moe_l.total_bytes;
                store.zero_copy_bytes += moe_l.zero_copy_bytes;
                continue;
            }

            const mapped = try os.mapFile(a, spath);
            // As in loadFromFile: unmapped on every failure until a zero-copy shard owns it.
            var keep_map = false;
            defer if (!keep_map) {
                os.unmapFile(mapped);
                os.dropFileCache(a, spath);
            };

            const parsed = try parseTfp5Bytes(mapped, true);
            const hdr = parsed.hdr;
            const metas_copy = try a.alloc(Tfp5TensorMeta, parsed.metas.len);
            errdefer a.free(metas_copy);
            @memcpy(std.mem.sliceAsBytes(metas_copy), std.mem.sliceAsBytes(parsed.metas));

            const sc_off: usize = @intCast(hdr.off_scales);
            const susv_off: usize = @intCast(hdr.off_su_sv);
            const wt_off: usize = @intCast(hdr.off_weights);
            const sc_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_scale_halfs, @sizeOf(u16)) catch return error.Tfq5BadBounds, 4096)));
            const wt_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_weight_words, @sizeOf(u32)) catch return error.Tfq5BadBounds, 4096)));
            if (sc_off > susv_off or sc_len > susv_off - sc_off or wt_off > mapped.len or wt_len > mapped.len - wt_off) {
                return error.Tfq5BadBounds;
            }

            var used_zc = false;
            const sc_buf = try uploadOrImportRegion(ctx, mapped.ptr + sc_off, sc_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(sc_buf);

            var su_sv_buf: ?gpu.Buffer = null;
            errdefer if (su_sv_buf) |b| ctx.freeBuffer(b);
            if (wt_off > susv_off) {
                const susv_len: usize = @intCast(alignUp16K(@max(wt_off - susv_off, 4096)));
                if (susv_off > mapped.len or susv_len > mapped.len - susv_off) return error.Tfq5BadBounds;
                su_sv_buf = try uploadOrImportRegion(ctx, mapped.ptr + susv_off, susv_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            }

            const wt_buf = try uploadOrImportRegion(ctx, mapped.ptr + wt_off, wt_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(wt_buf);

            var min_bm: u64 = std.math.maxInt(u64);
            var max_bm: u64 = 0;
            for (metas_copy) |m| {
                if ((m.flags & flag_per_rowblk_rate) != 0) {
                    const bm_end = m.block_meta_off + rowblkMetaBytes(m.R / 128);
                    if (m.block_meta_off < min_bm) min_bm = m.block_meta_off;
                    if (bm_end > max_bm) max_bm = bm_end;
                }
            }
            var bmeta_buf: ?gpu.Buffer = null;
            errdefer if (bmeta_buf) |b| ctx.freeBuffer(b);
            if (min_bm < max_bm) {
                const bm_bytes: usize = @intCast(max_bm - min_bm);
                const db = try ctx.allocDeviceBuffer(@max(bm_bytes, 64));
                errdefer ctx.freeBuffer(db);
                try ctx.upload(db, 0, mapped[@intCast(min_bm)..][0..bm_bytes]);
                bmeta_buf = db;
            }

            try appendDenseShard(&store, .{
                .mapped = if (used_zc) mapped else null,
                .scales_buf = sc_buf,
                .su_sv_buf = su_sv_buf,
                .weights_buf = wt_buf,
                .bmeta_buf = bmeta_buf,
                .bmeta_base_file_off = if (min_bm < max_bm) min_bm else 0,
                .metas = metas_copy,
            });
            keep_map = used_zc;
            store.total_bytes += sc_buf.len + wt_buf.len;
            if (su_sv_buf) |b| store.total_bytes += b.len;
            if (bmeta_buf) |b| store.total_bytes += b.len;
        }

        return store;
    }

    pub fn findDense(self: *const Store, module: []const u8, orig_r: usize, orig_c: usize) ?Tfq5Matrix {
        const key = canonicalModule(module);
        const e = self.dense_index.get(key) orelse return null;
        const sh = &self.dense_shards.items[e.shard_idx];
        const m = &sh.metas[e.meta_idx];
        if (m.orig_R != orig_r or m.orig_C != orig_c) return null;

        var mat = Tfq5Matrix{
            .w_u32 = sh.weights_buf.view(@intCast(m.word_off * @sizeOf(u32))),
            .scales_f16 = sh.scales_buf.view(@as(usize, m.sc_off) * @sizeOf(u16)),
            .R = m.R,
            .C = m.C,
            .orig_R = m.orig_R,
            .orig_C = m.orig_C,
            .rate_x2 = m.rate_x2,
            .flags = m.flags,
        };
        if ((m.flags & flag_has_su) != 0 and sh.su_sv_buf != null) {
            mat.su_f16 = sh.su_sv_buf.?.view(@as(usize, m.su_off) * @sizeOf(u16));
        }
        if ((m.flags & flag_has_sv) != 0 and sh.su_sv_buf != null) {
            mat.sv_f16 = sh.su_sv_buf.?.view(@as(usize, m.sv_off) * @sizeOf(u16));
        }
        if ((m.flags & flag_per_rowblk_rate) != 0 and sh.bmeta_buf != null) {
            const rel: usize = @intCast(m.block_meta_off - sh.bmeta_base_file_off);
            const nbr = m.R / 128;
            const offs_delta: usize = @intCast(@as(u64, nbr) + rowblkMetaPadBytes(nbr));
            mat.rowblk_rates_u8 = sh.bmeta_buf.?.view(rel);
            mat.rowblk_word_offs_u64 = sh.bmeta_buf.?.view(rel + offs_delta);
        }
        return mat;
    }

    pub fn getMoeLayer(self: *const Store, layer_idx: u32) ?*const Tfq5MoeLayer {
        return self.moe_layers.getPtr(layer_idx);
    }

    pub fn deinit(self: *Store) void {
        self.dense_index.deinit(self.a);
        for (self.dense_shards.items) |sh| {
            if (sh.bmeta_buf) |b| self.ctx.freeBuffer(b);
            self.ctx.freeBuffer(sh.weights_buf);
            if (sh.su_sv_buf) |b| self.ctx.freeBuffer(b);
            self.ctx.freeBuffer(sh.scales_buf);
            self.a.free(sh.metas);
            if (sh.mapped) |m| os.unmapFile(m);
        }
        self.dense_shards.deinit(self.a);
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| ml.deinit();
        self.moe_layers.deinit(self.a);
        self.tables.deinit();
    }
};

fn appendDenseShard(store: *Store, shard: LoadedDenseShard) !void {
    const si = store.dense_shards.items.len;
    for (shard.metas, 0..) |*m, mi| {
        const key = canonicalModule(m.nameSlice());
        const gop = try store.dense_index.getOrPut(store.a, key);
        if (gop.found_existing) return error.Tfq5DuplicateTensor;
        gop.value_ptr.* = .{ .shard_idx = si, .meta_idx = mi };
    }
    try store.dense_shards.append(store.a, shard);
}

test "failed dense publication leaves current resources locally owned" {
    const t = std.testing;
    var metas = [_]Tfp5TensorMeta{.{ .R = 128, .C = 128, .orig_R = 128, .orig_C = 128, .rate_x2 = 6, .word_count = 1536 }};
    try metas[0].setName("model.layers.0.self_attn.q_proj.weight");
    const shard = LoadedDenseShard{ .scales_buf = undefined, .weights_buf = undefined, .metas = &metas };
    for ([_]usize{ 0, 1 }) |fail_index| {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index });
        var s = Store{ .a = failing.allocator(), .ctx = undefined, .tables = undefined };
        defer s.dense_index.deinit(s.a);
        defer s.dense_shards.deinit(s.a);
        try t.expectError(error.OutOfMemory, appendDenseShard(&s, shard));
        try t.expect(failing.has_induced_failure);
        try t.expectEqual(@as(usize, 0), s.dense_shards.items.len);
    }
    var s = Store{ .a = t.allocator, .ctx = undefined, .tables = undefined };
    defer s.dense_index.deinit(s.a);
    defer s.dense_shards.deinit(s.a);
    try appendDenseShard(&s, shard);
    try t.expectEqual(@as(usize, 1), s.dense_shards.items.len);
    const entry = s.dense_index.get("layers.0.self_attn.q_proj").?;
    try t.expectEqual(@as(usize, 0), entry.shard_idx);
    try t.expectEqual(@as(usize, 0), entry.meta_idx);
    try t.expectError(error.Tfq5DuplicateTensor, appendDenseShard(&s, shard));
    try t.expectEqual(@as(usize, 1), s.dense_shards.items.len);
}
