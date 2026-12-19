//! GLM TFQ5 (`pw_v5_tables.bin` + `moe_L{ll}.tffp5` + optional dense `.tffp5`) CUDA store with TP=1/2/4/8.
const std = @import("std");
const cuda = @import("cuda");

const fmt = cuda.tfq3_format;
const tf5 = fmt.tfq5;
const tp = fmt.tfq_tp;

/// Returns true when `dir` holds `pw_v5_tables.bin` and at least one `.tffp5` dense or MoE shard.
pub fn isTfq5(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (!cuda.tfq5.hasTables(gpa, io, dir)) return false;
    var dh = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer dh.close(io);
    var it = dh.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file and ent.kind != .sym_link) continue;
        if (std.mem.endsWith(u8, ent.name, ".tffp5")) return true;
    }
    return false;
}

/// Device buffers owning `pw_v5_tables.bin`, optional dense `.tffp5` store, and rank-sliced `moe_L*.tffp5` layers.
pub const Store5 = struct {
    dir: []u8,
    tables: cuda.tfq5.UploadedTables,
    dense: ?cuda.tfq5.Tfp5Store = null,
    row_tp_bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    layers: std.ArrayList(cuda.tfq5.OwnedMoeLayer) = .empty,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8) !Store5 {
        const dir_copy = try gpa.dupe(u8, dir);
        errdefer gpa.free(dir_copy);
        var tables = try cuda.tfq5.uploadTables(gpa, io, d, dir);
        errdefer tables.deinit();
        var dense: ?cuda.tfq5.Tfp5Store = null;
        if (cuda.tfq5.hasDense(gpa, io, dir)) {
            dense = try cuda.tfq5.Tfp5Store.loadDir(gpa, io, d, dir);
        }
        return .{ .dir = dir_copy, .tables = tables, .dense = dense };
    }

    pub fn findRowSlice(s: *const Store5, name: []const u8, full_n: usize, k: usize, r_lo: usize, r_hi: usize) !?cuda.tfq5.DenseWeight {
        const d5 = if (s.dense) |*store| store else return null;
        const w = d5.get(name) orelse return null;
        if (w.n != full_n or w.k != k) return error.InvalidTfq5Geometry;
        if (r_lo == 0 and r_hi == full_n) return w;
        return try w.sliceRows(@intCast(r_lo), @intCast(r_hi - r_lo));
    }

    /// Native 128-aligned Row-TP slice `[0..n, c_lo..c_hi)` of a dense `.tffp5` tensor (uniform or mixed).
    pub fn findColSlice(
        s: *Store5,
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        name: []const u8,
        n: usize,
        full_k: usize,
        c_lo: usize,
        c_hi: usize,
    ) !?cuda.tfq5.DenseWeight {
        const d5 = if (s.dense) |*store| store else return null;
        const w = d5.get(name) orelse return null;
        if (w.n != n or w.k != full_k) return error.InvalidTfq5Geometry;
        if (c_lo == 0 and c_hi == full_k) return w;
        const want = fmt.canonicalName(name);
        var dh = try std.Io.Dir.cwd().openDir(io, s.dir, .{ .iterate = true });
        defer dh.close(io);
        var it = dh.iterate();
        while (try it.next(io)) |ent| {
            if (ent.kind != .file) continue;
            if (!std.mem.endsWith(u8, ent.name, ".tffp5") or std.mem.startsWith(u8, ent.name, "moe_L")) continue;
            const path = try std.fs.path.join(gpa, &.{ s.dir, ent.name });
            defer gpa.free(path);
            if (try s.sliceColFromFile(gpa, io, d, path, want, @intCast(c_lo), @intCast(c_hi - c_lo))) |dw| return dw;
        }
        return null;
    }

    fn sliceColFromFile(
        s: *Store5,
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        path: []const u8,
        want: []const u8,
        c_lo: u32,
        c_len: u32,
    ) !?cuda.tfq5.DenseWeight {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer {
            if (comptime @import("builtin").os.tag == .linux) _ = std.os.linux.fadvise(f.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
            f.close(io);
        }
        const stat = try f.stat(io);
        const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        defer map.destroy(io);
        const parsed = try tf5.validateTfp5Shard(map.memory);
        for (parsed.metas) |*m| {
            if (!std.mem.eql(u8, fmt.canonicalName(m.nameSlice()), want)) continue;
            const words = parsed.tensorWords(m);
            const scales = parsed.tensorScales(m);
            const su = parsed.tensorSu(m);
            const sv = parsed.tensorSv(m);
            if (parsed.rowblkMeta(m)) |rm| {
                var sh = try tp.sliceTfq5RowMixed(gpa, words, scales, rm.rates, rm.word_offs, su, sv, m.r, m.c, .{ .start = c_lo, .count = c_len });
                defer sh.deinit(gpa);
                return try s.uploadSliced(gpa, d, sh.words, sh.scales, sh.su, sh.sv, sh.rowblk_rates, sh.rowblk_word_offs, sh.r, sh.c, 0);
            }
            var sh = try tp.sliceTfq5Row(gpa, words, scales, su, sv, m.r, m.c, m.rate_x2, .{ .start = c_lo, .count = c_len });
            defer sh.deinit(gpa);
            return try s.uploadSliced(gpa, d, sh.words, sh.scales, sh.su, sh.sv, null, null, sh.r, sh.c, @intCast(sh.rate_x2));
        }
        return null;
    }

    fn uploadSliced(
        s: *Store5,
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        words: []const u32,
        scales: []const u16,
        su: ?[]const u16,
        sv: ?[]const u16,
        rates: ?[]const u8,
        offs: ?[]const u64,
        r: u32,
        c: u32,
        rate_x2: u8,
    ) !cuda.tfq5.DenseWeight {
        const prev = s.row_tp_bufs.items.len;
        errdefer {
            while (s.row_tp_bufs.items.len > prev) {
                var b = s.row_tp_bufs.pop().?;
                b.free();
            }
        }
        const bw = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words));
        try s.row_tp_bufs.append(gpa, bw);
        const bs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(scales));
        try s.row_tp_bufs.append(gpa, bs);
        var p_su: u64 = 0;
        if (su) |v| {
            const b = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v));
            try s.row_tp_bufs.append(gpa, b);
            p_su = b.ptr;
        }
        var p_sv: u64 = 0;
        if (sv) |v| {
            const b = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v));
            try s.row_tp_bufs.append(gpa, b);
            p_sv = b.ptr;
        }
        var p_r: u64 = 0;
        var p_o: u64 = 0;
        if (rates) |rv| {
            const br = try cuda.DeviceBuffer.fromHost(d, rv);
            try s.row_tp_bufs.append(gpa, br);
            p_r = br.ptr;
            const bo = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(offs.?));
            try s.row_tp_bufs.append(gpa, bo);
            p_o = bo.ptr;
        }
        return .{
            .words = bw.ptr,
            .scales = bs.ptr,
            .lut_fp16 = s.tables.lutFp16Ptr(),
            .lut_e4m3 = s.tables.lutE4m3Ptr(),
            .su = p_su,
            .sv = p_sv,
            .rowblk_rates = p_r,
            .rowblk_word_offs = p_o,
            .n = r,
            .k = c,
            .rate_x2 = rate_x2,
        };
    }

    pub fn loadMoeLayer(
        s: *Store5,
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        dir: []const u8,
        i: u32,
        experts: u32,
        hidden: u32,
        inter: u32,
        world: u32,
        rank: u32,
    ) !cuda.tfq5.MoeLayer {
        var owned = try cuda.tfq5.uploadMoeLayerSlice(gpa, io, d, s.tables, dir, i, experts, hidden, inter, world, rank);
        errdefer owned.deinit();
        try s.layers.append(gpa, owned);
        return owned.layer;
    }

    pub fn deinit(s: *Store5, gpa: std.mem.Allocator) void {
        for (s.layers.items) |*l| l.deinit();
        s.layers.deinit(gpa);
        for (s.row_tp_bufs.items) |*b| b.free();
        s.row_tp_bufs.deinit(gpa);
        if (s.dense) |*d5| d5.deinit();
        s.tables.deinit();
        gpa.free(s.dir);
        s.* = undefined;
    }
};
