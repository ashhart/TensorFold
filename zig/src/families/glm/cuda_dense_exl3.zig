//! GLM-5.3-Flash dense projections from an external EXL3 pack (TF_GLM_DENSE_EXL3) with strips layout and fused prefill.

const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const environment = @import("sys").environment;
const cuda_pdl = @import("cuda_pdl.zig");
const ops = @import("cuda_dense_exl3_ops.zig");
const projection = @import("cuda_proj.zig");
const st = core.safetensors;

pub const env_name = "TF_GLM_DENSE_EXL3";
const mcg_magic: u32 = 0xCBAC1FED;
const mul1_magic: u32 = 0x83DCD12D;

/// Rows processed per block in exl3.Linear.matmul (decode and fallback path).
pub const block_rows: usize = 128;
/// Rows rotated and launched per chunk on the fused pfdense prefill path (main / side).
pub const prefill_rows_main: usize = 2048;
pub const prefill_rows_side: usize = 1024;
/// Default minimum row count routed to fused pfdense (above max decode/verify batch of 4*8=32).
pub const default_pfd_min_rows: usize = 65;

/// Trimmed env value of TF_GLM_DENSE_EXL3, or null when unset or blank.
pub fn envValue() ?[]const u8 {
    return environment.path("TF_GLM_DENSE_EXL3", environment.rawText("TF_GLM_DENSE_EXL3")) catch null;
}

pub fn isEnabled() bool {
    return envValue() != null;
}

fn readPfdMinRows() !usize {
    return environment.read(usize, "TF_GLM_DENSE_EXL3_PFD_MIN", default_pfd_min_rows);
}

/// 32-bit hash of the trimmed TF_GLM_DENSE_EXL3 path list (0 when unset): TP ranks compare paths, not file bytes.
pub fn fingerprintOf(value: ?[]const u8) u32 {
    const v = value orelse return 0;
    const trimmed = std.mem.trim(u8, v, " \t\r\n");
    if (trimmed.len == 0) return 0;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(trimmed, &digest, .{});
    const h = std.mem.readInt(u32, digest[0..4], .little);
    return if (h == 0) 1 else h;
}

/// One or more mapped safetensors files holding EXL3 dense projections (a later file wins duplicate names).
pub const Pack = struct {
    gpa: std.mem.Allocator,
    files: []st.File,

    pub fn openFromEnv(gpa: std.mem.Allocator, io: std.Io, is_exl3: bool) !?Pack {
        const val = try environment.path("TF_GLM_DENSE_EXL3", environment.rawText("TF_GLM_DENSE_EXL3")) orelse return null;
        if (!is_exl3) {
            std.log.warn("glm: TF_GLM_DENSE_EXL3 is set but checkpoint is not EXL3; ignoring dense pack", .{});
            return null;
        }
        return try openPaths(gpa, io, val);
    }

    pub fn openPaths(gpa: std.mem.Allocator, io: std.Io, colon_paths: []const u8) !?Pack {
        var list: std.ArrayList(st.File) = .empty;
        errdefer {
            for (list.items) |*f| f.close(io);
            list.deinit(gpa);
        }
        var it = std.mem.splitScalar(u8, colon_paths, ':');
        while (it.next()) |raw_path| {
            const p = std.mem.trim(u8, raw_path, " \t\r\n");
            if (p.len == 0) continue;
            try list.ensureUnusedCapacity(gpa, 1); // room first: a file opened after this always has an owner
            list.appendAssumeCapacity(try st.File.open(gpa, io, p));
        }
        if (list.items.len == 0) return null;
        return .{ .gpa = gpa, .files = try list.toOwnedSlice(gpa) };
    }

    pub fn deinit(p: *Pack, io: std.Io) void {
        for (p.files) |*f| f.closeCopied(io);
        p.gpa.free(p.files);
        p.* = undefined;
    }

    pub fn get(p: *const Pack, key: []const u8) ?st.Tensor {
        var i = p.files.len;
        while (i > 0) {
            i -= 1;
            if (p.files[i].get(key)) |t| return t;
        }
        return null;
    }

    pub fn has(p: *const Pack, module: []const u8) bool {
        var buf: [256]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}.trellis", .{module}) catch return false;
        return p.get(key) != null;
    }
};

/// One cut of a stored [N, K] projection's EXL3 trellis [K/16, N/16, 16 * bits].
pub const Cut = struct {
    rows: ?[2]usize = null, // output rows [lo, hi) -> slices trellis dim 1 & svh
    cols: ?[2]usize = null, // input cols [lo, hi) -> slices trellis dim 0 & suh
};

/// Intercept `formats.cut` when every requested module lives in `L.dense_pack`.
pub fn tryCut(L: anytype, mods: []const []const u8, parts: anytype, comptime name: []const u8, args: anytype) !?projection.Proj {
    if (comptime !@hasField(@TypeOf(L.*), "dense_pack")) return null;
    const pack = L.dense_pack orelse return null;
    if (mods.len != 1 and mods.len != 2) return null;
    for (mods) |m| if (!pack.has(m)) return null;
    if (mods.len == 1) {
        return .{ .exl3 = try loadLinear(pack, L, mods[0], .{ .rows = parts[0].rows, .cols = parts[0].cols }, name, args) };
    }
    const a = try loadLinear(pack, L, mods[0], .{ .rows = parts[0].rows, .cols = parts[0].cols }, name ++ ".0", args);
    const b = try loadLinear(pack, L, mods[1], .{ .rows = parts[1].rows, .cols = parts[1].cols }, name ++ ".1", args);
    return .{ .exl3_pair = .{ a, b } };
}

/// Load `module` from `pack`, cut for this TP rank, repack to 128-col strips, upload via `L.put`, and reserve scratch.
pub fn loadLinear(
    pack: *const Pack,
    L: anytype,
    module: []const u8,
    cut: Cut,
    comptime upload_name: []const u8,
    args: anytype,
) !cuda.exl3.Weight {
    var kb: [256]u8 = undefined;
    const tr = pack.get(try std.fmt.bufPrint(&kb, "{s}.trellis", .{module})) orelse return error.MissingExl3Dense;
    const suh = pack.get(try std.fmt.bufPrint(&kb, "{s}.suh", .{module})) orelse return error.MissingExl3Dense;
    const svh = pack.get(try std.fmt.bufPrint(&kb, "{s}.svh", .{module})) orelse return error.MissingExl3Dense;

    if (tr.dtype != .i16 or tr.rank != 3 or tr.dim(2) % 8 != 0) return error.UnreadableExl3;
    const full_k = tr.dim(0) * 16;
    const full_n = tr.dim(1) * 16;
    const halves: u32 = @intCast(tr.dim(2) / 8);
    if (halves < 2 or halves > 16) return error.UnreadableExl3;
    if (!suh.is(.f16, &.{full_k}) or !svh.is(.f16, &.{full_n})) return error.UnreadableExl3;

    const cb: cuda.exl3.Codebook = blk: {
        if (pack.get(try std.fmt.bufPrint(&kb, "{s}.mul1", .{module}))) |m| {
            if (m.dtype != .i32 or m.bytes.len != 4 or std.mem.readInt(u32, m.bytes[0..4], .little) != mul1_magic) return error.UnreadableExl3;
            break :blk .mul1;
        }
        if (pack.get(try std.fmt.bufPrint(&kb, "{s}.mcg", .{module}))) |m| {
            if (m.dtype != .i32 or m.bytes.len != 4 or std.mem.readInt(u32, m.bytes[0..4], .little) != mcg_magic) return error.UnreadableExl3;
            break :blk .mcg;
        }
        break :blk .inst3;
    };
    if (cuda.exl3.variantIndex(halves, cb, 4) == null) return error.UnreadableExl3;

    const r_lo: usize = if (cut.rows) |r| r[0] else 0;
    const r_hi: usize = if (cut.rows) |r| r[1] else full_n;
    const c_lo: usize = if (cut.cols) |c| c[0] else 0;
    const c_hi: usize = if (cut.cols) |c| c[1] else full_k;
    if (r_lo > r_hi or r_hi > full_n or c_lo > c_hi or c_hi > full_k) return error.BadSplit;
    const n = r_hi - r_lo;
    const k = c_hi - c_lo;
    if (n == 0 or k == 0 or r_lo % 128 != 0 or n % 128 != 0 or c_lo % 128 != 0 or k % 128 != 0) return error.BadSplit;

    const tile_bytes: usize = @as(usize, halves) * 16;
    const block_bytes: usize = 8 * tile_bytes;
    const full_nt = full_n / 16;
    const row_bytes = full_nt * tile_bytes;
    const kt0 = c_lo / 16;
    const kt1 = c_hi / 16;
    const nb0 = r_lo / 128;
    const nb = n / 128;

    // Repack this rank's slice into contiguous strips [n/128, k/16, 8, 4*halves] for coalesced K streaming.
    try L.host.ensureUnusedCapacity(L.gpa, nb * (kt1 - kt0) * block_bytes);
    for (0..nb) |b| {
        const col_byte_off = (nb0 + b) * block_bytes;
        for (kt0..kt1) |kt| {
            L.host.appendSliceAssumeCapacity(tr.bytes[kt * row_bytes + col_byte_off ..][0..block_bytes]);
        }
    }
    const trellis_ptr = try L.put(upload_name ++ ".trellis", args);

    try L.host.appendSlice(L.gpa, suh.bytes[c_lo * 2 .. c_hi * 2]);
    const suh_ptr = try L.put(upload_name ++ ".suh", args);

    try L.host.appendSlice(L.gpa, svh.bytes[r_lo * 2 .. r_hi * 2]);
    const svh_ptr = try L.put(upload_name ++ ".svh", args);

    const st_str = cuda.exl3.strides(k, n, halves, true);
    const w: cuda.exl3.Weight = .{
        .trellis = trellis_ptr,
        .suh = suh_ptr,
        .svh = svh_ptr,
        .k = @intCast(k),
        .n = @intCast(n),
        .halves = halves,
        .codebook = cb,
        .stride_k = st_str.k,
        .stride_nb = st_str.nb,
    };
    if (L.tools.exl3_dense) |runner| try runner.reserve(L.stream, w);
    L.dense_exl3_loaded += 1;
    return w;
}

/// EXL3 dense matmul runner with pre-reserved scratch (zero allocations during serving or graph capture).
pub const Runner = struct {
    d: *const cuda.Driver,
    lin: cuda.exl3.Linear,
    group5: ops.Group5 = .{},
    pfd: ops.Pfd = .{},
    pfd_min_rows: usize = default_pfd_min_rows,
    max_xh_rows: usize = prefill_rows_main,
    xh: ?cuda.DeviceBuffer = null, // fp16 [max_xh_rows, max_k]
    z: ?cuda.DeviceBuffer = null, // fp32 split-K partials [sk, block_rows, n]
    counters: ?cuda.DeviceBuffer = null, // zeroed once; each block's last program resets its own
    out_tmp: ?cuda.DeviceBuffer = null, // contiguous staging for strided multi-row decode outputs

    pub fn load(d: *const cuda.Driver) !Runner {
        var lin = try cuda.exl3.Linear.load(d);
        errdefer lin.unload();
        const group5 = try ops.Group5.resolve(lin.mod);
        const pfd = try ops.Pfd.load(d);
        return .{
            .d = d,
            .lin = lin,
            .group5 = group5,
            .pfd = pfd,
            .pfd_min_rows = try readPfdMinRows(),
            .max_xh_rows = prefill_rows_main,
        };
    }

    pub fn unload(r: *Runner) void {
        r.freeScratch();
        r.pfd.unload();
        r.lin.unload();
    }

    pub fn freeScratch(r: *Runner) void {
        inline for (.{ &r.out_tmp, &r.xh, &r.z, &r.counters }) |slot| {
            if (slot.*) |*b| b.free();
            slot.* = null;
        }
    }

    /// Borrow kernel handles onto a side stream with private device scratch (for cuda_shared_side).
    pub fn cloneForSide(parent: *const Runner, d: *const cuda.Driver, s: cuda.Stream) !Runner {
        var child: Runner = .{
            .d = d,
            .lin = parent.lin,
            .group5 = parent.group5,
            .pfd = parent.pfd,
            .pfd_min_rows = parent.pfd_min_rows,
            .max_xh_rows = prefill_rows_side,
        };
        errdefer child.freeScratch();
        // Pre-reserve for GLM shared experts (4096 -> 1024/2048 and 1024/2048 -> 4096).
        const probe_a: cuda.exl3.Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .k = 4096, .n = 2048, .halves = 12, .codebook = .mul1, .stride_k = 0, .stride_nb = 0 };
        const probe_b: cuda.exl3.Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .k = 2048, .n = 4096, .halves = 12, .codebook = .mul1, .stride_k = 0, .stride_nb = 0 };
        try child.reserve(s, probe_a);
        try child.reserve(s, probe_b);
        return child;
    }

    fn grow(r: *Runner, slot: *?cuda.DeviceBuffer, bytes: usize) !u64 {
        if (slot.*) |b| if (b.len >= bytes) return b.ptr;
        const nb = try cuda.DeviceBuffer.alloc(r.d, bytes);
        if (slot.*) |*old| old.free();
        slot.* = nb;
        return nb.ptr;
    }

    /// Pre-allocate scratch for `w` so inference and graph capture never call cuMemAlloc.
    pub fn reserve(r: *Runner, s: cuda.Stream, w: cuda.exl3.Weight) !void {
        const xh_rows = if (r.pfd.loaded) r.max_xh_rows else block_rows;
        _ = try r.grow(&r.xh, @max(xh_rows, 3 * 16) * @as(usize, w.k) * 2);
        const zb = @max(cuda.exl3.Linear.zBytes(w, block_rows), 3 * cuda.exl3.Linear.zBytes(w, 16));
        if (zb > 0) _ = try r.grow(&r.z, zb);
        const cb = 3 * cuda.exl3.Linear.counterBytes(w);
        if (r.counters == null or r.counters.?.len < cb) {
            _ = try r.grow(&r.counters, cb);
            try r.counters.?.fill8(0, s.handle);
        }
        // Staging for non-contiguous multi-row decode outputs (skip lm_head which is always contiguous).
        if (w.n <= 16384) {
            _ = try r.grow(&r.out_tmp, block_rows * @as(usize, w.n) * 4);
        }
    }

    /// Compute y [rows, w.n] (stride `out_stride`, bf16 or fp32) = x [rows, w.k] (bf16) * w.
    pub fn matmul(
        r: *const Runner,
        stream: cuda.Stream,
        w: cuda.exl3.Weight,
        x: u64,
        x_stride: usize,
        out: u64,
        out_stride: usize,
        rows: usize,
        wide: bool,
        copy_rows: ?cuda.Function,
    ) !void {
        if (rows == 0) return;
        if (x_stride != w.k) return error.ShapeMismatch;

        // Prefill fast path: fused Tensor Core pfdense (cp.async pipelined, direct strided output).
        if (r.pfd.loaded and rows >= r.pfd_min_rows and w.codebook == .mul1 and out_stride >= w.n and out_stride % 2 == 0) {
            if (ops.Pfd.widthIndex(w.halves)) |ki| {
                if (r.pfd.fns[ki][0] != null) {
                    const xh_buf = r.xh orelse return error.Exl3Scratch;
                    return r.pfd.run(&r.lin, xh_buf, r.max_xh_rows, stream, w, ki, x, out, out_stride, rows, wide);
                }
            }
        }

        const xh_buf = r.xh orelse return error.Exl3Scratch;
        const counters_buf = r.counters orelse return error.Exl3Scratch;
        const p = cuda.exl3.planOf(w);
        const z_ptr: u64 = if (p.sk > 1) (r.z orelse return error.Exl3Scratch).ptr else 0;
        const yd: cuda.exl3.DType = if (wide) .f32 else .bf16;
        const elem: usize = if (wide) 4 else 2;
        const contiguous = (out_stride == w.n or rows == 1);

        if (contiguous) {
            var at: usize = 0;
            while (at < rows) : (at += block_rows) {
                const m = @min(rows - at, block_rows);
                if (xh_buf.len < m * @as(usize, w.k) * 2) return error.Exl3Scratch;
                try r.lin.matmul(stream, w, x + @as(u64, at) * w.k * 2, .bf16, m, out + @as(u64, at) * w.n * elem, yd, xh_buf.ptr, z_ptr, counters_buf.ptr);
            }
            return;
        }

        const f = copy_rows orelse return error.FormatNotLoaded;
        const tmp_buf = r.out_tmp orelse return error.Exl3Scratch;
        const row_bytes = @as(usize, w.n) * elem;
        var at: usize = 0;
        while (at < rows) : (at += block_rows) {
            const m = @min(rows - at, block_rows);
            if (xh_buf.len < m * @as(usize, w.k) * 2 or tmp_buf.len < m * row_bytes) return error.Exl3Scratch;
            try r.lin.matmul(stream, w, x + @as(u64, at) * w.k * 2, .bf16, m, tmp_buf.ptr, yd, xh_buf.ptr, z_ptr, counters_buf.ptr);
            var a: cuda.Args = .{};
            a.add(tmp_buf.ptr);
            a.add(@as(c_longlong, @intCast(row_bytes)));
            a.add(out + @as(u64, at) * out_stride * elem);
            a.add(@as(c_longlong, @intCast(out_stride * elem)));
            a.add(@as(c_int, @intCast(m)));
            a.add(@as(c_int, @intCast(row_bytes)));
            try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast((m * row_bytes + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }
    }

    /// Grouped decode for 2..5 same-width mul1 projections sharing `x`; falls back to `matmul` for prefill.
    pub fn matmulGroup(
        r: *const Runner,
        stream: cuda.Stream,
        ws: []const cuda.exl3.Weight,
        x: u64,
        x_stride: usize,
        out: u64,
        col_offsets: []const usize,
        out_stride: usize,
        rows: usize,
        wide: bool,
        copy_rows: ?cuda.Function,
    ) !void {
        if (rows == 0) return;
        if (try r.group5.tryRun(r.lin.pdl, r.xh, r.z, r.counters, r.out_tmp, stream, ws, x, x_stride, out, col_offsets, out_stride, rows, wide, copy_rows)) {
            return;
        }
        const elem: usize = if (wide) 4 else 2;
        for (ws, col_offsets) |w, off| {
            try r.matmul(stream, w, x, x_stride, out + @as(u64, off) * elem, out_stride, rows, wide, copy_rows);
        }
    }
};

test "fingerprintOf is zero when unset or blank and stable non-zero when set" {
    try std.testing.expectEqual(@as(u32, 0), fingerprintOf(null));
    try std.testing.expectEqual(@as(u32, 0), fingerprintOf(""));
    try std.testing.expectEqual(@as(u32, 0), fingerprintOf("   "));
    const a = fingerprintOf("/a.safetensors:/b.safetensors");
    const b = fingerprintOf(" /a.safetensors:/b.safetensors ");
    const c = fingerprintOf("/a.safetensors");
    try std.testing.expect(a != 0);
    try std.testing.expectEqual(a, b);
    try std.testing.expect(a != c);
}

test {
    _ = @import("cuda_dense_exl3_test.zig");
}
