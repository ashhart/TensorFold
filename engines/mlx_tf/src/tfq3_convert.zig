//! Built-in Apple Silicon Metal GPU TFQ quantizer (`mlx_tf convert SRC DST --format tfq`).
//!
//! Zero Apple MLX, zero external C++ tools, 100% data-free (zero calibration data):
//!   - Generates (or loads cached) deterministic 16 KiB `pw_v3_tables.bin` (`PWV3`) codebook
//!   - Runs 2D FWHT-128 + 2D-AffineCoset/half4 beam encoding on Metal GPU (`tfq3_encode.metal`)
//!   - Supports 3-bit, 4-bit, 5-bit, and 3.5-bit mixed profile (`--profile 3b|3.5b|4b|5b`)
//!   - Emits 16 KiB-aligned cross-platform `.tffpw` (`TFPN`) shards with pair-contiguous `gate+up` & `k+v`
//!   - Emits lossless BF16 residual `.safetensors` (norms, conv1d, embeddings, non-128-multiple linears)
//!   - Output runs byte-for-byte identically on `mlx_tf` (Metal), `tensorfold-native` (Metal), & CUDA!
pub const std = @import("std");
pub const shaders = @import("shaders");
pub const mtl = @import("metal4.zig");
pub const st = @import("safetensors.zig");
pub const tfq3 = @import("tfq3.zig");
const model_mod = @import("model.zig");

pub const nowMs = model_mod.nowMs;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn mkdir(path: [*:0]const u8, mode: u16) c_int;
extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
pub extern "c" fn close(fd: c_int) c_int;

const O_WRONLY: c_int = 0x0001;
const O_CREAT: c_int = 0x0200;
const O_TRUNC: c_int = 0x0400;

pub const Tfq3ConvertOptions = struct {
    bits: usize = 4, // 3, 4, or 5
    profile: []const u8 = "", // "", "3b", "3.5b", "4b", "5b"
    head_bits: usize = 0, // 0 = auto (max(bits, 4))
    quantize_head: bool = true,
};

pub const Tfq3ConvertStats = struct {
    tensors_tfq3: usize = 0,
    tensors_residual: usize = 0,
    shards_written: usize = 0,
    bytes_in: usize = 0,
    bytes_out: usize = 0,
    mean_snr_db: f64 = 0,
    elapsed_ms: f64 = 0,
};

pub const EncMatParams = extern struct {
    R: u32,
    C: u32,
    b_bits: u32,
    shrink: f32,
    r_off: u32,
    src_dtype: u32,
};

pub const EncStreamParams = extern struct {
    R: u32,
    C: u32,
    b_bits: u32,
    stream_off: u32,
    n_streams: u32,
};

const P2 = struct { x: f32, y: f32 };

inline fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

inline fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn packH2(x: f32, y: f32) u32 {
    return @as(u32, f32ToF16Bits(x)) | (@as(u32, f32ToF16Bits(y)) << 16);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x0040); // NaN: keep sign, set quiet bit
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn invNormCdf(p_in: f64) f64 {
    const p = std.math.clamp(p_in, 1e-12, 1.0 - 1e-12);
    const a = [_]f64{ -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    const b = [_]f64{ -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    const c = [_]f64{ -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    const d = [_]f64{ 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00 };
    if (p < 0.02425) {
        const q = @sqrt(-2.0 * @log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= 0.97575) {
        const q = p - 0.5;
        const r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        const q = @sqrt(-2.0 * @log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
}

/// Deterministic 2D unit-Gaussian Lloyd-Max k-means codebook trainer (zero calibration data).
fn train2D(a: std.mem.Allocator, k_cnt: usize, seed: u64, n_iter: usize) ![]P2 {
    const ns: usize = 65536;
    const data = try a.alloc(P2, ns);
    defer a.free(data);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (data) |*pt| {
        const q1 = @max(1e-12, rand.float(f64));
        const q2 = rand.float(f64);
        const rad = @sqrt(-2.0 * @log(q1));
        const ang = 2.0 * std.math.pi * q2;
        pt.* = .{ .x = @floatCast(rad * @cos(ang)), .y = @floatCast(rad * @sin(ang)) };
    }
    const cen = try a.alloc(P2, k_cnt);
    errdefer a.free(cen);
    const phi2: f64 = 1.3247179572447460;
    const a1: f64 = 1.0 / phi2;
    const a2: f64 = 1.0 / (phi2 * phi2);
    for (0..k_cnt) |i| {
        const q1 = @mod(0.5 + (@as(f64, @floatFromInt(i)) + 0.5) * a1 + 0.031 * @as(f64, @floatFromInt(seed)), 1.0);
        const q2 = @mod(0.5 + (@as(f64, @floatFromInt(i)) + 0.5) * a2 + 0.067 * @as(f64, @floatFromInt(seed)), 1.0);
        cen[i] = .{ .x = @floatCast(invNormCdf(q1)), .y = @floatCast(invNormCdf(q2)) };
    }
    const sx = try a.alloc(f64, k_cnt);
    defer a.free(sx);
    const sy = try a.alloc(f64, k_cnt);
    defer a.free(sy);
    const cnt = try a.alloc(u32, k_cnt);
    defer a.free(cnt);
    for (0..n_iter) |_| {
        @memset(sx, 0);
        @memset(sy, 0);
        @memset(cnt, 0);
        for (data) |pt| {
            var bi: usize = 0;
            var bd: f32 = 1e30;
            for (cen, 0..) |c, k| {
                const dx = pt.x - c.x;
                const dy = pt.y - c.y;
                const dist = dx * dx + dy * dy;
                if (dist < bd) {
                    bd = dist;
                    bi = k;
                }
            }
            sx[bi] += pt.x;
            sy[bi] += pt.y;
            cnt[bi] += 1;
        }
        for (0..k_cnt) |k| {
            if (cnt[k] > 0) {
                cen[k].x = @floatCast(sx[k] / @as(f64, @floatFromInt(cnt[k])));
                cen[k].y = @floatCast(sy[k] / @as(f64, @floatFromInt(cnt[k])));
            }
        }
    }
    return cen;
}

fn fillC64(out: *[64][4]u16, alpha: f32, beta: f32) void {
    for (0..64) |i| {
        const fi: f64 = @as(f64, @floatFromInt(i)) + 0.5;
        const sx: f32 = if ((i & 1) != 0) -1.0 else 1.0;
        const sy: f32 = if ((i & 2) != 0) -1.0 else 1.0;
        const v0: f32 = @floatCast(@mod(fi * 0.6180339887498949, 1.0) * 2.0 - 1.0);
        const v1: f32 = @floatCast(@mod(fi * 0.3819660112501051, 1.0) * 2.0 - 1.0);
        const v2: f32 = @floatCast(@mod(fi * 0.7548776662466927, 1.0) * 2.0 - 1.0);
        const v3: f32 = @floatCast(@mod(fi * 0.5698402909980532, 1.0) * 2.0 - 1.0);
        out[i][0] = f32ToF16Bits(sx * (1.0 + alpha * v0));
        out[i][1] = f32ToF16Bits(sy * (1.0 + alpha * v1));
        out[i][2] = f32ToF16Bits(beta * v2);
        out[i][3] = f32ToF16Bits(beta * v3);
    }
}

pub fn loadOrGenerateTables(a: std.mem.Allocator, out_dir: []const u8) !tfq3.PwV3TablesFile {
    var tbl: tfq3.PwV3TablesFile = std.mem.zeroes(tfq3.PwV3TablesFile);
    // 1. Check cached universal codebook (~/.cache/tensorfold/pw_v3_tables.bin)
    var cache_path_opt: ?[]u8 = null;
    defer if (cache_path_opt) |p| a.free(p);
    if (getenv("HOME")) |home_z| {
        const cp = try std.fmt.allocPrint(a, "{s}/.cache/tensorfold/pw_v3_tables.bin", .{std.mem.span(home_z)});
        cache_path_opt = cp;
        if (st.mapFile(a, cp)) |raw| {
            defer st.unmapFile(raw);
            if (raw.len == @sizeOf(tfq3.PwV3TablesFile)) {
                @memcpy(std.mem.asBytes(&tbl), raw);
                if (tbl.magic == tfq3.magic_pwv3 and tbl.version == tfq3.format_version) {
                    const dst_p = try std.fs.path.join(a, &.{ out_dir, tfq3.tables_filename });
                    defer a.free(dst_p);
                    try writeFileBytes(a, dst_p, std.mem.asBytes(&tbl));
                    return tbl;
                }
            }
        } else |_| {}
    }
    // 2. Generate deterministic 16 KiB PWV3 codebook (synthetic unit Gaussian, zero data)
    tbl = std.mem.zeroes(tfq3.PwV3TablesFile);
    tbl.magic = tfq3.magic_pwv3;
    tbl.version = tfq3.format_version;
    tbl.a3 = 0.22;
    tbl.b3 = 0.38;
    tbl.a4 = 0.18;
    tbl.b4 = 0.30;
    tbl.a5 = 0.10;
    tbl.b5 = 0.18;
    for (0..4) |c| {
        const t3 = try train2D(a, 64, 10 + c, 24);
        defer a.free(t3);
        for (0..64) |i| tbl.lut3[i * 4 + c] = packH2(t3[i].x, t3[i].y);
    }
    for (0..4) |c| {
        const t4 = try train2D(a, 256, 100 + c, 20);
        defer a.free(t4);
        for (0..256) |i| tbl.lut4[i * 4 + c] = packH2(t4[i].x, t4[i].y);
    }
    const t5 = try train2D(a, 1024, 500, 16);
    defer a.free(t5);
    for (0..1024) |i| tbl.lut5[i] = packH2(t5[i].x, t5[i].y);
    fillC64(&tbl.c64_3, tbl.a3, tbl.b3);
    fillC64(&tbl.c64_4, tbl.a4, tbl.b4);
    fillC64(&tbl.c64_5, tbl.a5, tbl.b5);
    if (cache_path_opt) |cp| {
        if (std.fs.path.dirname(cp)) |parent| makeDirP(a, parent) catch {};
        writeFileBytes(a, cp, std.mem.asBytes(&tbl)) catch {};
    }
    const dst_p = try std.fs.path.join(a, &.{ out_dir, tfq3.tables_filename });
    defer a.free(dst_p);
    try writeFileBytes(a, dst_p, std.mem.asBytes(&tbl));
    return tbl;
}

pub fn buildGrid(a: std.mem.Allocator, lut_u32: []const u32, n_sym: usize, c_shift: u5, g_dim: usize, kc: usize) ![]u16 {
    const n_cb = lut_u32.len / n_sym;
    const rmax: f32 = 3.2;
    const grid = try a.alloc(u16, n_cb * g_dim * g_dim * kc);
    errdefer a.free(grid);
    const pts = try a.alloc(P2, lut_u32.len);
    defer a.free(pts);
    for (lut_u32, 0..) |u, i| {
        pts[i] = .{ .x = f16BitsToF32(@intCast(u & 0xFFFF)), .y = f16BitsToF32(@intCast(u >> 16)) };
    }
    const PairDist = struct { d: f32, idx: u16 };
    const dl = try a.alloc(PairDist, n_sym);
    defer a.free(dl);
    for (0..n_cb) |c| {
        for (0..g_dim) |gy| {
            const cy = -rmax + (@as(f32, @floatFromInt(gy)) + 0.5) * (2.0 * rmax / @as(f32, @floatFromInt(g_dim)));
            for (0..g_dim) |gx| {
                const cx = -rmax + (@as(f32, @floatFromInt(gx)) + 0.5) * (2.0 * rmax / @as(f32, @floatFromInt(g_dim)));
                for (0..n_sym) |i| {
                    const idx = (i << c_shift) | c;
                    const dx = pts[idx].x - cx;
                    const dy = pts[idx].y - cy;
                    dl[i] = .{ .d = dx * dx + dy * dy, .idx = @intCast(i) };
                }
                std.mem.sort(PairDist, dl, {}, struct {
                    fn lt(_: void, lhs: PairDist, rhs: PairDist) bool {
                        return lhs.d < rhs.d;
                    }
                }.lt);
                const base = ((c * g_dim + gy) * g_dim + gx) * kc;
                for (0..kc) |k| grid[base + k] = dl[k].idx;
            }
        }
    }
    return grid;
}

fn writeAllFd(fd: c_int, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const chunk = @min(bytes.len - off, 64 * 1024 * 1024);
        const n = write(fd, bytes.ptr + off, chunk);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

pub fn writeFileBytes(a: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);
    const fd = open(zpath.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = close(fd);
    try writeAllFd(fd, bytes);
}

pub fn makeDirP(a: std.mem.Allocator, path: []const u8) !void {
    var cur: std.ArrayList(u8) = .empty;
    defer cur.deinit(a);
    for (path, 0..) |ch, i| {
        try cur.append(a, ch);
        if (ch == '/' and i > 0) {
            try cur.append(a, 0);
            _ = mkdir(@ptrCast(cur.items.ptr), 0o755);
            cur.items.len -= 1;
        }
    }
    try cur.append(a, 0);
    _ = mkdir(@ptrCast(cur.items.ptr), 0o755);
}

pub fn copyFileIfExists(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, fname: []const u8) !void {
    const src_p = try std.fs.path.join(a, &.{ src_dir, fname });
    defer a.free(src_p);
    const raw = st.mapFile(a, src_p) catch return;
    defer st.unmapFile(raw);
    const dst_p = try std.fs.path.join(a, &.{ dst_dir, fname });
    defer a.free(dst_p);
    try writeFileBytes(a, dst_p, raw);
}

pub fn isZeroCenteredQwenNorm(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".input_layernorm.weight") or
        std.mem.endsWith(u8, name, ".post_attention_layernorm.weight") or
        std.mem.endsWith(u8, name, "model.norm.weight") or
        std.mem.endsWith(u8, name, ".q_norm.weight") or
        std.mem.endsWith(u8, name, ".k_norm.weight");
}

pub fn shouldTfq3Quantize(name: []const u8, t: st.Tensor, quantize_head: bool) bool {
    if (t.dtype != .bf16 and t.dtype != .f16 and t.dtype != .f32) return false;
    if (t.rank != 2) return false;
    if (!std.mem.endsWith(u8, name, ".weight")) return false;
    if (std.mem.indexOf(u8, name, "embed_tokens") != null or std.mem.indexOf(u8, name, "embeddings") != null) return false;
    if (!quantize_head and std.mem.endsWith(u8, name, "lm_head.weight")) return false;
    if (std.mem.indexOf(u8, name, "conv1d") != null or std.mem.indexOf(u8, name, "norm") != null) return false;
    if (std.mem.endsWith(u8, name, ".gate.weight")) return false;
    const r = t.shape[0];
    const c = t.shape[1];
    return r > 0 and c > 0 and (r % 128 == 0) and (c % 128 == 0);
}

pub fn readElemF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => f16BitsToF32(t.asSlice(u16)[idx]),
        .f32 => t.asSlice(f32)[idx],
        else => 0.0,
    };
}

pub fn dtypeName(dt: st.DType) []const u8 {
    return switch (dt) {
        .u32 => "U32",
        .bf16 => "BF16",
        .f16 => "F16",
        .f32 => "F32",
        .other => "U8",
    };
}

pub const ResidualOut = struct {
    name: []const u8,
    dtype_str: []const u8,
    shape: [6]usize = @splat(0),
    rank: usize = 0,
    data: []u8,
};

/// Appends `s` as one quoted JSON string: quotes, backslashes and control bytes in a tensor name are escaped.
fn appendJsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var w: std.Io.Writer.Allocating = .init(a);
    defer w.deinit();
    std.json.Stringify.encodeJsonString(s, .{}, &w.writer) catch return error.OutOfMemory;
    try out.appendSlice(a, w.written());
}

pub fn writeSafetensors(a: std.mem.Allocator, path: []const u8, tensors: []const ResidualOut) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, "{\"__metadata__\":{\"format\":\"mlx_tf_tfq3\"}");
    var offset: usize = 0;
    for (tensors) |ot| {
        const end_off = offset + ot.data.len;
        try hdr.append(a, ',');
        try appendJsonString(a, &hdr, ot.name);
        const pre = try std.fmt.allocPrint(a, ":{{\"dtype\":\"{s}\",\"shape\":[", .{ot.dtype_str});
        defer a.free(pre);
        try hdr.appendSlice(a, pre);
        for (0..ot.rank) |di| {
            if (di > 0) try hdr.append(a, ',');
            const ds = try std.fmt.allocPrint(a, "{d}", .{ot.shape[di]});
            defer a.free(ds);
            try hdr.appendSlice(a, ds);
        }
        const post = try std.fmt.allocPrint(a, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end_off });
        defer a.free(post);
        try hdr.appendSlice(a, post);
        offset = end_off;
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);
    const fd = open(zpath.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = close(fd);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(hdr.items.len), .little);
    try writeAllFd(fd, &len_le);
    try writeAllFd(fd, hdr.items);
    for (tensors) |ot| {
        if (ot.data.len > 0) try writeAllFd(fd, ot.data);
    }
}

pub fn writeTfpnShard(
    a: std.mem.Allocator,
    path: []const u8,
    metas: []const tfq3.TfpnTensorMeta,
    scales: []const u16,
    weights: []const u32,
) !usize {
    const off_meta: usize = @sizeOf(tfq3.TfpnHeader);
    const meta_bytes = metas.len * @sizeOf(tfq3.TfpnTensorMeta);
    const off_scales: usize = tfq3.align16K(off_meta + meta_bytes);
    const sc_bytes = scales.len * 2;
    const off_weights: usize = tfq3.align16K(off_scales + @max(sc_bytes, tfq3.page_size));
    const wt_bytes = weights.len * 4;
    const end_pos = off_weights + @max(wt_bytes, tfq3.page_size);
    const file_len = tfq3.align16K(end_pos);
    const hdr = tfq3.TfpnHeader{
        .magic = tfq3.magic_tfpn,
        .version = tfq3.format_version,
        .num_tensors = @intCast(metas.len),
        .pad0 = 0,
        .off_meta = @intCast(off_meta),
        .off_scales = @intCast(off_scales),
        .off_weights = @intCast(off_weights),
        .total_scale_halfs = @intCast(scales.len),
        .total_weight_words = @intCast(weights.len),
        .pad1 = 0,
    };
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);
    const fd = open(zpath.ptr, O_WRONLY | O_CREAT | O_TRUNC, @as(c_int, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = close(fd);
    var zeros: [tfq3.page_size]u8 = @splat(0);
    try writeAllFd(fd, std.mem.asBytes(&hdr));
    try writeAllFd(fd, std.mem.sliceAsBytes(metas));
    var cur = off_meta + meta_bytes;
    while (cur < off_scales) {
        const step = @min(off_scales - cur, zeros.len);
        try writeAllFd(fd, zeros[0..step]);
        cur += step;
    }
    if (sc_bytes > 0) try writeAllFd(fd, std.mem.sliceAsBytes(scales));
    cur = off_scales + sc_bytes;
    while (cur < off_weights) {
        const step = @min(off_weights - cur, zeros.len);
        try writeAllFd(fd, zeros[0..step]);
        cur += step;
    }
    if (wt_bytes > 0) try writeAllFd(fd, std.mem.sliceAsBytes(weights));
    cur = off_weights + wt_bytes;
    while (cur < file_len) {
        const step = @min(file_len - cur, zeros.len);
        try writeAllFd(fd, zeros[0..step]);
        cur += step;
    }
    return file_len;
}

pub const EncodeTask = struct {
    raw_key: []const u8,
    canon_name: []const u8,
    t: st.Tensor,
    bits: u32,
};

pub fn pickBits(canon: []const u8, opts: Tfq3ConvertOptions) u32 {
    if (std.mem.eql(u8, canon, "lm_head")) {
        const hb = if (opts.head_bits != 0) opts.head_bits else @max(opts.bits, 4);
        return @intCast(hb);
    }
    if (std.mem.eql(u8, opts.profile, "3b")) return 3;
    if (std.mem.eql(u8, opts.profile, "4b")) return 4;
    if (std.mem.eql(u8, opts.profile, "5b")) return 5;
    if (std.mem.eql(u8, opts.profile, "3.5b")) {
        if (std.mem.indexOf(u8, canon, ".mlp.") != null) return 3;
        return 4;
    }
    return @intCast(opts.bits);
}

/// Pair-friendly sort: keeps `k_proj` right before `v_proj` and `gate_proj` right before `up_proj`!
pub fn taskOrderKey(name: []const u8) u8 {
    if (std.mem.endsWith(u8, name, ".gate_proj")) return 10;
    if (std.mem.endsWith(u8, name, ".up_proj")) return 11;
    if (std.mem.endsWith(u8, name, ".down_proj")) return 12;
    if (std.mem.endsWith(u8, name, ".q_proj")) return 20;
    if (std.mem.endsWith(u8, name, ".k_proj")) return 21;
    if (std.mem.endsWith(u8, name, ".v_proj")) return 22;
    if (std.mem.endsWith(u8, name, ".o_proj")) return 23;
    return 50;
}

pub fn layerPrefixOf(name: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, name, '.')) |dot| return name[0..dot];
    return name;
}

pub const convertModelTfq3 = @import("tfq3_convert_model.zig").convertModelTfq3;
test {
    _ = @import("tfq3_convert_model.zig");
}

fn trainWithAllocationFailures(a: std.mem.Allocator, iterations: usize) !void {
    const centroids = try train2D(a, 4, 17, iterations);
    defer a.free(centroids);
    try std.testing.expectEqual(@as(usize, 4), centroids.len);
    for (centroids) |point| {
        try std.testing.expect(std.math.isFinite(point.x));
        try std.testing.expect(std.math.isFinite(point.y));
    }
}

test "TFQ codebook training releases centroids on every allocation failure" {
    for ([_]usize{ 0, 1 }) |iterations| {
        try std.testing.checkAllAllocationFailures(std.testing.allocator, trainWithAllocationFailures, .{iterations});
    }
}

fn buildGridWithAllocationFailures(a: std.mem.Allocator) !void {
    const lut = [_]u32{ packH2(2, 2), packH2(-2, -2), packH2(2, -2), packH2(-2, 2) };
    const grid = try buildGrid(a, &lut, 4, 0, 2, 1);
    defer a.free(grid);
    try std.testing.expectEqualSlices(u16, &.{ 1, 2, 3, 0 }, grid);
}

test "TFQ codebook training grid releases its table on every allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, buildGridWithAllocationFailures, .{});
}

test "TFQ codebook training residual header keeps every tensor name one exact key" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const names = [_][]const u8{
        "model.norm.weight",
        "q\"k\\v\tw\n",
        "x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"y",
    };
    var data: [names.len][4]u8 = undefined;
    var outs: [names.len]ResidualOut = undefined;
    for (names, 0..) |n, i| {
        data[i] = @splat(@intCast(i + 1));
        outs[i] = .{ .name = n, .dtype_str = "BF16", .rank = 1, .data = &data[i] };
        outs[i].shape[0] = 2;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "r.safetensors", .data = "" }); // macOS open flags: no create on Linux
    const path = try tmp.dir.realPathFileAlloc(io, "r.safetensors", a);
    defer a.free(path);
    try writeSafetensors(a, path, outs[0..1]);
    const want = "{\"__metadata__\":{\"format\":\"mlx_tf_tfq3\"},\"model.norm.weight\":" ++
        "{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}} ";
    const plain = try tmp.dir.readFileAlloc(io, "r.safetensors", a, .unlimited);
    defer a.free(plain);
    try std.testing.expectEqualStrings(want, plain[8..][0..@intCast(std.mem.readInt(u64, plain[0..8], .little))]);
    try writeSafetensors(a, path, &outs);
    const file = try tmp.dir.readFileAlloc(io, "r.safetensors", a, .unlimited);
    defer a.free(file);
    const hlen: usize = @intCast(std.mem.readInt(u64, file[0..8], .little));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, file[8..][0..hlen], .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, names.len + 1), parsed.value.object.count());
    for (names, 0..) |n, i| {
        const offs = parsed.value.object.get(n).?.object.get("data_offsets").?.array.items;
        const lo: usize = @intCast(offs[0].integer);
        try std.testing.expectEqualSlices(u8, &data[i], file[8 + hlen ..][lo..@intCast(offs[1].integer)]);
    }
}

test "TFQ codebook training residual BF16 keeps NaN a NaN with its sign" {
    for ([_]u32{ 0x7f800001, 0xff800001, 0x7fc00000, 0xffc00000, 0x7fffffff, 0xffffffff }) |bits| {
        const got = f32ToBf16(@bitCast(bits));
        try std.testing.expectEqual(@as(u16, @truncate(bits >> 16)) & 0xff80, got & 0xff80);
        try std.testing.expect(got & 0x007f != 0);
    }
    const ins = [_]u32{ 0, 0x80000000, 0x3f800000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x3f808000, 0x3f818000 };
    const outs = [_]u16{ 0, 0x8000, 0x3f80, 0x7f80, 0x7f80, 0xff80, 0x3f80, 0x3f82 };
    for (ins, outs) |in, out| try std.testing.expectEqual(out, f32ToBf16(@bitCast(in)));
}
