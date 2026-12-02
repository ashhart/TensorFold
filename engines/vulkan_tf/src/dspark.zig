// Bare-metal Vulkan DSpark speculative drafter engine for Inkling 2 Mini.
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("gpu.zig");
const paged_kv = @import("paged_kv.zig");
const os = @import("os.zig");
const st = @import("safetensors.zig");
const gguf = @import("gguf.zig");
const pack_cache = @import("pack_cache.zig");
const kpack = @import("kernels_pack.zig");
const kops = @import("kernels_ops.zig");
const kdsp = @import("kernels_dspark.zig");

const is_windows = builtin.os.tag == .windows;

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kdsp.ceilDiv;

pub const NUM_LAYERS: usize = 3;
pub const HIDDEN_SIZE: u32 = kdsp.HIDDEN_SIZE;
pub const Q_DIM: u32 = kdsp.Q_DIM;
pub const KV_DIM: u32 = kdsp.KV_DIM;
pub const HEAD_DIM: u32 = kdsp.HEAD_DIM;
pub const INTER_SIZE: u32 = kdsp.INTER_SIZE;
pub const BLOCK_ROWS: u32 = kdsp.BLOCK_ROWS;
pub const RANK: u32 = kdsp.RANK;
pub const RNN_WIDTH: u32 = kdsp.RNN_WIDTH;
pub const SWA_WINDOW: u32 = kdsp.SWA_WINDOW;
pub const UNPADDED_VOCAB: u32 = kdsp.UNPADDED_VOCAB;
pub const VOCAB_PADDED: u32 = kdsp.VOCAB_PADDED;
pub const MAX_DRAFT_DEPTH: u32 = kdsp.MAX_DRAFT_DEPTH;
pub const MIN_DRAFT_VOCAB: u32 = 1024;
pub const HOT_VOCAB_MAX: u32 = 65536;
pub const DEFAULT_HOT_VOCAB: u32 = 32768;
pub const HOT_RANK_NONE: u32 = 0xFFFFFFFF;
pub const ABSORB_CHUNK: u32 = 128;

pub const FORMAT_F16: u32 = 16;
pub const FORMAT_F32: u32 = 32;
pub const FORMAT_U32: u32 = 33;
pub const CACHE_VERSION: []const u8 = "inkling2_dspark_v3";

pub const VocabMode = union(enum) {
    full: void,
    hot: u32,
    prefix: u32,
};

const MAX_THREADS: usize = 16;
const FOLD_BATCH_BYTES: usize = 32 * 1024 * 1024;
const SPLITK_BUF_BYTES: usize = 2 * 1024 * 1024;

const X_F16_COLS: u32 = @max(@max(HIDDEN_SIZE, Q_DIM), INTER_SIZE);
pub const X_F16_BYTES: usize = @as(usize, BLOCK_ROWS) * @as(usize, X_F16_COLS) * 2;
pub const ABS_X_F16_BYTES: usize = 4 * @as(usize, ABSORB_CHUNK) * @as(usize, HIDDEN_SIZE) * 2;
pub const STATS_BUF_BYTES: usize = @as(usize, kdsp.LOGITS_STAGE0_GROUPS) * @as(usize, kdsp.GROUP_STAT_BYTES);

const ScratchLayout = struct {
    abs_fused: usize,
    abs_x_f16: usize,
    abs_k_raw: usize,
    abs_v_raw: usize,
    newest_f: usize,
    anchor: usize,
    x: usize,
    resid: usize,
    next_resid: usize,
    x_norm: usize,
    y: usize,
    x_f16: usize,
    q_raw: usize,
    k_raw: usize,
    v_raw: usize,
    q_f16: usize,
    k_f16: usize,
    v_f16: usize,
    attn_out: usize,
    gate: usize,
    up: usize,
    act: usize,
    splitk: usize,
    base: usize,
    kappa: usize,
    lambda: usize,
    stats: usize,
    total_bytes: usize,
};

fn computeScratchLayout() ScratchLayout {
    var sc_off: usize = 0;
    const bump = struct {
        fn alloc(off: *usize, n_bytes: usize) usize {
            const start = off.*;
            off.* += align256(n_bytes);
            return start;
        }
    }.alloc;

    const abs_fused = bump(&sc_off, 4 * @as(usize, ABSORB_CHUNK) * HIDDEN_SIZE * 4);
    const abs_x_f16 = bump(&sc_off, ABS_X_F16_BYTES);
    const abs_k_raw = bump(&sc_off, 3 * @as(usize, ABSORB_CHUNK) * KV_DIM * 4);
    const abs_v_raw = bump(&sc_off, 3 * @as(usize, ABSORB_CHUNK) * KV_DIM * 4);
    const newest_f = bump(&sc_off, @as(usize, HIDDEN_SIZE) * 4);
    const anchor = bump(&sc_off, @as(usize, HIDDEN_SIZE) * 4);
    const x = bump(&sc_off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const resid = bump(&sc_off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const next_resid = bump(&sc_off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const x_norm = bump(&sc_off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const y = bump(&sc_off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const x_f16 = bump(&sc_off, X_F16_BYTES);
    const q_raw = bump(&sc_off, @as(usize, BLOCK_ROWS) * Q_DIM * 4);
    const k_raw = bump(&sc_off, @as(usize, BLOCK_ROWS) * KV_DIM * 4);
    const v_raw = bump(&sc_off, @as(usize, BLOCK_ROWS) * KV_DIM * 4);
    const q_f16 = bump(&sc_off, @as(usize, BLOCK_ROWS) * Q_DIM * 2);
    const k_f16 = bump(&sc_off, @as(usize, BLOCK_ROWS) * KV_DIM * 2);
    const v_f16 = bump(&sc_off, @as(usize, BLOCK_ROWS) * KV_DIM * 2);
    const attn_out = bump(&sc_off, @as(usize, BLOCK_ROWS) * Q_DIM * 4);
    const gate = bump(&sc_off, @as(usize, BLOCK_ROWS) * INTER_SIZE * 4);
    const up = bump(&sc_off, @as(usize, BLOCK_ROWS) * INTER_SIZE * 4);
    const act = bump(&sc_off, @as(usize, BLOCK_ROWS) * INTER_SIZE * 4);
    const splitk = bump(&sc_off, SPLITK_BUF_BYTES);
    const base = bump(&sc_off, @as(usize, MAX_DRAFT_DEPTH) * VOCAB_PADDED * 4);
    const kappa = bump(&sc_off, @as(usize, MAX_DRAFT_DEPTH) * RNN_WIDTH * 4);
    const lambda = bump(&sc_off, @as(usize, RANK) * 4);
    const stats = bump(&sc_off, STATS_BUF_BYTES);

    return .{
        .abs_fused = abs_fused,
        .abs_x_f16 = abs_x_f16,
        .abs_k_raw = abs_k_raw,
        .abs_v_raw = abs_v_raw,
        .newest_f = newest_f,
        .anchor = anchor,
        .x = x,
        .resid = resid,
        .next_resid = next_resid,
        .x_norm = x_norm,
        .y = y,
        .x_f16 = x_f16,
        .q_raw = q_raw,
        .k_raw = k_raw,
        .v_raw = v_raw,
        .q_f16 = q_f16,
        .k_f16 = k_f16,
        .v_f16 = v_f16,
        .attn_out = attn_out,
        .gate = gate,
        .up = up,
        .act = act,
        .splitk = splitk,
        .base = base,
        .kappa = kappa,
        .lambda = lambda,
        .stats = stats,
        .total_bytes = sc_off,
    };
}

pub const Error = error{
    MissingTensor,
    InvalidTensorShape,
    MissingTargetUnembed,
    InvalidTargetUnembed,
    UnsupportedGgmlType,
    CacheLoadFailed,
    OutOfMemory,
};

pub const TargetRefs = struct {
    token_embd: gpu.BufferRef,
    embed_norm: gpu.BufferRef,
    lm_head_qk4: gpu.BufferRef,
    unpadded_vocab: u32,
    use_wmma: bool,
    embed_norm_pipe: gpu.Pipeline,
    f32_to_f16: gpu.Pipeline,
    gemv_qk4: gpu.Pipeline,
    gemm_qk4_m8_burst: ?gpu.Pipeline = null,
    gemm_wmma_qk4_m16: ?gpu.Pipeline = null,
    gemm_wmma_qk4: ?gpu.Pipeline = null,
    split_k_reduce: ?gpu.Pipeline = null,
};

pub const Stats = struct {
    weight_bytes: usize,
    cache_hit: bool,
    max_context: u32,
    committed: u32,
};

pub fn parseDraftVocabLimit(env_raw: ?[]const u8) u32 {
    const s = env_raw orelse return 0;
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return 0;
    const v = std.fmt.parseUnsigned(u32, trimmed, 10) catch return 0;
    if (v == 0) return 0;
    return @max(v, MIN_DRAFT_VOCAB);
}

pub fn parseDraftVocabMode(env_raw: ?[]const u8) VocabMode {
    const s = env_raw orelse return .{ .hot = DEFAULT_HOT_VOCAB };
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (trimmed.len == 0) return .{ .hot = DEFAULT_HOT_VOCAB };
    if (std.ascii.eqlIgnoreCase(trimmed, "full")) return .full;
    const v = std.fmt.parseUnsigned(u32, trimmed, 10) catch return .{ .hot = DEFAULT_HOT_VOCAB };
    if (v == 0) return .full;
    if (v <= HOT_VOCAB_MAX) return .{ .hot = @max(v, MIN_DRAFT_VOCAB) };
    if (v >= UNPADDED_VOCAB) return .full;
    return .{ .prefix = v };
}

pub fn parseHotForce(env_raw: ?[]const u8) bool {
    const s = env_raw orelse return false;
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, trimmed, "1");
}

pub fn parseDsparkSplitK(env_raw: ?[]const u8) u32 {
    const s = env_raw orelse return 2;
    const trimmed = std.mem.trim(u8, s, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "1")) return 1;
    if (std.mem.eql(u8, trimmed, "2")) return 2;
    return 2;
}

pub fn effectiveDraftVocab(unpadded_vocab: u32, limit: u32) u32 {
    const full: u32 = @min(unpadded_vocab, UNPADDED_VOCAB);
    if (limit == 0) return full;
    return @min(full, @max(limit, MIN_DRAFT_VOCAB));
}

const win = struct {
    const HANDLE = *anyopaque;
    const BOOL = i32;
    const DWORD = u32;
    const GENERIC_READ: DWORD = 0x80000000;
    const FILE_SHARE_READ: DWORD = 0x00000001;
    const OPEN_EXISTING: DWORD = 3;
    const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    const FILETIME = extern struct {
        dwLowDateTime: DWORD,
        dwHighDateTime: DWORD,
    };

    extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    extern "kernel32" fn GetFileTime(
        hFile: HANDLE,
        lpCreationTime: ?*FILETIME,
        lpLastAccessTime: ?*FILETIME,
        lpLastWriteTime: ?*FILETIME,
    ) callconv(.winapi) BOOL;
};

const posix = struct {
    const O_RDONLY: c_int = 0;

    extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
};

const FileMeta = struct {
    size: u64,
    mtime: i64,
};

fn statFileMeta(a: std.mem.Allocator, path: []const u8) ?FileMeta {
    const zpath = a.dupeSentinel(u8, path, 0) catch return null;
    defer a.free(zpath);

    if (comptime is_windows) {
        const h = win.CreateFileA(
            zpath.ptr,
            win.GENERIC_READ,
            win.FILE_SHARE_READ,
            null,
            win.OPEN_EXISTING,
            win.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return null;
        defer _ = win.CloseHandle(h);

        var sz: i64 = 0;
        if (win.GetFileSizeEx(h, &sz) == 0 or sz < 0) return null;
        var ft: win.FILETIME = .{ .dwLowDateTime = 0, .dwHighDateTime = 0 };
        _ = win.GetFileTime(h, null, null, &ft);
        const mtime_u64: u64 = (@as(u64, ft.dwHighDateTime) << 32) | @as(u64, ft.dwLowDateTime);
        return .{ .size = @intCast(sz), .mtime = @bitCast(mtime_u64) };
    } else if (comptime builtin.os.tag == .linux) {
        const fd = posix.open(zpath.ptr, posix.O_RDONLY);
        if (fd < 0) return null;
        defer _ = posix.close(fd);
        const linux = std.os.linux;
        var stx = std.mem.zeroes(linux.Statx);
        const rc = linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true, .MTIME = true }, &stx);
        if (linux.errno(rc) != .SUCCESS) return null;
        const mtime_ns = @as(i64, stx.mtime.sec) *% 1_000_000_000 +% @as(i64, stx.mtime.nsec);
        return .{ .size = stx.size, .mtime = mtime_ns };
    } else {
        const fd = posix.open(zpath.ptr, posix.O_RDONLY);
        if (fd < 0) return null;
        defer _ = posix.close(fd);
        var st_buf: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_buf) != 0) return null;
        if (st_buf.size < 0) return null;
        const mt = st_buf.mtime();
        const mtime_ns = @as(i64, @intCast(mt.sec)) *% 1_000_000_000 +% @as(i64, @intCast(mt.nsec));
        return .{ .size = @intCast(st_buf.size), .mtime = mtime_ns };
    }
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn computeFingerprint(
    mtp_path: []const u8,
    mtp_size: u64,
    mtp_mtime: i64,
    gguf_path: []const u8,
    gguf_size: u64,
    gguf_mtime: i64,
) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, CACHE_VERSION);
    fnvUpdate(&h, mtp_path);
    fnvUpdate(&h, std.mem.asBytes(&mtp_size));
    fnvUpdate(&h, std.mem.asBytes(&mtp_mtime));
    fnvUpdate(&h, gguf_path);
    fnvUpdate(&h, std.mem.asBytes(&gguf_size));
    fnvUpdate(&h, std.mem.asBytes(&gguf_mtime));
    const dims = [_]u32{
        NUM_LAYERS,
        HIDDEN_SIZE,
        Q_DIM,
        KV_DIM,
        INTER_SIZE,
        RANK,
        RNN_WIDTH,
        UNPADDED_VOCAB,
        VOCAB_PADDED,
        HOT_VOCAB_MAX,
    };
    fnvUpdate(&h, std.mem.sliceAsBytes(&dims));
    return h;
}

pub fn cacheFilePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    var base_owned: ?[]u8 = null;
    defer if (base_owned) |b| a.free(b);

    const pack_dir: []u8 = if (os.getEnv("VULKAN_TF_CACHE_DIR")) |ev|
        try std.fs.path.join(a, &.{ ev, "pack_cache" })
    else blk: {
        const cdir = try os.getCacheDir(a);
        base_owned = cdir;
        break :blk try std.fs.path.join(a, &.{ cdir, "pack_cache" });
    };
    defer a.free(pack_dir);
    os.ensureDir(a, pack_dir);

    var fname_buf: [64]u8 = undefined;
    const fname = std.fmt.bufPrint(&fname_buf, "ink2_dspark_{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}

pub inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub inline fn bf16ToF16(h: u16) u16 {
    const f = std.math.clamp(bf16ToF32(h), -65504.0, 65504.0);
    return @bitCast(@as(f16, @floatCast(f)));
}

pub fn buildHotVocabRanking(
    a: std.mem.Allocator,
    markov_w1_bf16: []align(1) const u16,
    vocab_count: u32,
    max_hot: u32,
) !struct { hot_ids: []u32, hot_rank: []u32 } {
    const vc: usize = vocab_count;
    const rank_u: usize = RANK;
    std.debug.assert(markov_w1_bf16.len >= vc * rank_u);

    const n_hot: usize = @min(vocab_count, max_hot);
    const hot_ids = try a.alloc(u32, n_hot);
    errdefer a.free(hot_ids);
    const hot_rank = try a.alloc(u32, vc);
    errdefer a.free(hot_rank);
    @memset(hot_rank, HOT_RANK_NONE);

    if (n_hot == 0) {
        return .{ .hot_ids = hot_ids, .hot_rank = hot_rank };
    }

    const pin_lo_end: u32 = @min(@as(u32, 256), vocab_count);
    const pin_hi_start: u32 = @max(pin_lo_end, @min(@as(u32, 199998), vocab_count));

    var out_idx: usize = 0;
    var tok: u32 = 0;
    while (tok < pin_lo_end and out_idx < n_hot) : (tok += 1) {
        hot_ids[out_idx] = tok;
        hot_rank[tok] = @intCast(out_idx);
        out_idx += 1;
    }
    tok = pin_hi_start;
    while (tok < vocab_count and out_idx < n_hot) : (tok += 1) {
        hot_ids[out_idx] = tok;
        hot_rank[tok] = @intCast(out_idx);
        out_idx += 1;
    }

    if (out_idx < n_hot and pin_lo_end < pin_hi_start) {
        const ScoredTok = struct {
            id: u32,
            sum_sq: f64,
        };
        const rem_count: usize = @intCast(pin_hi_start - pin_lo_end);
        const scored = try a.alloc(ScoredTok, rem_count);
        defer a.free(scored);

        for (0..rem_count) |i| {
            const v: u32 = pin_lo_end + @as(u32, @intCast(i));
            const row = markov_w1_bf16[@as(usize, v) * rank_u ..][0..rank_u];
            var sum_sq: f64 = 0.0;
            for (row) |h| {
                const f: f64 = @floatCast(bf16ToF32(h));
                if (std.math.isFinite(f)) {
                    sum_sq += f * f;
                }
            }
            scored[i] = .{ .id = v, .sum_sq = sum_sq };
        }

        const cmp = struct {
            fn lessThan(_: void, lhs: ScoredTok, rhs: ScoredTok) bool {
                if (lhs.sum_sq != rhs.sum_sq) return lhs.sum_sq > rhs.sum_sq;
                return lhs.id < rhs.id;
            }
        }.lessThan;
        std.mem.sort(ScoredTok, scored, {}, cmp);

        const take = @min(n_hot - out_idx, rem_count);
        for (0..take) |i| {
            const id = scored[i].id;
            hot_ids[out_idx] = id;
            hot_rank[id] = @intCast(out_idx);
            out_idx += 1;
        }
    }

    std.debug.assert(out_idx == n_hot);
    return .{ .hot_ids = hot_ids, .hot_rank = hot_rank };
}

fn buildHotRankFromIdBytes(a: std.mem.Allocator, hot_ids_bytes: []const u8, vocab_count: u32) ![]u32 {
    const count: usize = hot_ids_bytes.len / 4;
    const hot_rank = try a.alloc(u32, vocab_count);
    @memset(hot_rank, HOT_RANK_NONE);
    for (0..count) |i| {
        const tok = std.mem.readInt(u32, hot_ids_bytes[i * 4 ..][0..4], .little);
        if (tok < vocab_count) {
            hot_rank[tok] = @intCast(i);
        }
    }
    return hot_rank;
}

fn loadHotRankFromCacheFile(a: std.mem.Allocator, cache_path: []const u8, fp: u64, vocab_count: u32, max_hot: u32) ?[]u32 {
    const mapped = os.mapFile(a, cache_path) catch return null;
    defer os.unmapFile(mapped);
    const parsed = pack_cache.validateMapped(mapped, fp) catch return null;
    const data_base: usize = @intCast(parsed.hdr.data_offset);
    const exp_bytes: usize = @as(usize, max_hot) * 4;
    for (parsed.entries) |*e| {
        if (std.mem.eql(u8, e.nameSlice(), "hot_ids") and e.byte_len == exp_bytes and e.format == FORMAT_U32) {
            const start = data_base + @as(usize, @intCast(e.data_off));
            return buildHotRankFromIdBytes(a, mapped[start .. start + exp_bytes], vocab_count) catch return null;
        }
    }
    return null;
}

// Transpose rnn_proj [768, 5120] BF16 into FP16 rnn_rec [512, 768] and rnn_kappa [4608, 768].
pub fn packRnn(src_bf16: []const u16, rec_f16_dst: []u16, kappa_f16_dst: []u16) void {
    const rnn_rows: usize = RNN_WIDTH;
    const rec_cols: usize = 2 * @as(usize, RANK);
    const kappa_cols: usize = 2 * @as(usize, HIDDEN_SIZE);
    const rnn_cols: usize = rec_cols + kappa_cols;
    std.debug.assert(src_bf16.len == rnn_rows * rnn_cols);
    std.debug.assert(rec_f16_dst.len == rec_cols * rnn_rows);
    std.debug.assert(kappa_f16_dst.len == kappa_cols * rnn_rows);

    for (0..rnn_rows) |ch| {
        const row = src_bf16[ch * rnn_cols ..][0..rnn_cols];
        for (0..rec_cols) |d| {
            rec_f16_dst[d * rnn_rows + ch] = bf16ToF16(row[d]);
        }
        for (0..kappa_cols) |d| {
            kappa_f16_dst[d * rnn_rows + ch] = bf16ToF16(row[rec_cols + d]);
        }
    }
}

fn packGroup64(vals: *const [64]f32, hdr_dst: *[4]u8, pay_dst: *[32]u8) void {
    var vmin: f32 = vals[0];
    var vmax: f32 = vals[0];
    for (vals[1..]) |v| {
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const raw_scale = (vmax - vmin) / 15.0;
    const sc_h: f16 = if (raw_scale < 1e-12)
        0.0
    else
        @floatCast(std.math.clamp(raw_scale, 0.0, 65504.0));
    const bi_h: f16 = @floatCast(std.math.clamp(vmin, -65504.0, 65504.0));
    const s_f: f32 = @floatCast(sc_h);
    const b_f: f32 = @floatCast(bi_h);

    const hdr: u32 = @as(u32, @as(u16, @bitCast(sc_h))) | (@as(u32, @as(u16, @bitCast(bi_h))) << 16);
    std.mem.writeInt(u32, hdr_dst, hdr, .little);

    if (s_f <= 0.0) {
        @memset(pay_dst, 0);
        return;
    }

    const inv_s: f32 = 1.0 / s_f;
    for (0..8) |wi| {
        var word: u32 = 0;
        inline for (0..8) |ni| {
            const w = vals[wi * 8 + ni];
            const q: u32 = @intFromFloat(@round(std.math.clamp((w - b_f) * inv_s, 0.0, 15.0)));
            word |= (q & 0xF) << @intCast(ni * 4);
        }
        std.mem.writeInt(u32, pay_dst[wi * 4 ..][0..4], word, .little);
    }
}

pub fn packQk4_256Tile(vals: *const [256]f32, dst: *[kpack.QK4_TILE_BYTES]u8) void {
    inline for (0..4) |sub| {
        packGroup64(
            vals[sub * 64 ..][0..64],
            dst[sub * 4 ..][0..4],
            dst[kpack.QK4_HEADER_BYTES + sub * 32 ..][0..32],
        );
    }
}

pub fn foldPhiBetaRow(
    u_row_f64: *const [HIDDEN_SIZE]f64,
    hw_t_f64: []const f64,
    hb_f64: *const [HIDDEN_SIZE]f64,
    phi_out_f32: *[RANK]f32,
    beta_out_f32: *f32,
) void {
    const V4 = @Vector(4, f64);
    const h: usize = HIDDEN_SIZE;
    std.debug.assert(hw_t_f64.len == @as(usize, RANK) * h);

    for (0..RANK) |r| {
        const w_row = hw_t_f64[r * h ..][0..h];
        var acc0: V4 = @splat(0.0);
        var acc1: V4 = @splat(0.0);
        var d: usize = 0;
        while (d < h) : (d += 8) {
            const ua: V4 = u_row_f64[d..][0..4].*;
            const wa: V4 = w_row[d..][0..4].*;
            const ub: V4 = u_row_f64[d + 4 ..][0..4].*;
            const wb: V4 = w_row[d + 4 ..][0..4].*;
            acc0 += ua * wa;
            acc1 += ub * wb;
        }
        phi_out_f32[r] = @floatCast(@reduce(.Add, acc0 + acc1));
    }

    var bacc0: V4 = @splat(0.0);
    var bacc1: V4 = @splat(0.0);
    var d: usize = 0;
    while (d < h) : (d += 8) {
        const ua: V4 = u_row_f64[d..][0..4].*;
        const ba: V4 = hb_f64[d..][0..4].*;
        const ub: V4 = u_row_f64[d + 4 ..][0..4].*;
        const bb: V4 = hb_f64[d + 4 ..][0..4].*;
        bacc0 += ua * ba;
        bacc1 += ub * bb;
    }
    beta_out_f32.* = @floatCast(@reduce(.Add, bacc0 + bacc1));
}

fn dequantRowToF32(gt: gguf.GgmlType, src: []const u8, dst: []f32) void {
    switch (gt) {
        .f32 => {
            for (0..dst.len) |i| {
                dst[i] = @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            for (0..dst.len) |i| {
                const bits = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
                dst[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            for (0..dst.len) |i| {
                const bits = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
                dst[i] = bf16ToF32(bits);
            }
        },
        .q4_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 18;
            }) gguf.dequantQ4_0Block(src[bi..][0..18], dst[i..][0..32]);
        },
        .q4_1 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 20;
            }) gguf.dequantQ4_1Block(src[bi..][0..20], dst[i..][0..32]);
        },
        .q5_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 22;
            }) gguf.dequantQ5_0Block(src[bi..][0..22], dst[i..][0..32]);
        },
        .q5_1 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 24;
            }) gguf.dequantQ5_1Block(src[bi..][0..24], dst[i..][0..32]);
        },
        .q8_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 34;
            }) gguf.dequantQ8_0Block(src[bi..][0..34], dst[i..][0..32]);
        },
        .q4_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 144;
            }) gguf.dequantQ4_KBlock(src[bi..][0..144], dst[i..][0..256]);
        },
        .q5_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 176;
            }) gguf.dequantQ5_KBlock(src[bi..][0..176], dst[i..][0..256]);
        },
        .q6_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 210;
            }) gguf.dequantQ6_KBlock(src[bi..][0..210], dst[i..][0..256]);
        },
        _ => unreachable,
    }
}

const Bf16PackCtx = struct {
    src: []align(1) const u16,
    dst: []u8,
    k: usize,
    row_start: usize,
    row_end: usize,
};

fn packBf16RowsWorker(ctx: Bf16PackCtx) void {
    const tiles_per_row = ctx.k / kpack.QK4_TILE_ELEMS;
    const row_dst_bytes = tiles_per_row * kpack.QK4_TILE_BYTES;
    var vals: [256]f32 = undefined;
    for (ctx.row_start..ctx.row_end) |r| {
        const src_row = ctx.src[r * ctx.k ..][0..ctx.k];
        const dst_row = ctx.dst[r * row_dst_bytes ..][0..row_dst_bytes];
        for (0..tiles_per_row) |ti| {
            for (0..256) |j| vals[j] = bf16ToF32(src_row[ti * 256 + j]);
            packQk4_256Tile(&vals, dst_row[ti * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES]);
        }
    }
}

fn packBf16ToQk4_256Into(src: []align(1) const u16, n: usize, k: usize, dst: []u8) void {
    std.debug.assert(src.len == n * k);
    std.debug.assert(dst.len == kpack.qk4ByteSize(n, k));

    const cpus = std.Thread.getCpuCount() catch 4;
    const max_threads: usize = @min(@max(cpus, 1), MAX_THREADS);
    const n_threads: usize = if (n >= 64) @min(max_threads, n / 16) else 1;

    if (n_threads <= 1) {
        packBf16RowsWorker(.{ .src = src, .dst = dst, .k = k, .row_start = 0, .row_end = n });
        return;
    }

    var threads: [MAX_THREADS]?std.Thread = @splat(null);
    const chunk = (n + n_threads - 1) / n_threads;
    for (1..n_threads) |ti| {
        const rs = ti * chunk;
        if (rs >= n) break;
        const re = @min(n, rs + chunk);
        const wctx = Bf16PackCtx{ .src = src, .dst = dst, .k = k, .row_start = rs, .row_end = re };
        threads[ti] = std.Thread.spawn(.{}, packBf16RowsWorker, .{wctx}) catch blk: {
            packBf16RowsWorker(wctx);
            break :blk null;
        };
    }
    packBf16RowsWorker(.{ .src = src, .dst = dst, .k = k, .row_start = 0, .row_end = @min(n, chunk) });
    for (threads) |th_opt| {
        if (th_opt) |th| th.join();
    }
}

fn packBf16ToQk4_256(a: std.mem.Allocator, t: st.Tensor, n: usize, k: usize) ![]u8 {
    const dst = try a.alloc(u8, kpack.qk4ByteSize(n, k));
    errdefer a.free(dst);
    packBf16ToQk4_256Into(t.asSlice(u16), n, k, dst);
    return dst;
}

pub fn packBf16SlicesConcatToQk4_256(
    a: std.mem.Allocator,
    slices: []const []align(1) const u16,
    rows: []const usize,
    k: usize,
) ![]u8 {
    std.debug.assert(slices.len == rows.len);
    var total_rows: usize = 0;
    for (rows) |n| total_rows += n;
    const dst = try a.alloc(u8, kpack.qk4ByteSize(total_rows, k));
    errdefer a.free(dst);
    var byte_off: usize = 0;
    for (slices, rows) |src, n| {
        const part_bytes = kpack.qk4ByteSize(n, k);
        packBf16ToQk4_256Into(src, n, k, dst[byte_off .. byte_off + part_bytes]);
        byte_off += part_bytes;
    }
    std.debug.assert(byte_off == dst.len);
    return dst;
}

const FoldWorkerCtx = struct {
    ggml_type: gguf.GgmlType,
    raw: []const u8,
    row_raw_bytes: usize,
    hw_t_f64: []const f64,
    hb_f64: *const [HIDDEN_SIZE]f64,
    phi_dst: []u8,
    beta_dst: []f32,
    hot_rank: []const u32,
    hot_lm_head_dst: []u8,
    hot_phi_dst: []u8,
    hot_beta_dst: []f32,
    hot_max: u32,
    abs_row_offset: usize,
    row_start: usize,
    row_end: usize,
};

fn foldBatchWorker(ctx: FoldWorkerCtx) void {
    const lm_tiles_per_row: usize = @as(usize, HIDDEN_SIZE) / kpack.QK4_TILE_ELEMS;
    const lm_row_bytes: usize = lm_tiles_per_row * kpack.QK4_TILE_BYTES;
    var u_f32: [HIDDEN_SIZE]f32 = undefined;
    var u_f64: [HIDDEN_SIZE]f64 = undefined;
    var phi_f32: [RANK]f32 = undefined;

    for (ctx.row_start..ctx.row_end) |r| {
        const row_raw = ctx.raw[r * ctx.row_raw_bytes ..][0..ctx.row_raw_bytes];
        dequantRowToF32(ctx.ggml_type, row_raw, &u_f32);
        for (0..HIDDEN_SIZE) |d| u_f64[d] = @floatCast(u_f32[d]);
        var beta_val: f32 = 0.0;
        foldPhiBetaRow(&u_f64, ctx.hw_t_f64, ctx.hb_f64, &phi_f32, &beta_val);
        const phi_row_dst = ctx.phi_dst[r * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES];
        packQk4_256Tile(&phi_f32, phi_row_dst);
        ctx.beta_dst[r] = beta_val;

        const abs_r = ctx.abs_row_offset + r;
        const slot = ctx.hot_rank[abs_r];
        if (slot < ctx.hot_max) {
            const slot_u: usize = @intCast(slot);
            const hot_lm_row = ctx.hot_lm_head_dst[slot_u * lm_row_bytes ..][0..lm_row_bytes];
            for (0..lm_tiles_per_row) |ti| {
                packQk4_256Tile(
                    u_f32[ti * kpack.QK4_TILE_ELEMS ..][0..kpack.QK4_TILE_ELEMS],
                    hot_lm_row[ti * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES],
                );
            }
            @memcpy(
                ctx.hot_phi_dst[slot_u * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES],
                phi_row_dst,
            );
            ctx.hot_beta_dst[slot_u] = beta_val;
        }
    }
}

fn foldTargetUnembed(
    a: std.mem.Allocator,
    target_gguf_path: []const u8,
    hidden_out_bf16: []align(1) const u16,
    hidden_bias_bf16: []align(1) const u16,
    phi_qk4_dst: []u8,
    beta_f32_dst: []f32,
    hot_rank: []const u32,
    hot_lm_head_dst: []u8,
    hot_phi_dst: []u8,
    hot_beta_dst: []f32,
) !void {
    const h: usize = HIDDEN_SIZE;
    const vocab_count: usize = UNPADDED_VOCAB;
    std.debug.assert(hidden_out_bf16.len == h * @as(usize, RANK));
    std.debug.assert(hidden_bias_bf16.len == h);
    std.debug.assert(phi_qk4_dst.len == vocab_count * kpack.QK4_TILE_BYTES);
    std.debug.assert(beta_f32_dst.len == vocab_count);
    std.debug.assert(hot_rank.len == vocab_count);
    std.debug.assert(hot_lm_head_dst.len == kpack.qk4ByteSize(HOT_VOCAB_MAX, HIDDEN_SIZE));
    std.debug.assert(hot_phi_dst.len == @as(usize, HOT_VOCAB_MAX) * kpack.QK4_TILE_BYTES);
    std.debug.assert(hot_beta_dst.len == HOT_VOCAB_MAX);

    var gf = try gguf.GgufFile.open(a, target_gguf_path);
    defer gf.close();

    const ut = gf.getTensor("output.weight") orelse
        gf.getTensor("token_embd.weight") orelse
        return error.MissingTargetUnembed;
    if (ut.dims[0] != HIDDEN_SIZE or ut.rowCount() < vocab_count) return error.InvalidTargetUnembed;
    if (!ut.ggml_type.canDequant()) return error.UnsupportedGgmlType;

    const blk_elems: usize = @intCast(ut.ggml_type.blockElems() orelse return error.UnsupportedGgmlType);
    const blk_bytes: usize = @intCast(ut.ggml_type.blockBytes() orelse return error.UnsupportedGgmlType);
    if (h % blk_elems != 0) return error.InvalidTargetUnembed;
    const row_raw_bytes: usize = (h / blk_elems) * blk_bytes;

    const hw_t_f64 = try a.alloc(f64, @as(usize, RANK) * h);
    defer a.free(hw_t_f64);
    for (0..h) |d| {
        for (0..RANK) |r| {
            hw_t_f64[r * h + d] = @floatCast(bf16ToF32(hidden_out_bf16[d * RANK + r]));
        }
    }
    var hb_f64: [HIDDEN_SIZE]f64 = undefined;
    for (0..h) |d| hb_f64[d] = @floatCast(bf16ToF32(hidden_bias_bf16[d]));

    const batch_rows: usize = @min(vocab_count, @max(@as(usize, 1), FOLD_BATCH_BYTES / row_raw_bytes));
    const raw_buf = try a.alloc(u8, batch_rows * row_raw_bytes);
    defer a.free(raw_buf);

    const cpus = std.Thread.getCpuCount() catch 4;
    const max_threads: usize = @min(@max(cpus, 1), MAX_THREADS);

    var row_base: usize = 0;
    while (row_base < vocab_count) {
        const cur_rows = @min(batch_rows, vocab_count - row_base);
        const raw_slice = raw_buf[0 .. cur_rows * row_raw_bytes];
        try gf.readTensorRawSlice(ut, @as(u64, row_base) * @as(u64, row_raw_bytes), raw_slice);

        const phi_slice = phi_qk4_dst[row_base * kpack.QK4_TILE_BYTES ..][0 .. cur_rows * kpack.QK4_TILE_BYTES];
        const beta_slice = beta_f32_dst[row_base..][0..cur_rows];
        const n_threads: usize = if (cur_rows >= 32) @min(max_threads, cur_rows / 8) else 1;

        if (n_threads <= 1) {
            foldBatchWorker(.{
                .ggml_type = ut.ggml_type,
                .raw = raw_slice,
                .row_raw_bytes = row_raw_bytes,
                .hw_t_f64 = hw_t_f64,
                .hb_f64 = &hb_f64,
                .phi_dst = phi_slice,
                .beta_dst = beta_slice,
                .hot_rank = hot_rank,
                .hot_lm_head_dst = hot_lm_head_dst,
                .hot_phi_dst = hot_phi_dst,
                .hot_beta_dst = hot_beta_dst,
                .hot_max = HOT_VOCAB_MAX,
                .abs_row_offset = row_base,
                .row_start = 0,
                .row_end = cur_rows,
            });
        } else {
            var threads: [MAX_THREADS]?std.Thread = @splat(null);
            const chunk = (cur_rows + n_threads - 1) / n_threads;
            for (1..n_threads) |ti| {
                const rs = ti * chunk;
                if (rs >= cur_rows) break;
                const re = @min(cur_rows, rs + chunk);
                const wctx = FoldWorkerCtx{
                    .ggml_type = ut.ggml_type,
                    .raw = raw_slice,
                    .row_raw_bytes = row_raw_bytes,
                    .hw_t_f64 = hw_t_f64,
                    .hb_f64 = &hb_f64,
                    .phi_dst = phi_slice,
                    .beta_dst = beta_slice,
                    .hot_rank = hot_rank,
                    .hot_lm_head_dst = hot_lm_head_dst,
                    .hot_phi_dst = hot_phi_dst,
                    .hot_beta_dst = hot_beta_dst,
                    .hot_max = HOT_VOCAB_MAX,
                    .abs_row_offset = row_base,
                    .row_start = rs,
                    .row_end = re,
                };
                threads[ti] = std.Thread.spawn(.{}, foldBatchWorker, .{wctx}) catch blk: {
                    foldBatchWorker(wctx);
                    break :blk null;
                };
            }
            foldBatchWorker(.{
                .ggml_type = ut.ggml_type,
                .raw = raw_slice,
                .row_raw_bytes = row_raw_bytes,
                .hw_t_f64 = hw_t_f64,
                .hb_f64 = &hb_f64,
                .phi_dst = phi_slice,
                .beta_dst = beta_slice,
                .hot_rank = hot_rank,
                .hot_lm_head_dst = hot_lm_head_dst,
                .hot_phi_dst = hot_phi_dst,
                .hot_beta_dst = hot_beta_dst,
                .hot_max = HOT_VOCAB_MAX,
                .abs_row_offset = row_base,
                .row_start = 0,
                .row_end = @min(cur_rows, chunk),
            });
            for (threads) |th_opt| {
                if (th_opt) |th| th.join();
            }
        }
        row_base += cur_rows;
    }
}

fn requireBf16(ckpt: *const st.Checkpoint, name: []const u8, dims: []const usize) !st.Tensor {
    const t = ckpt.getOptional(name) orelse return error.MissingTensor;
    if (t.dtype != .bf16 or t.rank != dims.len) return error.InvalidTensorShape;
    var count: usize = 1;
    for (dims, 0..) |d, i| {
        if (t.shape[i] != d) return error.InvalidTensorShape;
        count = std.math.mul(usize, count, d) catch return error.InvalidTensorShape;
    }
    if (t.bytes.len != count * 2) return error.InvalidTensorShape;
    return t;
}

fn bf16TensorToF32Bytes(a: std.mem.Allocator, t: st.Tensor) ![]u8 {
    const src = t.asSlice(u16);
    const out = try a.alloc(u8, src.len * 4);
    errdefer a.free(out);
    for (src, 0..) |h, i| {
        const f_bits: u32 = @bitCast(bf16ToF32(h));
        std.mem.writeInt(u32, out[i * 4 ..][0..4], f_bits, .little);
    }
    return out;
}

fn bf16TensorToF16Bytes(a: std.mem.Allocator, t: st.Tensor) ![]u8 {
    const src = t.asSlice(u16);
    const out = try a.alloc(u8, src.len * 2);
    errdefer a.free(out);
    for (src, 0..) |h, i| {
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bf16ToF16(h), .little);
    }
    return out;
}

const LayerWeights = struct {
    input_norm: BufferRef = .{},
    post_norm: BufferRef = .{},
    q_norm: BufferRef = .{},
    k_norm: BufferRef = .{},
    k_norm_ctx: BufferRef = .{},
    qkv: BufferRef = .{},
    q: BufferRef = .{},
    k: BufferRef = .{},
    v: BufferRef = .{},
    k_ctx: BufferRef = .{},
    v_ctx: BufferRef = .{},
    o: BufferRef = .{},
    gate_up: BufferRef = .{},
    gate: BufferRef = .{},
    up: BufferRef = .{},
    down: BufferRef = .{},

    fn deriveFusedViews(self: *LayerWeights) void {
        const q_bytes = kpack.qk4ByteSize(Q_DIM, HIDDEN_SIZE);
        const kv_bytes = kpack.qk4ByteSize(KV_DIM, HIDDEN_SIZE);
        const inter_bytes = kpack.qk4ByteSize(INTER_SIZE, HIDDEN_SIZE);
        self.q = self.qkv;
        self.k = self.qkv.at(q_bytes);
        self.v = self.qkv.at(q_bytes + kv_bytes);
        self.gate = self.gate_up;
        self.up = self.gate_up.at(inter_bytes);
    }
};

const DrafterWeights = struct {
    a: ?std.mem.Allocator = null,
    ctx: *gpu.Context,
    cache: ?pack_cache.PackCache = null,
    weights_buf: ?Buffer = null,
    weight_bytes: usize = 0,
    cache_hit: bool = false,
    fingerprint: u64 = 0,

    fuse_weight: BufferRef = .{},
    mask_embed: BufferRef = .{},
    norm: BufferRef = .{},
    dflare_norm: BufferRef = .{},
    rnn_bias: BufferRef = .{},
    rnn_rec: BufferRef = .{},
    rnn_kappa: BufferRef = .{},
    markov_w1: BufferRef = .{},
    phi: BufferRef = .{},
    beta: BufferRef = .{},
    hot_lm_head: BufferRef = .{},
    hot_phi: BufferRef = .{},
    hot_beta: BufferRef = .{},
    hot_ids: BufferRef = .{},
    hot_rank_host: []u32 = &.{},
    layers: [NUM_LAYERS]LayerWeights = @splat(.{}),

    fn hasHotTables(self: *const DrafterWeights) bool {
        return self.hot_ids.gpu_addr != 0 and
            self.hot_lm_head.gpu_addr != 0 and
            self.hot_phi.gpu_addr != 0 and
            self.hot_beta.gpu_addr != 0;
    }

    fn deinit(self: *DrafterWeights) void {
        if (self.hot_rank_host.len > 0) {
            if (self.a) |alloc| alloc.free(self.hot_rank_host);
            self.hot_rank_host = &.{};
        }
        if (self.cache) |*c| c.deinit();
        if (self.weights_buf) |b| self.ctx.freeBuffer(b);
    }

    fn bindFromCache(self: *DrafterWeights, cache: *const pack_cache.PackCache) bool {
        const req = struct {
            fn get(c: *const pack_cache.PackCache, name: []const u8, exp_bytes: usize, exp_fmt: u32) ?BufferRef {
                const e = c.get(name) orelse return null;
                if (e.byte_len != exp_bytes or e.format != exp_fmt) return null;
                return e.ref;
            }
        }.get;

        self.fuse_weight = req(cache, "fuse_weight", 16 * 4, FORMAT_F32) orelse return false;
        self.mask_embed = req(cache, "mask_embed", HIDDEN_SIZE * 4, FORMAT_F32) orelse return false;
        self.norm = req(cache, "norm", HIDDEN_SIZE * 4, FORMAT_F32) orelse return false;
        self.dflare_norm = req(cache, "dflare_norm", 4 * HIDDEN_SIZE * 4, FORMAT_F32) orelse return false;
        self.rnn_bias = req(cache, "rnn_bias", RNN_WIDTH * 4, FORMAT_F32) orelse return false;
        self.rnn_rec = req(cache, "rnn_rec", 2 * RANK * RNN_WIDTH * 2, FORMAT_F16) orelse return false;
        self.rnn_kappa = req(cache, "rnn_kappa", 2 * HIDDEN_SIZE * RNN_WIDTH * 2, FORMAT_F16) orelse return false;
        self.markov_w1 = req(cache, "markov_w1", @as(usize, VOCAB_PADDED) * RANK * 2, FORMAT_F16) orelse return false;
        self.phi = req(cache, "phi", @as(usize, UNPADDED_VOCAB) * kpack.QK4_TILE_BYTES, pack_cache.FORMAT_QK4_256) orelse return false;
        self.beta = req(cache, "beta", @as(usize, UNPADDED_VOCAB) * 4, FORMAT_F32) orelse return false;
        self.hot_lm_head = req(cache, "hot_lm_head", kpack.qk4ByteSize(HOT_VOCAB_MAX, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse return false;
        self.hot_phi = req(cache, "hot_phi", @as(usize, HOT_VOCAB_MAX) * kpack.QK4_TILE_BYTES, pack_cache.FORMAT_QK4_256) orelse return false;
        self.hot_beta = req(cache, "hot_beta", @as(usize, HOT_VOCAB_MAX) * 4, FORMAT_F32) orelse return false;
        self.hot_ids = req(cache, "hot_ids", @as(usize, HOT_VOCAB_MAX) * 4, FORMAT_U32) orelse return false;

        var nb: [64]u8 = undefined;
        for (0..NUM_LAYERS) |li| {
            const l = &self.layers[li];
            l.input_norm = req(cache, fmtLayer(&nb, li, "input_norm"), HIDDEN_SIZE * 4, FORMAT_F32) orelse return false;
            l.post_norm = req(cache, fmtLayer(&nb, li, "post_norm"), HIDDEN_SIZE * 4, FORMAT_F32) orelse return false;
            l.q_norm = req(cache, fmtLayer(&nb, li, "q_norm"), HEAD_DIM * 4, FORMAT_F32) orelse return false;
            l.k_norm = req(cache, fmtLayer(&nb, li, "k_norm"), HEAD_DIM * 4, FORMAT_F32) orelse return false;
            l.k_norm_ctx = req(cache, fmtLayer(&nb, li, "k_norm_ctx"), HEAD_DIM * 4, FORMAT_F32) orelse return false;
            l.qkv = req(cache, fmtLayer(&nb, li, "qkv"), kpack.qk4ByteSize(Q_DIM + 2 * KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse return false;
            l.k_ctx = req(cache, fmtLayer(&nb, li, "k_ctx"), kpack.qk4ByteSize(KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse return false;
            l.v_ctx = req(cache, fmtLayer(&nb, li, "v_ctx"), kpack.qk4ByteSize(KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse return false;
            l.o = req(cache, fmtLayer(&nb, li, "o"), kpack.qk4ByteSize(HIDDEN_SIZE, Q_DIM), pack_cache.FORMAT_QK4_256) orelse return false;
            l.gate_up = req(cache, fmtLayer(&nb, li, "gate_up"), kpack.qk4ByteSize(2 * INTER_SIZE, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse return false;
            l.down = req(cache, fmtLayer(&nb, li, "down"), kpack.qk4ByteSize(HIDDEN_SIZE, INTER_SIZE), pack_cache.FORMAT_QK4_256) orelse return false;
            l.deriveFusedViews();
        }
        return true;
    }

    fn load(a: std.mem.Allocator, ctx: *gpu.Context, mtp_path_in: []const u8, target_gguf_path: []const u8) !DrafterWeights {
        const mtp_file = try resolveMtpPath(a, mtp_path_in);
        defer a.free(mtp_file);

        const mtp_meta = statFileMeta(a, mtp_file) orelse FileMeta{ .size = 0, .mtime = 0 };
        const gguf_meta = statFileMeta(a, target_gguf_path) orelse FileMeta{ .size = 0, .mtime = 0 };
        const fp = computeFingerprint(mtp_file, mtp_meta.size, mtp_meta.mtime, target_gguf_path, gguf_meta.size, gguf_meta.mtime);

        const cache_path = try cacheFilePath(a, fp);
        defer a.free(cache_path);

        var w = DrafterWeights{ .a = a, .ctx = ctx, .fingerprint = fp };
        errdefer w.deinit();

        if (!pack_cache.isDisabled()) {
            if (try pack_cache.PackCache.tryLoadPath(a, ctx, cache_path, fp, false)) |loaded_cache| {
                w.cache = loaded_cache;
                if (w.bindFromCache(&w.cache.?)) {
                    const hot_ids_bytes: usize = @as(usize, HOT_VOCAB_MAX) * 4;
                    const hr_opt: ?[]u32 = if (w.cache.?.mmap_bytes != null and w.hot_ids.ptr != null)
                        buildHotRankFromIdBytes(a, w.hot_ids.ptr.?[0..hot_ids_bytes], UNPADDED_VOCAB) catch null
                    else
                        loadHotRankFromCacheFile(a, cache_path, fp, UNPADDED_VOCAB, HOT_VOCAB_MAX) orelse if (w.hot_ids.ptr) |ptr|
                            buildHotRankFromIdBytes(a, ptr[0..hot_ids_bytes], UNPADDED_VOCAB) catch null
                        else
                            null;
                    if (hr_opt) |hr| {
                        w.hot_rank_host = hr;
                        w.weight_bytes = w.cache.?.total_bytes;
                        w.cache_hit = true;
                        return w;
                    }
                }
                w.cache.?.deinit();
                w.cache = null;
            }
        }

        var ckpt = try st.Checkpoint.openFile(a, mtp_file);
        defer ckpt.close();

        // Validate all 54 BF16 tensors before packing.
        const t_fuse = try requireBf16(&ckpt, "fuse_weight", &.{ 4, 4 });
        const t_mask = try requireBf16(&ckpt, "mask_embed", &.{HIDDEN_SIZE});
        const t_norm = try requireBf16(&ckpt, "norm.weight", &.{HIDDEN_SIZE});
        const t_markov_dflare = try requireBf16(&ckpt, "markov_head.dflare_norm.weight", &.{HIDDEN_SIZE});
        const t_hidden_out = try requireBf16(&ckpt, "markov_head.hidden_out.weight", &.{ HIDDEN_SIZE, RANK });
        const t_hidden_bias = try requireBf16(&ckpt, "markov_head.hidden_out.bias", &.{HIDDEN_SIZE});
        const t_markov_w1 = try requireBf16(&ckpt, "markov_head.markov_w1.weight", &.{ VOCAB_PADDED, RANK });
        const t_rnn = try requireBf16(&ckpt, "markov_head.rnn_proj.weight", &.{ RNN_WIDTH, 2 * RANK + 2 * HIDDEN_SIZE });
        const t_rnn_bias = try requireBf16(&ckpt, "markov_head.rnn_proj.bias", &.{RNN_WIDTH});

        const RawLayer = struct {
            dflare: st.Tensor,
            input_norm: st.Tensor,
            post_norm: st.Tensor,
            q_norm: st.Tensor,
            k_norm: st.Tensor,
            k_norm_ctx: st.Tensor,
            q: st.Tensor,
            k: st.Tensor,
            v: st.Tensor,
            k_ctx: st.Tensor,
            v_ctx: st.Tensor,
            o: st.Tensor,
            gate: st.Tensor,
            up: st.Tensor,
            down: st.Tensor,
        };
        var raw_layers: [NUM_LAYERS]RawLayer = undefined;
        var kbuf: [96]u8 = undefined;
        for (0..NUM_LAYERS) |li| {
            raw_layers[li] = .{
                .dflare = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "dflare_norm.weight"), &.{HIDDEN_SIZE}),
                .input_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "input_layernorm.weight"), &.{HIDDEN_SIZE}),
                .post_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "post_attention_layernorm.weight"), &.{HIDDEN_SIZE}),
                .q_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.q_norm.weight"), &.{HEAD_DIM}),
                .k_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.k_norm.weight"), &.{HEAD_DIM}),
                .k_norm_ctx = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.k_norm_ctx.weight"), &.{HEAD_DIM}),
                .q = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.q_proj.weight"), &.{ Q_DIM, HIDDEN_SIZE }),
                .k = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.k_proj.weight"), &.{ KV_DIM, HIDDEN_SIZE }),
                .v = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.v_proj.weight"), &.{ KV_DIM, HIDDEN_SIZE }),
                .k_ctx = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.k_proj_ctx.weight"), &.{ KV_DIM, HIDDEN_SIZE }),
                .v_ctx = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.v_proj_ctx.weight"), &.{ KV_DIM, HIDDEN_SIZE }),
                .o = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.o_proj.weight"), &.{ HIDDEN_SIZE, Q_DIM }),
                .gate = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp.gate_proj.weight"), &.{ INTER_SIZE, HIDDEN_SIZE }),
                .up = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp.up_proj.weight"), &.{ INTER_SIZE, HIDDEN_SIZE }),
                .down = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp.down_proj.weight"), &.{ HIDDEN_SIZE, INTER_SIZE }),
            };
        }

        var writer = pack_cache.Writer.init(a);
        defer writer.deinit();

        {
            const b = try bf16TensorToF32Bytes(a, t_fuse);
            defer a.free(b);
            try writer.addBytes("fuse_weight", 4, 4, FORMAT_F32, b);
        }
        {
            const b = try bf16TensorToF32Bytes(a, t_mask);
            defer a.free(b);
            try writer.addBytes("mask_embed", 1, HIDDEN_SIZE, FORMAT_F32, b);
        }
        {
            const b = try bf16TensorToF32Bytes(a, t_norm);
            defer a.free(b);
            try writer.addBytes("norm", 1, HIDDEN_SIZE, FORMAT_F32, b);
        }
        {
            const dflare_bytes = try a.alloc(u8, 4 * HIDDEN_SIZE * 4);
            defer a.free(dflare_bytes);
            const sources = [4]st.Tensor{ raw_layers[0].dflare, raw_layers[1].dflare, raw_layers[2].dflare, t_markov_dflare };
            for (sources, 0..) |src_t, row_i| {
                const s16 = src_t.asSlice(u16);
                const row_dst = dflare_bytes[row_i * HIDDEN_SIZE * 4 ..][0 .. HIDDEN_SIZE * 4];
                for (s16, 0..) |h, j| {
                    std.mem.writeInt(u32, row_dst[j * 4 ..][0..4], @bitCast(bf16ToF32(h)), .little);
                }
            }
            try writer.addBytes("dflare_norm", 4, HIDDEN_SIZE, FORMAT_F32, dflare_bytes);
        }
        {
            const b = try bf16TensorToF32Bytes(a, t_rnn_bias);
            defer a.free(b);
            try writer.addBytes("rnn_bias", 1, RNN_WIDTH, FORMAT_F32, b);
        }
        {
            const rec_u16 = try a.alloc(u16, 2 * @as(usize, RANK) * @as(usize, RNN_WIDTH));
            defer a.free(rec_u16);
            const kap_u16 = try a.alloc(u16, 2 * @as(usize, HIDDEN_SIZE) * @as(usize, RNN_WIDTH));
            defer a.free(kap_u16);
            const src_aligned = try a.alloc(u16, t_rnn.elemCount());
            defer a.free(src_aligned);
            for (t_rnn.asSlice(u16), 0..) |v, i| src_aligned[i] = v;
            packRnn(src_aligned, rec_u16, kap_u16);
            try writer.addBytes("rnn_rec", 2 * RANK, RNN_WIDTH, FORMAT_F16, std.mem.sliceAsBytes(rec_u16));
            try writer.addBytes("rnn_kappa", 2 * HIDDEN_SIZE, RNN_WIDTH, FORMAT_F16, std.mem.sliceAsBytes(kap_u16));
        }
        {
            const b = try bf16TensorToF16Bytes(a, t_markov_w1);
            defer a.free(b);
            try writer.addBytes("markov_w1", VOCAB_PADDED, RANK, FORMAT_F16, b);
        }
        {
            const ranking = try buildHotVocabRanking(a, t_markov_w1.asSlice(u16), UNPADDED_VOCAB, HOT_VOCAB_MAX);
            defer a.free(ranking.hot_ids);
            w.hot_rank_host = ranking.hot_rank;

            const phi_qk4 = try a.alloc(u8, @as(usize, UNPADDED_VOCAB) * kpack.QK4_TILE_BYTES);
            defer a.free(phi_qk4);
            const beta_f32 = try a.alloc(f32, UNPADDED_VOCAB);
            defer a.free(beta_f32);
            const hot_lm_head_qk4 = try a.alloc(u8, kpack.qk4ByteSize(HOT_VOCAB_MAX, HIDDEN_SIZE));
            defer a.free(hot_lm_head_qk4);
            const hot_phi_qk4 = try a.alloc(u8, @as(usize, HOT_VOCAB_MAX) * kpack.QK4_TILE_BYTES);
            defer a.free(hot_phi_qk4);
            const hot_beta_f32 = try a.alloc(f32, HOT_VOCAB_MAX);
            defer a.free(hot_beta_f32);

            try foldTargetUnembed(
                a,
                target_gguf_path,
                t_hidden_out.asSlice(u16),
                t_hidden_bias.asSlice(u16),
                phi_qk4,
                beta_f32,
                w.hot_rank_host,
                hot_lm_head_qk4,
                hot_phi_qk4,
                hot_beta_f32,
            );
            try writer.addBytes("phi", UNPADDED_VOCAB, RANK, pack_cache.FORMAT_QK4_256, phi_qk4);
            try writer.addBytes("beta", 1, UNPADDED_VOCAB, FORMAT_F32, std.mem.sliceAsBytes(beta_f32));
            try writer.addBytes("hot_lm_head", HOT_VOCAB_MAX, HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, hot_lm_head_qk4);
            try writer.addBytes("hot_phi", HOT_VOCAB_MAX, RANK, pack_cache.FORMAT_QK4_256, hot_phi_qk4);
            try writer.addBytes("hot_beta", 1, HOT_VOCAB_MAX, FORMAT_F32, std.mem.sliceAsBytes(hot_beta_f32));
            try writer.addBytes("hot_ids", 1, HOT_VOCAB_MAX, FORMAT_U32, std.mem.sliceAsBytes(ranking.hot_ids));
        }

        var nb: [64]u8 = undefined;
        for (0..NUM_LAYERS) |li| {
            const rl = raw_layers[li];
            const f32_items = [_]struct { suf: []const u8, t: st.Tensor, k: u32 }{
                .{ .suf = "input_norm", .t = rl.input_norm, .k = HIDDEN_SIZE },
                .{ .suf = "post_norm", .t = rl.post_norm, .k = HIDDEN_SIZE },
                .{ .suf = "q_norm", .t = rl.q_norm, .k = HEAD_DIM },
                .{ .suf = "k_norm", .t = rl.k_norm, .k = HEAD_DIM },
                .{ .suf = "k_norm_ctx", .t = rl.k_norm_ctx, .k = HEAD_DIM },
            };
            for (f32_items) |it| {
                const b = try bf16TensorToF32Bytes(a, it.t);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, it.suf), 1, it.k, FORMAT_F32, b);
            }

            {
                const qkv_slices = [_][]align(1) const u16{ rl.q.asSlice(u16), rl.k.asSlice(u16), rl.v.asSlice(u16) };
                const qkv_rows = [_]usize{ Q_DIM, KV_DIM, KV_DIM };
                const b = try packBf16SlicesConcatToQk4_256(a, &qkv_slices, &qkv_rows, HIDDEN_SIZE);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, "qkv"), Q_DIM + 2 * KV_DIM, HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, b);
            }
            {
                const gu_slices = [_][]align(1) const u16{ rl.gate.asSlice(u16), rl.up.asSlice(u16) };
                const gu_rows = [_]usize{ INTER_SIZE, INTER_SIZE };
                const b = try packBf16SlicesConcatToQk4_256(a, &gu_slices, &gu_rows, HIDDEN_SIZE);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, "gate_up"), 2 * INTER_SIZE, HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, b);
            }

            const qk4_items = [_]struct { suf: []const u8, t: st.Tensor, n: u32, k: u32 }{
                .{ .suf = "k_ctx", .t = rl.k_ctx, .n = KV_DIM, .k = HIDDEN_SIZE },
                .{ .suf = "v_ctx", .t = rl.v_ctx, .n = KV_DIM, .k = HIDDEN_SIZE },
                .{ .suf = "o", .t = rl.o, .n = HIDDEN_SIZE, .k = Q_DIM },
                .{ .suf = "down", .t = rl.down, .n = HIDDEN_SIZE, .k = INTER_SIZE },
            };
            for (qk4_items) |it| {
                const b = try packBf16ToQk4_256(a, it.t, it.n, it.k);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, it.suf), it.n, it.k, pack_cache.FORMAT_QK4_256, b);
            }
        }

        if (!pack_cache.isDisabled()) {
            writer.saveToPath(cache_path, fp) catch {};
        }

        // Upload all packed items into one single DEVICE_LOCAL GPU buffer via streaming host staging.
        var total_bytes: usize = 0;
        for (writer.items.items) |it| {
            total_bytes += pack_cache.align4K(it.data.len);
        }
        const gpu_buf = try ctx.allocDeviceBuffer(total_bytes);
        w.weights_buf = gpu_buf;
        w.weight_bytes = total_bytes;

        const stage_len: usize = @min(total_bytes, 32 * 1024 * 1024);
        var staging: ?Buffer = null;
        defer if (staging) |sb| ctx.freeBuffer(sb);

        var cur_off: usize = 0;
        var map: std.StringHashMapUnmanaged(BufferRef) = .empty;
        defer map.deinit(a);
        try map.ensureTotalCapacity(a, @intCast(writer.items.items.len));

        for (writer.items.items) |it| {
            if (it.data.len > 0) {
                try uploadSliceToDevice(ctx, gpu_buf, cur_off, it.data, &staging, stage_len);
            }
            map.putAssumeCapacity(it.name, gpu_buf.view(cur_off));
            cur_off += pack_cache.align4K(it.data.len);
        }

        w.fuse_weight = map.get("fuse_weight").?;
        w.mask_embed = map.get("mask_embed").?;
        w.norm = map.get("norm").?;
        w.dflare_norm = map.get("dflare_norm").?;
        w.rnn_bias = map.get("rnn_bias").?;
        w.rnn_rec = map.get("rnn_rec").?;
        w.rnn_kappa = map.get("rnn_kappa").?;
        w.markov_w1 = map.get("markov_w1").?;
        w.phi = map.get("phi").?;
        w.beta = map.get("beta").?;
        w.hot_lm_head = map.get("hot_lm_head").?;
        w.hot_phi = map.get("hot_phi").?;
        w.hot_beta = map.get("hot_beta").?;
        w.hot_ids = map.get("hot_ids").?;
        for (0..NUM_LAYERS) |li| {
            const l = &w.layers[li];
            l.input_norm = map.get(fmtLayer(&nb, li, "input_norm")).?;
            l.post_norm = map.get(fmtLayer(&nb, li, "post_norm")).?;
            l.q_norm = map.get(fmtLayer(&nb, li, "q_norm")).?;
            l.k_norm = map.get(fmtLayer(&nb, li, "k_norm")).?;
            l.k_norm_ctx = map.get(fmtLayer(&nb, li, "k_norm_ctx")).?;
            l.qkv = map.get(fmtLayer(&nb, li, "qkv")).?;
            l.k_ctx = map.get(fmtLayer(&nb, li, "k_ctx")).?;
            l.v_ctx = map.get(fmtLayer(&nb, li, "v_ctx")).?;
            l.o = map.get(fmtLayer(&nb, li, "o")).?;
            l.gate_up = map.get(fmtLayer(&nb, li, "gate_up")).?;
            l.down = map.get(fmtLayer(&nb, li, "down")).?;
            l.deriveFusedViews();
        }

        return w;
    }
};

fn uploadSliceToDevice(
    ctx: *gpu.Context,
    dst: Buffer,
    dst_off: usize,
    src: []const u8,
    staging: *?Buffer,
    stage_len: usize,
) !void {
    if (dst.ptr != null and dst.host_cached) {
        @memcpy(dst.ptr.?[dst_off .. dst_off + src.len], src);
        return;
    }
    const sb = staging.* orelse blk: {
        const alloc_sb = try ctx.allocHostBuffer(stage_len);
        staging.* = alloc_sb;
        break :blk alloc_sb;
    };
    if (sb.ptr) |sptr| {
        var off: usize = 0;
        while (off < src.len) {
            const chunk = @min(src.len - off, sb.len);
            @memcpy(sptr[0..chunk], src[off .. off + chunk]);
            try ctx.copyFromHostStaging(dst, dst_off + off, sb, chunk);
            off += chunk;
        }
        return;
    }
    try ctx.upload(dst, dst_off, src);
}

fn resolveMtpPath(a: std.mem.Allocator, mtp_path: []const u8) ![]u8 {
    if (mtp_path.len >= 12 and std.ascii.eqlIgnoreCase(mtp_path[mtp_path.len - 12 ..], ".safetensors")) {
        return a.dupe(u8, mtp_path);
    }
    return std.fs.path.join(a, &.{ mtp_path, "mtp.safetensors" });
}

fn fmtLayer(buf: *[64]u8, li: usize, suf: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "l.{d}.{s}", .{ li, suf }) catch unreachable;
}

fn fmtCkpt(buf: *[96]u8, li: usize, suf: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suf }) catch unreachable;
}

const Pipelines = struct {
    ctx: *gpu.Context,
    prep_draft: Pipeline = .{},
    fuse_taps: Pipeline = .{},
    context_kv: Pipeline = .{},
    init_rows: Pipeline = .{},
    residual_norm: Pipeline = .{},
    block_qkv: Pipeline = .{},
    attention: Pipeline = .{},
    swiglu: Pipeline = .{},
    kappa: Pipeline = .{},
    recurrent: Pipeline = .{},
    logits_stage0: Pipeline = .{},
    logits_stage1: Pipeline = .{},

    fn compileOne(a: std.mem.Allocator, ctx: *gpu.Context, words: []u32, name: []const u8, wave32: bool) !Pipeline {
        defer a.free(words);
        return ctx.createPipeline(words, name, wave32);
    }

    fn compile(a: std.mem.Allocator, ctx: *gpu.Context) !Pipelines {
        var p = Pipelines{ .ctx = ctx };
        errdefer p.deinit();

        p.prep_draft = try compileOne(a, ctx, try kdsp.buildDsparkPrepDraft(a), "dspark_prep_draft", false);
        p.fuse_taps = try compileOne(a, ctx, try kdsp.buildDsparkFuseTaps(a), "dspark_fuse_taps", false);
        p.context_kv = try compileOne(a, ctx, try kdsp.buildDsparkContextKv(a), "dspark_context_kv", false);
        p.init_rows = try compileOne(a, ctx, try kdsp.buildDsparkInitRows(a), "dspark_init_rows", false);
        p.residual_norm = try compileOne(a, ctx, try kdsp.buildDsparkResidualNorm(a), "dspark_resid_norm", false);
        p.block_qkv = try compileOne(a, ctx, try kdsp.buildDsparkBlockQkv(a), "dspark_block_qkv", false);
        p.attention = try compileOne(a, ctx, try kdsp.buildDsparkAttention(a), "dspark_attention", true);
        p.swiglu = try compileOne(a, ctx, try kdsp.buildDsparkSwiglu(a), "dspark_swiglu", false);
        p.kappa = try compileOne(a, ctx, try kdsp.buildDsparkKappa(a), "dspark_kappa", false);
        p.recurrent = try compileOne(a, ctx, try kdsp.buildDsparkRecurrentStep(a), "dspark_recurrent", true);
        p.logits_stage0 = try compileOne(a, ctx, try kdsp.buildDsparkLogitsArgmaxStage0(a), "dspark_logits_s0", true);
        p.logits_stage1 = try compileOne(a, ctx, try kdsp.buildDsparkLogitsArgmaxStage1(a), "dspark_logits_s1", false);
        return p;
    }

    fn deinit(self: *Pipelines) void {
        self.ctx.destroyPipeline(self.prep_draft);
        self.ctx.destroyPipeline(self.fuse_taps);
        self.ctx.destroyPipeline(self.context_kv);
        self.ctx.destroyPipeline(self.init_rows);
        self.ctx.destroyPipeline(self.residual_norm);
        self.ctx.destroyPipeline(self.block_qkv);
        self.ctx.destroyPipeline(self.attention);
        self.ctx.destroyPipeline(self.swiglu);
        self.ctx.destroyPipeline(self.kappa);
        self.ctx.destroyPipeline(self.recurrent);
        self.ctx.destroyPipeline(self.logits_stage0);
        self.ctx.destroyPipeline(self.logits_stage1);
    }
};

pub const DSparkDrafter = struct {
    pub const Snapshot = struct {
        committed: u32 = 0,
        local_kv: Buffer = .{},
        global_k: Buffer = .{},
        global_v: Buffer = .{},
        global_pages: ?paged_kv.Snapshot = null,
        newest_f_buf: Buffer = .{},

        pub fn deinit(self: *Snapshot, ctx: *gpu.Context) void {
            ctx.freeBuffer(self.local_kv);
            ctx.freeBuffer(self.global_k);
            ctx.freeBuffer(self.global_v);
            if (self.global_pages) |*pages| pages.deinit();
            ctx.freeBuffer(self.newest_f_buf);
            self.* = .{};
        }
    };

    const INITIAL_GLOBAL_RING: u32 = 32768;

    a: std.mem.Allocator,
    ctx: *gpu.Context,
    w: DrafterWeights,
    p: Pipelines,
    max_context: u32,
    use_wmma: bool,
    dspark_split_k: u32 = 2,
    draft_vocab_limit: u32 = 0,
    vocab_mode: VocabMode = .{ .hot = DEFAULT_HOT_VOCAB },
    hot_force: bool = false,
    hot_active: bool = false,
    committed: u32 = 0,
    rings: [NUM_LAYERS]u32,
    global_pages: ?*paged_kv.Pool = null,
    newest_f_off: usize = 0,

    kv_cache_bufs: [NUM_LAYERS * 2]Buffer = @splat(.{}),
    ctx_k: [NUM_LAYERS]BufferRef = @splat(.{}),
    ctx_v: [NUM_LAYERS]BufferRef = @splat(.{}),

    scratch_buf: Buffer = .{},
    tok_id_buf: Buffer = .{},
    state_buf_0: Buffer = .{},
    state_buf_1: Buffer = .{},
    reach_buf: Buffer = .{},
    held_buf: Buffer = .{},
    probs_buf: Buffer = .{},

    abs_fused: BufferRef = .{},
    abs_x_f16: BufferRef = .{},
    abs_k_raw: BufferRef = .{},
    abs_v_raw: BufferRef = .{},
    newest_f: BufferRef = .{},
    anchor: BufferRef = .{},
    x_ref: BufferRef = .{},
    resid: BufferRef = .{},
    next_resid: BufferRef = .{},
    x_norm: BufferRef = .{},
    y_ref: BufferRef = .{},
    x_f16: BufferRef = .{},
    q_raw: BufferRef = .{},
    k_raw: BufferRef = .{},
    v_raw: BufferRef = .{},
    q_f16: BufferRef = .{},
    k_f16: BufferRef = .{},
    v_f16: BufferRef = .{},
    attn_out: BufferRef = .{},
    gate_ref: BufferRef = .{},
    up_ref: BufferRef = .{},
    act_ref: BufferRef = .{},
    splitk_ref: BufferRef = .{},
    base_ref: BufferRef = .{},
    kappa_ref: BufferRef = .{},
    lambda_ref: BufferRef = .{},
    stats_buf: BufferRef = .{},

    pub fn init(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        mtp_path: []const u8,
        target_gguf_path: []const u8,
        max_context: u32,
        use_wmma: bool,
    ) !DSparkDrafter {
        const eff_ctx: u32 = @max(max_context, 1);
        var w = try DrafterWeights.load(a, ctx, mtp_path, target_gguf_path);
        errdefer w.deinit();

        var p = try Pipelines.compile(a, ctx);
        errdefer p.deinit();

        const sparse = if (os.getEnv("VULKAN_TF_INK2_PAGED_KV")) |setting| std.mem.eql(u8, setting, "1") else false;
        const global_pages = if (sparse) try paged_kv.Pool.create(a, ctx, 2, 1, KV_DIM * 2, eff_ctx) else null;
        errdefer if (global_pages) |pool| pool.destroy();
        const rings = [NUM_LAYERS]u32{
            @min(eff_ctx, SWA_WINDOW),
            if (global_pages) |pool| pool.ring() else @min(eff_ctx, INITIAL_GLOBAL_RING),
            @min(eff_ctx, SWA_WINDOW),
        };

        var kv_cache_bufs: [NUM_LAYERS * 2]Buffer = @splat(.{});
        var kv_alloc_count: usize = 0;
        errdefer {
            for (0..kv_alloc_count) |ki| {
                if (global_pages == null or ki / 2 != 1) ctx.freeBuffer(kv_cache_bufs[ki]);
            }
        }
        var ctx_k: [NUM_LAYERS]BufferRef = undefined;
        var ctx_v: [NUM_LAYERS]BufferRef = undefined;
        for (0..NUM_LAYERS) |li| {
            const bytes: usize = align256(@as(usize, rings[li]) * @as(usize, KV_DIM) * 2);
            const pool = if (li == 1) global_pages else null;
            const kb = if (pool) |pg| pg.buffers[0] else try ctx.allocDeviceBuffer(bytes);
            kv_cache_bufs[li * 2 + 0] = kb;
            kv_alloc_count += 1;
            const vb = if (pool) |pg| pg.buffers[1] else try ctx.allocDeviceBuffer(bytes);
            kv_cache_bufs[li * 2 + 1] = vb;
            kv_alloc_count += 1;
            ctx_k[li] = kb.view(0);
            ctx_v[li] = vb.view(0);
        }

        const tok_id_buf = try ctx.allocDeviceBuffer(256);
        errdefer ctx.freeBuffer(tok_id_buf);
        const state_buf_0 = try ctx.allocDeviceBuffer(align256(@as(usize, RANK) * 4));
        errdefer ctx.freeBuffer(state_buf_0);
        const state_buf_1 = try ctx.allocDeviceBuffer(align256(@as(usize, RANK) * 4));
        errdefer ctx.freeBuffer(state_buf_1);
        const reach_buf = try ctx.allocDeviceBuffer(256);
        errdefer ctx.freeBuffer(reach_buf);
        const held_buf = try ctx.allocHostBuffer(256);
        errdefer ctx.freeBuffer(held_buf);
        const probs_buf = try ctx.allocHostBuffer(256);
        errdefer ctx.freeBuffer(probs_buf);

        const layout = computeScratchLayout();
        const scratch_buf = try ctx.allocDeviceBuffer(layout.total_bytes);
        errdefer ctx.freeBuffer(scratch_buf);

        const vocab_mode = parseDraftVocabMode(os.getEnv("VULKAN_TF_DSPARK_VOCAB"));
        const hot_force = parseHotForce(os.getEnv("VULKAN_TF_DSPARK_HOT_FORCE"));
        const dspark_split_k = parseDsparkSplitK(os.getEnv("VULKAN_TF_DSPARK_SK"));
        const draft_vocab_limit: u32 = switch (vocab_mode) {
            .prefix => |pref| pref,
            .full, .hot => 0,
        };
        const hot_active = (vocab_mode == .hot) and w.hasHotTables();

        return .{
            .a = a,
            .ctx = ctx,
            .w = w,
            .p = p,
            .max_context = eff_ctx,
            .use_wmma = use_wmma and ctx.caps.has_wmma_fp16_f32,
            .dspark_split_k = dspark_split_k,
            .draft_vocab_limit = draft_vocab_limit,
            .vocab_mode = vocab_mode,
            .hot_force = hot_force,
            .hot_active = hot_active,
            .rings = rings,
            .global_pages = global_pages,
            .newest_f_off = layout.newest_f,
            .kv_cache_bufs = kv_cache_bufs,
            .ctx_k = ctx_k,
            .ctx_v = ctx_v,
            .scratch_buf = scratch_buf,
            .tok_id_buf = tok_id_buf,
            .state_buf_0 = state_buf_0,
            .state_buf_1 = state_buf_1,
            .reach_buf = reach_buf,
            .held_buf = held_buf,
            .probs_buf = probs_buf,
            .abs_fused = scratch_buf.view(layout.abs_fused),
            .abs_x_f16 = scratch_buf.view(layout.abs_x_f16),
            .abs_k_raw = scratch_buf.view(layout.abs_k_raw),
            .abs_v_raw = scratch_buf.view(layout.abs_v_raw),
            .newest_f = scratch_buf.view(layout.newest_f),
            .anchor = scratch_buf.view(layout.anchor),
            .x_ref = scratch_buf.view(layout.x),
            .resid = scratch_buf.view(layout.resid),
            .next_resid = scratch_buf.view(layout.next_resid),
            .x_norm = scratch_buf.view(layout.x_norm),
            .y_ref = scratch_buf.view(layout.y),
            .x_f16 = scratch_buf.view(layout.x_f16),
            .q_raw = scratch_buf.view(layout.q_raw),
            .k_raw = scratch_buf.view(layout.k_raw),
            .v_raw = scratch_buf.view(layout.v_raw),
            .q_f16 = scratch_buf.view(layout.q_f16),
            .k_f16 = scratch_buf.view(layout.k_f16),
            .v_f16 = scratch_buf.view(layout.v_f16),
            .attn_out = scratch_buf.view(layout.attn_out),
            .gate_ref = scratch_buf.view(layout.gate),
            .up_ref = scratch_buf.view(layout.up),
            .act_ref = scratch_buf.view(layout.act),
            .splitk_ref = scratch_buf.view(layout.splitk),
            .base_ref = scratch_buf.view(layout.base),
            .kappa_ref = scratch_buf.view(layout.kappa),
            .lambda_ref = scratch_buf.view(layout.lambda),
            .stats_buf = scratch_buf.view(layout.stats),
        };
    }

    pub fn deinit(self: *DSparkDrafter) void {
        self.ctx.freeBuffer(self.scratch_buf);
        self.ctx.freeBuffer(self.probs_buf);
        self.ctx.freeBuffer(self.held_buf);
        self.ctx.freeBuffer(self.reach_buf);
        self.ctx.freeBuffer(self.state_buf_1);
        self.ctx.freeBuffer(self.state_buf_0);
        self.ctx.freeBuffer(self.tok_id_buf);
        for (self.kv_cache_bufs, 0..) |buffer, i| {
            if (self.global_pages == null or i / 2 != 1) self.ctx.freeBuffer(buffer);
        }
        if (self.global_pages) |pool| pool.destroy();
        self.p.deinit();
        self.w.deinit();
    }

    pub fn reset(self: *DSparkDrafter) void {
        self.committed = 0;
        self.hot_active = (self.vocab_mode == .hot) and self.w.hasHotTables();
    }

    pub fn ensureCapacity(self: *DSparkDrafter, need_pos: u32) !void {
        if (need_pos > self.max_context) return error.OutOfMemory;
        if (self.global_pages) |pool| return pool.prepareWrite(self.committed, need_pos);
        if (need_pos <= self.rings[1]) return;
        var new_ring: u32 = @max(self.rings[1], 1);
        while (new_ring < need_pos) {
            const next = @as(u64, new_ring) * 2;
            new_ring = @intCast(@min(next, @as(u64, self.max_context)));
        }
        const bytes: usize = align256(@as(usize, new_ring) * @as(usize, KV_DIM) * 2);
        const new_k = try self.ctx.allocDeviceBuffer(bytes);
        errdefer self.ctx.freeBuffer(new_k);
        const new_v = try self.ctx.allocDeviceBuffer(bytes);
        errdefer self.ctx.freeBuffer(new_v);

        if (self.committed > 0) {
            const copy_bytes: u64 = @as(u64, self.committed) * @as(u64, KV_DIM) * 2;
            const cb = self.ctx.beginCommandBuffer();
            cb.copyBuffer(new_k, 0, self.kv_cache_bufs[2], 0, copy_bytes);
            cb.copyBuffer(new_v, 0, self.kv_cache_bufs[3], 0, copy_bytes);
            try cb.commit();
            try self.ctx.waitIdle();
        }
        self.ctx.freeBuffer(self.kv_cache_bufs[2]);
        self.ctx.freeBuffer(self.kv_cache_bufs[3]);
        self.kv_cache_bufs[2] = new_k;
        self.kv_cache_bufs[3] = new_v;
        self.ctx_k[1] = new_k.view(0);
        self.ctx_v[1] = new_v.view(0);
        self.rings[1] = new_ring;
    }

    pub fn saveSnapshot(self: *const DSparkDrafter, cb: gpu.CommandBuffer) !Snapshot {
        const l0_bytes: usize = align256(@as(usize, self.rings[0]) * @as(usize, KV_DIM) * 2);
        const l2_bytes: usize = align256(@as(usize, self.rings[2]) * @as(usize, KV_DIM) * 2);
        const local_total: usize = 2 * l0_bytes + 2 * l2_bytes;
        const g_bytes: usize = align256(@max(@as(usize, self.committed), 1) * @as(usize, KV_DIM) * 2);
        const nf_bytes: usize = align256(@as(usize, HIDDEN_SIZE) * 4);

        const local_kv = try self.ctx.allocDeviceBuffer(local_total);
        errdefer self.ctx.freeBuffer(local_kv);
        var global_pages = if (self.committed > 0 and self.global_pages != null)
            try self.global_pages.?.snapshot(self.committed)
        else
            null;
        errdefer if (global_pages) |*pages| pages.deinit();
        const global_k = if (global_pages == null) try self.ctx.allocDeviceBuffer(g_bytes) else Buffer{};
        errdefer self.ctx.freeBuffer(global_k);
        const global_v = if (global_pages == null) try self.ctx.allocDeviceBuffer(g_bytes) else Buffer{};
        errdefer self.ctx.freeBuffer(global_v);
        const newest_f_buf = try self.ctx.allocDeviceBuffer(nf_bytes);
        errdefer self.ctx.freeBuffer(newest_f_buf);

        cb.copyBuffer(local_kv, 0, self.kv_cache_bufs[0], 0, l0_bytes);
        cb.copyBuffer(local_kv, l0_bytes, self.kv_cache_bufs[1], 0, l0_bytes);
        cb.copyBuffer(local_kv, 2 * l0_bytes, self.kv_cache_bufs[4], 0, l2_bytes);
        cb.copyBuffer(local_kv, 2 * l0_bytes + l2_bytes, self.kv_cache_bufs[5], 0, l2_bytes);
        if (self.committed > 0 and global_pages == null) {
            const copy_g: u64 = @as(u64, self.committed) * @as(u64, KV_DIM) * 2;
            cb.copyBuffer(global_k, 0, self.kv_cache_bufs[2], 0, copy_g);
            cb.copyBuffer(global_v, 0, self.kv_cache_bufs[3], 0, copy_g);
        }
        cb.copyBuffer(newest_f_buf, 0, self.scratch_buf, self.newest_f_off, @as(u64, HIDDEN_SIZE) * 4);

        return .{
            .committed = self.committed,
            .local_kv = local_kv,
            .global_k = global_k,
            .global_v = global_v,
            .global_pages = global_pages,
            .newest_f_buf = newest_f_buf,
        };
    }

    pub fn snapshotFingerprint(self: *const DSparkDrafter) u64 {
        return self.w.fingerprint;
    }

    pub fn snapshotBufferSizes(self: *const DSparkDrafter, committed: u32) [4]usize {
        const l0 = align256(@as(usize, self.rings[0]) * @as(usize, KV_DIM) * 2);
        const l2 = align256(@as(usize, self.rings[2]) * @as(usize, KV_DIM) * 2);
        const global = align256(@max(@as(usize, committed), 1) * @as(usize, KV_DIM) * 2);
        return .{ 2 * l0 + 2 * l2, global, global, align256(@as(usize, HIDDEN_SIZE) * 4) };
    }

    pub fn prepareSnapshotRestore(self: *DSparkDrafter, snap: *const Snapshot) !void {
        if (self.global_pages) |pool| {
            if (snap.global_pages) |*saved| {
                try pool.restore(saved);
            } else {
                try pool.prepareWrite(0, snap.committed);
            }
        } else {
            try self.ensureCapacity(snap.committed);
        }
    }

    pub fn retainRestoredPages(self: *DSparkDrafter, snap: *Snapshot) !void {
        if (self.global_pages) |pool| {
            if (snap.committed == 0) return;
            snap.global_pages = try pool.snapshot(snap.committed);
            self.ctx.freeBuffer(snap.global_k);
            self.ctx.freeBuffer(snap.global_v);
            snap.global_k = .{};
            snap.global_v = .{};
        }
    }

    pub fn restoreSnapshot(self: *DSparkDrafter, cb: gpu.CommandBuffer, snap: *const Snapshot) void {
        const l0_bytes: usize = align256(@as(usize, self.rings[0]) * @as(usize, KV_DIM) * 2);
        const l2_bytes: usize = align256(@as(usize, self.rings[2]) * @as(usize, KV_DIM) * 2);
        cb.copyBuffer(self.kv_cache_bufs[0], 0, snap.local_kv, 0, l0_bytes);
        cb.copyBuffer(self.kv_cache_bufs[1], 0, snap.local_kv, l0_bytes, l0_bytes);
        cb.copyBuffer(self.kv_cache_bufs[4], 0, snap.local_kv, 2 * l0_bytes, l2_bytes);
        cb.copyBuffer(self.kv_cache_bufs[5], 0, snap.local_kv, 2 * l0_bytes + l2_bytes, l2_bytes);
        if (snap.committed > 0 and snap.global_pages == null) {
            const copy_g: u64 = @as(u64, snap.committed) * @as(u64, KV_DIM) * 2;
            cb.copyBuffer(self.kv_cache_bufs[2], 0, snap.global_k, 0, copy_g);
            cb.copyBuffer(self.kv_cache_bufs[3], 0, snap.global_v, 0, copy_g);
        }
        cb.copyBuffer(self.scratch_buf, self.newest_f_off, snap.newest_f_buf, 0, @as(u64, HIDDEN_SIZE) * 4);
        self.committed = snap.committed;
    }

    pub fn setDraftVocabLimit(self: *DSparkDrafter, limit: u32) void {
        const clamped: u32 = if (limit == 0) 0 else @max(limit, MIN_DRAFT_VOCAB);
        self.draft_vocab_limit = clamped;
        if (clamped == 0) {
            self.vocab_mode = .full;
            self.hot_active = false;
        } else if (clamped <= HOT_VOCAB_MAX and self.w.hasHotTables()) {
            self.vocab_mode = .{ .hot = clamped };
            self.hot_active = true;
        } else if (clamped >= UNPADDED_VOCAB) {
            self.vocab_mode = .full;
            self.hot_active = false;
        } else {
            self.vocab_mode = .{ .prefix = clamped };
            self.hot_active = false;
        }
    }

    pub fn configureForPrompt(self: *DSparkDrafter, prompt_ids: []const u32) void {
        switch (self.vocab_mode) {
            .hot => |k| {
                if (self.w.hot_ids.gpu_addr == 0 or self.w.hot_rank_host.len < UNPADDED_VOCAB) {
                    self.hot_active = false;
                    return;
                }
                if (self.hot_force or prompt_ids.len == 0) {
                    self.hot_active = true;
                    return;
                }
                const eff_k: u32 = @min(@max(k, MIN_DRAFT_VOCAB), HOT_VOCAB_MAX);
                var hits: u64 = 0;
                for (prompt_ids) |tok| {
                    if (tok < self.w.hot_rank_host.len and self.w.hot_rank_host[tok] < eff_k) {
                        hits += 1;
                    }
                }
                const total: u64 = @intCast(prompt_ids.len);
                self.hot_active = (hits * 4 >= total * 3);
            },
            .full, .prefix => {
                self.hot_active = false;
            },
        }
    }

    pub fn isHotVocabActive(self: *const DSparkDrafter) bool {
        return self.hot_active and (self.vocab_mode == .hot) and self.w.hasHotTables();
    }

    pub fn activeDraftVocab(self: *const DSparkDrafter, unpadded_vocab: u32) u32 {
        const full: u32 = @min(unpadded_vocab, UNPADDED_VOCAB);
        if (full == 0) return 0;
        switch (self.vocab_mode) {
            .full => return full,
            .hot => |k| {
                if (self.isHotVocabActive()) {
                    const eff_k: u32 = @min(@max(k, MIN_DRAFT_VOCAB), HOT_VOCAB_MAX);
                    return @min(full, eff_k);
                }
                return full;
            },
            .prefix => |p| return effectiveDraftVocab(unpadded_vocab, p),
        }
    }

    pub fn stats(self: *const DSparkDrafter) Stats {
        return .{
            .weight_bytes = self.w.weight_bytes,
            .cache_hit = self.w.cache_hit,
            .max_context = self.max_context,
            .committed = self.committed,
        };
    }

    fn dispatchF32ToF16(enc: *gpu.Encoder, target: TargetRefs, src_ref: BufferRef, dst_ref: BufferRef, n_elems: u32) void {
        enc.setPipeline(target.f32_to_f16);
        enc.setRef(src_ref, 0);
        enc.setRef(dst_ref, 1);
        enc.setU32Pair(n_elems, 0, 2);
        enc.dispatchGroups(ceilDiv(n_elems, kops.conv_elems_per_wg), 1, 1);
    }

    fn dispatchGemvRows(
        enc: *gpu.Encoder,
        target: TargetRefs,
        x_ref: BufferRef,
        w_ref: BufferRef,
        y_ref: BufferRef,
        rows: u32,
        k: u32,
        n: u32,
    ) void {
        enc.setPipeline(target.gemv_qk4);
        for (0..rows) |r| {
            enc.setRef(x_ref.at(r * @as(usize, k) * 4), 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref.at(r * @as(usize, n) * 4), 2);
            enc.setU32Pair(k, n, 3);
            enc.dispatchGroups(ceilDiv(n, kpack.QK4_ROWS_PER_WG), 1, 1);
        }
    }

    const DenseJob = struct {
        w_ref: BufferRef,
        y_ref: BufferRef,
        n: u32,
        split_k: u32,
    };

    fn dispatchDenseGroupF16(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        target: TargetRefs,
        x_f16_ref: BufferRef,
        rows: u32,
        k: u32,
        jobs: []const DenseJob,
    ) void {
        const Pending = struct { sk_off: usize, y_ref: BufferRef, total_elems: u32, sk: u32 };
        var pend: [8]Pending = undefined;
        var n_pend: usize = 0;
        var sk_off: usize = 0;

        for (jobs) |jb| {
            const want_sk: u32 = if (rows <= 16 and target.gemm_wmma_qk4_m16 != null and target.split_k_reduce != null) jb.split_k else 1;
            const need_bytes: usize = align256(@as(usize, rows) * @as(usize, jb.n) * @as(usize, want_sk) * 4);
            if (want_sk > 1 and sk_off + need_bytes <= SPLITK_BUF_BYTES and n_pend < pend.len) {
                enc.setPipeline(target.gemm_wmma_qk4_m16.?);
                enc.setRef(x_f16_ref, 0);
                enc.setRef(jb.w_ref, 1);
                enc.setRef(self.splitk_ref.at(sk_off), 2);
                enc.setU32Pair(rows, jb.n, 3);
                enc.setU32Pair(k, want_sk, 4);
                enc.dispatchGroups(ceilDiv(jb.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), want_sk);
                pend[n_pend] = .{ .sk_off = sk_off, .y_ref = jb.y_ref, .total_elems = rows * jb.n, .sk = want_sk };
                n_pend += 1;
                sk_off += need_bytes;
            } else if (rows <= 16 and target.gemm_wmma_qk4_m16 != null) {
                enc.setPipeline(target.gemm_wmma_qk4_m16.?);
                enc.setRef(x_f16_ref, 0);
                enc.setRef(jb.w_ref, 1);
                enc.setRef(jb.y_ref, 2);
                enc.setU32Pair(rows, jb.n, 3);
                enc.setU32Pair(k, 1, 4);
                enc.dispatchGroups(ceilDiv(jb.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
            } else if (target.gemm_wmma_qk4 != null) {
                enc.setPipeline(target.gemm_wmma_qk4.?);
                enc.setRef(x_f16_ref, 0);
                enc.setRef(jb.w_ref, 1);
                enc.setRef(jb.y_ref, 2);
                enc.setU32Pair(rows, jb.n, 3);
                enc.setU32Pair(k, 0, 4);
                enc.dispatchGroups(ceilDiv(jb.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
            } else {
                enc.setPipeline(target.gemm_wmma_qk4_m16.?);
                enc.setRef(x_f16_ref, 0);
                enc.setRef(jb.w_ref, 1);
                enc.setRef(jb.y_ref, 2);
                enc.setU32Pair(rows, jb.n, 3);
                enc.setU32Pair(k, 1, 4);
                enc.dispatchGroups(ceilDiv(jb.n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
            }
        }
        enc.barrier();

        if (n_pend > 0) {
            enc.setPipeline(target.split_k_reduce.?);
            for (pend[0..n_pend]) |pd| {
                enc.setRef(self.splitk_ref.at(pd.sk_off), 0);
                enc.setRef(pd.y_ref, 1);
                enc.setU32Pair(pd.total_elems, pd.sk, 2);
                enc.dispatchGroups(ceilDiv(pd.total_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
            }
            enc.barrier();
        }
    }

    fn dispatchDenseGroup(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        target: TargetRefs,
        x_f32_ref: BufferRef,
        rows: u32,
        k: u32,
        jobs: []const DenseJob,
    ) void {
        const allow_wmma = self.use_wmma and target.use_wmma and rows >= 2 and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        if (!allow_wmma) {
            for (jobs) |jb| {
                dispatchGemvRows(enc, target, x_f32_ref, jb.w_ref, jb.y_ref, rows, k, jb.n);
            }
            enc.barrier();
            return;
        }

        dispatchF32ToF16(enc, target, x_f32_ref, self.x_f16, rows * k);
        enc.barrier();
        self.dispatchDenseGroupF16(enc, target, self.x_f16, rows, k, jobs);
    }

    const AbsorbSplitK = struct {
        active: bool = false,
        sk_stride: usize = 0,
        eff_sk: u32 = 1,
    };

    fn dispatchAbsorbFuseTaps(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        taps_cur: gpu.BufferRef,
        chunk: u32,
        is_last: bool,
        allow_wmma: bool,
    ) void {
        enc.setPipeline(self.p.fuse_taps);
        enc.setRef(taps_cur, 0);
        enc.setRef(self.w.fuse_weight, 1);
        enc.setRef(self.w.dflare_norm, 2);
        enc.setRef(if (allow_wmma) self.abs_x_f16 else self.abs_fused, 3);
        enc.setAddr(if (is_last) self.newest_f.gpu_addr else 0, 4);
        enc.setU32Pair(chunk, if (allow_wmma) (chunk | kdsp.FUSE_TAPS_OUT_F16_BIT) else chunk, 5);
        enc.dispatchGroups(4 * chunk, 1, 1);
    }

    fn dispatchAbsorbKvProj(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        target: TargetRefs,
        chunk: u32,
        allow_wmma: bool,
    ) AbsorbSplitK {
        const c_stride_f32: usize = @as(usize, chunk) * @as(usize, HIDDEN_SIZE) * 4;
        const c_stride_f16: usize = @as(usize, chunk) * @as(usize, HIDDEN_SIZE) * 2;
        const kv_stride_f32: usize = @as(usize, chunk) * @as(usize, KV_DIM) * 4;

        if (!allow_wmma) {
            for (0..NUM_LAYERS) |li| {
                const c_ref = self.abs_fused.at(li * c_stride_f32);
                const kr_ref = self.abs_k_raw.at(li * kv_stride_f32);
                const vr_ref = self.abs_v_raw.at(li * kv_stride_f32);
                dispatchGemvRows(enc, target, c_ref, self.w.layers[li].k_ctx, kr_ref, chunk, HIDDEN_SIZE, KV_DIM);
                dispatchGemvRows(enc, target, c_ref, self.w.layers[li].v_ctx, vr_ref, chunk, HIDDEN_SIZE, KV_DIM);
            }
            return .{};
        }

        if (target.gemm_wmma_qk4 != null and (chunk > 16 or target.gemm_wmma_qk4_m16 == null)) {
            enc.setPipeline(target.gemm_wmma_qk4.?);
            const gx = ceilDiv(KV_DIM, kpack.WMMA_TILE_N);
            const gy = ceilDiv(chunk, kpack.WMMA_TILE_M);
            for (0..NUM_LAYERS) |li| {
                const x_ref = self.abs_x_f16.at(li * c_stride_f16);
                enc.setRef(x_ref, 0);
                enc.setRef(self.w.layers[li].k_ctx, 1);
                enc.setRef(self.abs_k_raw.at(li * kv_stride_f32), 2);
                enc.setU32Pair(chunk, KV_DIM, 3);
                enc.setU32Pair(HIDDEN_SIZE, 0, 4);
                enc.dispatchGroups(gx, gy, 1);

                enc.setRef(x_ref, 0);
                enc.setRef(self.w.layers[li].v_ctx, 1);
                enc.setRef(self.abs_v_raw.at(li * kv_stride_f32), 2);
                enc.setU32Pair(chunk, KV_DIM, 3);
                enc.setU32Pair(HIDDEN_SIZE, 0, 4);
                enc.dispatchGroups(gx, gy, 1);
            }
            return .{};
        }

        const use_sk = (chunk <= 16 and target.split_k_reduce != null);
        const sk: u32 = if (use_sk) 2 else 1;
        const gx = ceilDiv(KV_DIM, kpack.WMMA_TILE_N);
        const gy = ceilDiv(chunk, kpack.WMMA_M16_TILE_M);
        const sk_stride = align256(@as(usize, chunk) * @as(usize, KV_DIM) * @as(usize, sk) * 4);
        const fits_sk = use_sk and (6 * sk_stride <= SPLITK_BUF_BYTES);
        const eff_sk: u32 = if (fits_sk) sk else 1;

        enc.setPipeline(target.gemm_wmma_qk4_m16.?);
        for (0..NUM_LAYERS) |li| {
            const x_ref = self.abs_x_f16.at(li * c_stride_f16);
            const k_dst = if (fits_sk) self.splitk_ref.at((li * 2 + 0) * sk_stride) else self.abs_k_raw.at(li * kv_stride_f32);
            const v_dst = if (fits_sk) self.splitk_ref.at((li * 2 + 1) * sk_stride) else self.abs_v_raw.at(li * kv_stride_f32);

            enc.setRef(x_ref, 0);
            enc.setRef(self.w.layers[li].k_ctx, 1);
            enc.setRef(k_dst, 2);
            enc.setU32Pair(chunk, KV_DIM, 3);
            enc.setU32Pair(HIDDEN_SIZE, eff_sk, 4);
            enc.dispatchGroups(gx, gy, eff_sk);

            enc.setRef(x_ref, 0);
            enc.setRef(self.w.layers[li].v_ctx, 1);
            enc.setRef(v_dst, 2);
            enc.setU32Pair(chunk, KV_DIM, 3);
            enc.setU32Pair(HIDDEN_SIZE, eff_sk, 4);
            enc.dispatchGroups(gx, gy, eff_sk);
        }
        return .{ .active = fits_sk, .sk_stride = sk_stride, .eff_sk = eff_sk };
    }

    fn dispatchAbsorbSplitKReduce(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        target: TargetRefs,
        chunk: u32,
        sk_info: AbsorbSplitK,
    ) void {
        const kv_stride_f32: usize = @as(usize, chunk) * @as(usize, KV_DIM) * 4;
        const total_elems = chunk * KV_DIM;
        const rgx = ceilDiv(total_elems, kpack.SPLITK_REDUCE_WG_SIZE);
        enc.setPipeline(target.split_k_reduce.?);
        for (0..NUM_LAYERS) |li| {
            enc.setRef(self.splitk_ref.at((li * 2 + 0) * sk_info.sk_stride), 0);
            enc.setRef(self.abs_k_raw.at(li * kv_stride_f32), 1);
            enc.setU32Pair(total_elems, sk_info.eff_sk, 2);
            enc.dispatchGroups(rgx, 1, 1);

            enc.setRef(self.splitk_ref.at((li * 2 + 1) * sk_info.sk_stride), 0);
            enc.setRef(self.abs_v_raw.at(li * kv_stride_f32), 1);
            enc.setU32Pair(total_elems, sk_info.eff_sk, 2);
            enc.dispatchGroups(rgx, 1, 1);
        }
    }

    fn dispatchAbsorbContextKv(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        base_pos: u32,
        chunk: u32,
    ) void {
        const kv_stride_f32: usize = @as(usize, chunk) * @as(usize, KV_DIM) * 4;
        enc.setPipeline(self.p.context_kv);
        for (0..NUM_LAYERS) |li| {
            enc.setRef(self.abs_k_raw.at(li * kv_stride_f32), 0);
            enc.setRef(self.abs_v_raw.at(li * kv_stride_f32), 1);
            enc.setRef(self.w.layers[li].k_norm_ctx, 2);
            enc.setRef(self.ctx_k[li], 3);
            enc.setRef(self.ctx_v[li], 4);
            enc.setU32Pair(base_pos, chunk, 5);
            enc.setU32Pair(self.rings[li], 0, 6);
            enc.dispatchGroups(chunk * kdsp.NUM_KV_HEADS, 1, 1);
        }
    }

    pub fn absorb(
        self: *DSparkDrafter,
        enc: *gpu.Encoder,
        taps_ref: gpu.BufferRef,
        start_pos: u32,
        rows: u32,
        target: TargetRefs,
    ) void {
        if (rows == 0) return;
        const tap_row_bytes: usize = 4 * @as(usize, HIDDEN_SIZE) * 4;
        var off: u32 = 0;

        while (off < rows) {
            const chunk: u32 = @min(rows - off, ABSORB_CHUNK);
            const is_last = (off + chunk == rows);
            const taps_cur = taps_ref.at(@as(usize, off) * tap_row_bytes);
            const allow_wmma = self.use_wmma and target.use_wmma and chunk >= 2 and
                (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);

            self.dispatchAbsorbFuseTaps(enc, taps_cur, chunk, is_last, allow_wmma);
            enc.barrier();

            const sk_info = self.dispatchAbsorbKvProj(enc, target, chunk, allow_wmma);
            enc.barrier();

            if (sk_info.active) {
                self.dispatchAbsorbSplitKReduce(enc, target, chunk, sk_info);
                enc.barrier();
            }

            self.dispatchAbsorbContextKv(enc, start_pos + off, chunk);
            enc.barrier();

            off += chunk;
        }
        self.committed = start_pos + rows;
    }

    fn dispatchPrepDraft(self: *const DSparkDrafter, enc: *gpu.Encoder, anchor_tok: u32, reach_thresh: f32) void {
        const eff_thresh: f32 = if (std.math.isFinite(reach_thresh) and reach_thresh > 0.0)
            reach_thresh
        else
            kdsp.REACH_EARLY_EXIT_THRESH_F32;
        const thresh_bits: u32 = if (eff_thresh == kdsp.REACH_EARLY_EXIT_THRESH_F32) 0 else @bitCast(eff_thresh);
        enc.setPipeline(self.p.prep_draft);
        enc.setBuffer(self.tok_id_buf, 0, 0);
        enc.setBuffer(self.held_buf, 0, 1);
        enc.setBuffer(self.state_buf_0, 0, 2);
        enc.setBuffer(self.reach_buf, 0, 3);
        enc.setU32Pair(anchor_tok, thresh_bits, 4);
        enc.dispatchGroups(1, 1, 1);
    }

    fn dispatchEmbedNorm(self: *const DSparkDrafter, enc: *gpu.Encoder, target: TargetRefs) void {
        enc.setPipeline(target.embed_norm_pipe);
        enc.setBuffer(self.tok_id_buf, 0, 0);
        enc.setRef(target.token_embd, 1);
        enc.setRef(target.embed_norm, 2);
        enc.setRef(self.anchor, 3);
        enc.setU32Pair(1, HIDDEN_SIZE, 4);
        enc.dispatchGroups(1, 1, 1);
    }

    fn dispatchInitRows(self: *const DSparkDrafter, enc: *gpu.Encoder) void {
        enc.setPipeline(self.p.init_rows);
        enc.setRef(self.anchor, 0);
        enc.setRef(self.w.mask_embed, 1);
        enc.setRef(self.x_ref, 2);
        enc.setU32Pair(HIDDEN_SIZE, 0, 3);
        enc.dispatchGroups(BLOCK_ROWS, 1, 1);
    }

    fn dispatchInitResidualNorm(self: *const DSparkDrafter, enc: *gpu.Encoder, draft_wmma: bool) void {
        const init_flags: u32 = if (draft_wmma)
            (kdsp.RESID_NORM_FLAG_INIT | kdsp.RESID_NORM_FLAG_OUT_F16)
        else
            kdsp.RESID_NORM_FLAG_INIT;
        enc.setPipeline(self.p.residual_norm);
        enc.setRef(self.x_ref, 0);
        enc.setRef(self.resid, 1);
        enc.setRef(self.w.layers[0].input_norm, 2);
        enc.setRef(self.resid, 3);
        enc.setRef(if (draft_wmma) self.x_f16 else self.x_norm, 4);
        enc.setU32Pair(BLOCK_ROWS, init_flags, 5);
        enc.dispatchGroups(BLOCK_ROWS, 1, 1);
    }

    fn dispatchKappa(self: *const DSparkDrafter, enc: *gpu.Encoder, d: u32) void {
        enc.setPipeline(self.p.kappa);
        enc.setRef(self.x_norm, 0);
        enc.setRef(self.newest_f, 1);
        enc.setRef(self.w.rnn_kappa, 2);
        enc.setRef(self.w.rnn_bias, 3);
        enc.setRef(self.kappa_ref, 4);
        enc.setU32Pair(d, 0, 5);
        enc.dispatchGroups(RNN_WIDTH / 32, 1, 1);
    }

    fn encodeDraftLayersAndMarkov(
        self: *const DSparkDrafter,
        enc: *gpu.Encoder,
        anchor_pos: u32,
        d: u32,
        target: TargetRefs,
        draft_wmma: bool,
    ) void {
        const use_hot = self.isHotVocabActive();
        const vocab_count: u32 = self.activeDraftVocab(target.unpadded_vocab);

        // 4. Three drafter transformer layers (fused QKV + fused GateUp, 4 dense jobs per layer).
        const o_down_sk: u32 = if (self.dspark_split_k == 1) 1 else 2;
        for (0..NUM_LAYERS) |li| {
            const lw = &self.w.layers[li];
            const qkv_jobs = [_]DenseJob{
                .{ .w_ref = lw.qkv, .y_ref = self.q_raw, .n = Q_DIM + 2 * KV_DIM, .split_k = 1 },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &qkv_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.x_norm, BLOCK_ROWS, HIDDEN_SIZE, &qkv_jobs);
            }

            enc.setPipeline(self.p.block_qkv);
            enc.setRef(self.q_raw, 0);
            enc.setRef(self.k_raw, 1);
            enc.setRef(self.v_raw, 2);
            enc.setRef(lw.q_norm, 3);
            enc.setRef(lw.k_norm, 4);
            enc.setRef(self.q_f16, 5);
            enc.setRef(self.k_f16, 6);
            enc.setRef(self.v_f16, 7);
            enc.setU32Pair(anchor_pos, kdsp.BLOCK_QKV_FLAG_INTERLEAVED, 8);
            enc.dispatchGroups(BLOCK_ROWS * (kdsp.NUM_HEADS + kdsp.NUM_KV_HEADS * 2), 1, 1);
            enc.barrier();

            const local_flag: u32 = if (li != 1) kdsp.ATTN_FLAG_LOCAL else 0;
            const attn_flags: u32 = if (draft_wmma) (local_flag | kdsp.ATTN_FLAG_OUT_F16) else local_flag;
            enc.setPipeline(self.p.attention);
            enc.setRef(self.q_f16, 0);
            enc.setRef(self.k_f16, 1);
            enc.setRef(self.v_f16, 2);
            enc.setRef(self.ctx_k[li], 3);
            enc.setRef(self.ctx_v[li], 4);
            enc.setRef(if (draft_wmma) self.x_f16 else self.attn_out, 5);
            enc.setU32Pair(self.committed, self.rings[li], 6);
            enc.setU32Pair(attn_flags, 0, 7);
            enc.dispatchGroups(kdsp.NUM_HEADS, BLOCK_ROWS, 1);
            enc.barrier();

            const o_jobs = [_]DenseJob{
                .{ .w_ref = lw.o, .y_ref = self.y_ref, .n = HIDDEN_SIZE, .split_k = o_down_sk },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, Q_DIM, &o_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.attn_out, BLOCK_ROWS, Q_DIM, &o_jobs);
            }

            enc.setPipeline(self.p.residual_norm);
            enc.setRef(self.y_ref, 0);
            enc.setRef(self.resid, 1);
            enc.setRef(lw.post_norm, 2);
            enc.setRef(self.next_resid, 3);
            enc.setRef(if (draft_wmma) self.x_f16 else self.x_norm, 4);
            enc.setU32Pair(BLOCK_ROWS, if (draft_wmma) kdsp.RESID_NORM_FLAG_OUT_F16 else 0, 5);
            enc.dispatchGroups(BLOCK_ROWS, 1, 1);
            enc.barrier();

            const ffn_in_jobs = [_]DenseJob{
                .{ .w_ref = lw.gate_up, .y_ref = self.gate_ref, .n = 2 * INTER_SIZE, .split_k = 1 },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &ffn_in_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.x_norm, BLOCK_ROWS, HIDDEN_SIZE, &ffn_in_jobs);
            }

            const swiglu_elems: u32 = BLOCK_ROWS * INTER_SIZE;
            const swiglu_flags: u32 = kdsp.SWIGLU_FLAG_INTERLEAVED | (if (draft_wmma) kdsp.SWIGLU_FLAG_OUT_F16 else 0);
            enc.setPipeline(self.p.swiglu);
            enc.setRef(self.gate_ref, 0);
            enc.setRef(self.up_ref, 1);
            enc.setRef(if (draft_wmma) self.x_f16 else self.act_ref, 2);
            enc.setU32Pair(swiglu_elems, swiglu_flags, 3);
            enc.dispatchGroups(ceilDiv(swiglu_elems, kdsp.VEC_WG_SIZE), 1, 1);
            enc.barrier();

            const down_jobs = [_]DenseJob{
                .{ .w_ref = lw.down, .y_ref = self.y_ref, .n = HIDDEN_SIZE, .split_k = o_down_sk },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, INTER_SIZE, &down_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.act_ref, BLOCK_ROWS, INTER_SIZE, &down_jobs);
            }

            const next_norm = if (li + 1 < NUM_LAYERS) self.w.layers[li + 1].input_norm else self.w.norm;
            const next_is_f16 = draft_wmma and (li + 1 < NUM_LAYERS);
            enc.setPipeline(self.p.residual_norm);
            enc.setRef(self.y_ref, 0);
            enc.setRef(self.next_resid, 1);
            enc.setRef(next_norm, 2);
            enc.setRef(self.resid, 3);
            enc.setRef(if (next_is_f16) self.x_f16 else self.x_norm, 4);
            enc.setU32Pair(BLOCK_ROWS, if (next_is_f16) kdsp.RESID_NORM_FLAG_OUT_F16 else 0, 5);
            enc.dispatchGroups(BLOCK_ROWS, 1, 1);
            enc.barrier();
        }

        // 5. Overlap 4-wave kappa projection with f32_to_f16 (1 shared barrier) before WMMA base logits; keep non-WMMA path intact.
        const lm_w = if (use_hot) self.w.hot_lm_head else target.lm_head_qk4;
        const phi_ref = if (use_hot) self.w.hot_phi else self.w.phi;
        const beta_ref = if (use_hot) self.w.hot_beta else self.w.beta;
        const base_in = self.x_norm.at(@as(usize, HIDDEN_SIZE) * 4);
        const base_jobs = [_]DenseJob{
            .{ .w_ref = lm_w, .y_ref = self.base_ref, .n = vocab_count, .split_k = 1 },
        };
        if (draft_wmma and d >= 2) {
            self.dispatchKappa(enc, d);
            dispatchF32ToF16(enc, target, base_in, self.x_f16, d * HIDDEN_SIZE);
            enc.barrier();
            self.dispatchDenseGroupF16(enc, target, self.x_f16, d, HIDDEN_SIZE, &base_jobs);
        } else {
            self.dispatchDenseGroup(enc, target, base_in, d, HIDDEN_SIZE, &base_jobs);
            self.dispatchKappa(enc, d);
            enc.barrier();
        }

        // 6. Autoregressive Markov head recurrence + fused QK4 phi argmax chain over vocab_count rows.
        const num_groups: u32 = @min(kdsp.LOGITS_STAGE0_GROUPS, ceilDiv(vocab_count, kdsp.LOGITS_ROWS_PER_WG));
        const state_refs = [2]BufferRef{ self.state_buf_0.view(0), self.state_buf_1.view(0) };

        for (0..d) |step| {
            const cur_s = state_refs[step & 1];
            const nxt_s = state_refs[(step + 1) & 1];

            enc.setPipeline(self.p.recurrent);
            enc.setRef(cur_s, 0);
            enc.setRef(self.kappa_ref.at(step * @as(usize, RNN_WIDTH) * 4), 1);
            enc.setRef(self.w.rnn_rec, 2);
            enc.setRef(self.w.markov_w1, 3);
            enc.setRef(nxt_s, 4);
            enc.setRef(self.lambda_ref, 5);
            enc.setBuffer(self.held_buf, 0, 6);
            enc.setBuffer(self.reach_buf, 0, 7);
            enc.setU32Pair(@intCast(step), 0, 8);
            enc.dispatchGroups(kdsp.RECURRENT_GROUPS, 1, 1);
            enc.barrier();

            enc.setPipeline(self.p.logits_stage0);
            enc.setRef(self.base_ref.at(step * @as(usize, vocab_count) * 4), 0);
            enc.setRef(phi_ref, 1);
            enc.setRef(beta_ref, 2);
            enc.setRef(self.lambda_ref, 3);
            enc.setRef(self.stats_buf, 4);
            enc.setBuffer(self.reach_buf, 0, 5);
            enc.setU32Pair(vocab_count, @intCast(step), 6);
            enc.dispatchGroups(num_groups, 1, 1);
            enc.barrier();

            enc.setPipeline(self.p.logits_stage1);
            enc.setRef(self.stats_buf, 0);
            enc.setBuffer(self.held_buf, 0, 1);
            enc.setBuffer(self.probs_buf, 0, 2);
            enc.setBuffer(self.reach_buf, 0, 3);
            enc.setU32Pair(num_groups, @intCast(step), 4);
            if (use_hot) {
                enc.setRef(self.w.hot_ids, 5);
            } else {
                enc.setAddr(0, 5);
            }
            enc.dispatchGroups(1, 1, 1);
            enc.barrier();
        }
    }

    pub fn encodeDraftBlock(
        self: *DSparkDrafter,
        enc: *gpu.Encoder,
        anchor_tok: u32,
        anchor_pos: u32,
        depth: u32,
        target: TargetRefs,
    ) void {
        self.encodeDraftBlockWithThresh(enc, anchor_tok, anchor_pos, depth, target, kdsp.REACH_EARLY_EXIT_THRESH_F32);
    }

    pub fn encodeDraftBlockWithThresh(
        self: *DSparkDrafter,
        enc: *gpu.Encoder,
        anchor_tok: u32,
        anchor_pos: u32,
        depth: u32,
        target: TargetRefs,
        reach_thresh: f32,
    ) void {
        if (depth == 0) return;
        const d: u32 = @min(depth, MAX_DRAFT_DEPTH);
        if (self.activeDraftVocab(target.unpadded_vocab) == 0) return;

        // 0. GPU-side draft prep (zeroes state_buf_0, sets tok_id/held[0] = anchor_tok, reach[0] = 1.0, reach[1] = dynamic threshold).
        self.dispatchPrepDraft(enc, anchor_tok, reach_thresh);
        enc.barrier();

        // 1. Anchor embedding lookup + RMSNorm.
        self.dispatchEmbedNorm(enc, target);
        enc.barrier();

        // 2. Initialize 8-row draft block (row 0 = anchor, rows 1..7 = mask_embed).
        self.dispatchInitRows(enc);
        enc.barrier();

        // 3. Initial residual_norm (init_flag = 1; direct FP16 when draft_wmma is active).
        const draft_wmma = self.use_wmma and target.use_wmma and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        self.dispatchInitResidualNorm(enc, draft_wmma);
        enc.barrier();

        self.encodeDraftLayersAndMarkov(enc, anchor_pos, d, target, draft_wmma);
    }

    pub fn encodeAbsorbAndDraftWithThresh(
        self: *DSparkDrafter,
        enc: *gpu.Encoder,
        taps_ref: gpu.BufferRef,
        absorb_start_pos: u32,
        absorb_rows: u32,
        anchor_tok: u32,
        anchor_pos: u32,
        depth: u32,
        target: TargetRefs,
        reach_thresh: f32,
    ) void {
        if (absorb_rows == 0) {
            self.encodeDraftBlockWithThresh(enc, anchor_tok, anchor_pos, depth, target, reach_thresh);
            return;
        }
        if (depth == 0 or self.activeDraftVocab(target.unpadded_vocab) == 0) {
            self.absorb(enc, taps_ref, absorb_start_pos, absorb_rows, target);
            return;
        }

        const d: u32 = @min(depth, MAX_DRAFT_DEPTH);
        const prefix_rows: u32 = ((absorb_rows - 1) / ABSORB_CHUNK) * ABSORB_CHUNK;
        if (prefix_rows > 0) {
            self.absorb(enc, taps_ref, absorb_start_pos, prefix_rows, target);
        }

        const chunk: u32 = absorb_rows - prefix_rows;
        const tap_row_bytes: usize = 4 * @as(usize, HIDDEN_SIZE) * 4;
        const taps_cur = taps_ref.at(@as(usize, prefix_rows) * tap_row_bytes);
        const chunk_pos: u32 = absorb_start_pos + prefix_rows;
        const draft_wmma = self.use_wmma and target.use_wmma and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        const allow_wmma = draft_wmma and chunk >= 2;

        // Epoch 1: fuse_taps (final chunk, writes newest_f) overlapped with prep_draft.
        self.dispatchAbsorbFuseTaps(enc, taps_cur, chunk, true, allow_wmma);
        self.dispatchPrepDraft(enc, anchor_tok, reach_thresh);
        enc.barrier();

        // Epoch 2: k_ctx + v_ctx projections overlapped with embed_norm.
        const sk_info = self.dispatchAbsorbKvProj(enc, target, chunk, allow_wmma);
        self.dispatchEmbedNorm(enc, target);
        enc.barrier();

        // Epochs 3 and 4: overlap Split-K reduce / context_kv with init_rows and initial residual_norm.
        if (sk_info.active) {
            self.dispatchAbsorbSplitKReduce(enc, target, chunk, sk_info);
            self.dispatchInitRows(enc);
            enc.barrier();

            self.dispatchAbsorbContextKv(enc, chunk_pos, chunk);
            self.dispatchInitResidualNorm(enc, draft_wmma);
            enc.barrier();
        } else {
            self.dispatchAbsorbContextKv(enc, chunk_pos, chunk);
            self.dispatchInitRows(enc);
            enc.barrier();

            self.dispatchInitResidualNorm(enc, draft_wmma);
            enc.barrier();
        }

        self.committed = absorb_start_pos + absorb_rows;
        self.encodeDraftLayersAndMarkov(enc, anchor_pos, d, target, draft_wmma);
    }

    pub fn readDraftedTokensWithProbs(
        self: *DSparkDrafter,
        depth: u32,
        out_tokens: []u32,
        out_probs: []f32,
    ) !usize {
        if (depth == 0 or out_tokens.len == 0 or out_probs.len == 0) return 0;
        const d: u32 = @intCast(@min(@min(depth, MAX_DRAFT_DEPTH), @min(out_tokens.len, out_probs.len)));
        try self.ctx.download(self.held_buf, 4, std.mem.sliceAsBytes(out_tokens[0..d]));
        try self.ctx.download(self.probs_buf, 0, std.mem.sliceAsBytes(out_probs[0..d]));
        return d;
    }

    pub fn readDraftedTokens(self: *DSparkDrafter, depth: u32, out_tokens: []u32) !usize {
        var probs_discard: [MAX_DRAFT_DEPTH]f32 = undefined;
        return self.readDraftedTokensWithProbs(depth, out_tokens, &probs_discard);
    }

    pub fn draftBlock(
        self: *DSparkDrafter,
        anchor_tok: u32,
        anchor_pos: u32,
        depth: u32,
        target: TargetRefs,
        out_tokens: []u32,
    ) !usize {
        if (depth == 0 or out_tokens.len == 0) return 0;
        const d: u32 = @intCast(@min(@min(depth, MAX_DRAFT_DEPTH), out_tokens.len));

        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeDraftBlock(&enc, anchor_tok, anchor_pos, d, target);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        return self.readDraftedTokens(d, out_tokens);
    }
};

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate(bits >> 16);
}

fn dequantQk4_256TileForTest(tile: *const [kpack.QK4_TILE_BYTES]u8, out: *[256]f32) void {
    for (0..4) |sub| {
        const hdr = std.mem.readInt(u32, tile[sub * 4 ..][0..4], .little);
        const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
        const bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
        for (0..8) |wi| {
            const word = std.mem.readInt(u32, tile[kpack.QK4_HEADER_BYTES + (sub * 8 + wi) * 4 ..][0..4], .little);
            for (0..8) |ni| {
                const q: u32 = (word >> @intCast(ni * 4)) & 0xF;
                out[sub * 64 + wi * 8 + ni] = sc * @as(f32, @floatFromInt(q)) + bi;
            }
        }
    }
}

test "DSpark packRnn transposes and converts BF16 to FP16 rec and kappa buffers" {
    const a = std.testing.allocator;
    const rnn_rows: usize = RNN_WIDTH;
    const rec_cols: usize = 2 * @as(usize, RANK);
    const kappa_cols: usize = 2 * @as(usize, HIDDEN_SIZE);
    const cols: usize = rec_cols + kappa_cols;

    const src = try a.alloc(u16, rnn_rows * cols);
    defer a.free(src);
    @memset(src, 0);

    src[5 * cols + 7] = f32ToBf16(1.5);
    src[17 * cols + 511] = f32ToBf16(-2.25);
    src[9 * cols + rec_cols + 11] = f32ToBf16(3.5);
    src[767 * cols + rec_cols + kappa_cols - 1] = f32ToBf16(-0.5);

    const rec = try a.alloc(u16, rec_cols * rnn_rows);
    defer a.free(rec);
    const kappa = try a.alloc(u16, kappa_cols * rnn_rows);
    defer a.free(kappa);

    packRnn(src, rec, kappa);

    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 1.5))), rec[7 * rnn_rows + 5]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, -2.25))), rec[511 * rnn_rows + 17]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 3.5))), kappa[11 * rnn_rows + 9]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, -0.5))), kappa[(kappa_cols - 1) * rnn_rows + 767]);
    try std.testing.expectEqual(@as(u16, 0), rec[0]);
    try std.testing.expectEqual(@as(u16, 0), kappa[0]);
}

test "DSpark binary64 foldPhiBetaRow precision and QK4_256 round-trip accuracy" {
    const a = std.testing.allocator;
    const h: usize = HIDDEN_SIZE;

    const hw_t = try a.alloc(f64, @as(usize, RANK) * h);
    defer a.free(hw_t);
    @memset(hw_t, 0.0);

    // Discriminating binary64 vs binary32 intermediate test on rank 0 and beta.
    var u_disc: [HIDDEN_SIZE]f64 = @splat(0.0);
    u_disc[0] = 1.0;
    u_disc[1] = 0x1p-8;
    u_disc[2] = 0x1p-24;
    u_disc[3] = 0x1p-24;
    var hb_disc: [HIDDEN_SIZE]f64 = @splat(0.0);
    for (0..4) |d| {
        hw_t[d] = 1.0;
        hb_disc[d] = 1.0;
    }

    var phi_out: [RANK]f32 = undefined;
    var beta_out: f32 = 0.0;
    foldPhiBetaRow(&u_disc, hw_t, &hb_disc, &phi_out, &beta_out);
    const expected_disc: f32 = @floatCast(@as(f64, 1.0) + @as(f64, 0x1p-8) + @as(f64, 0x1p-23));
    try std.testing.expectEqual(expected_disc, phi_out[0]);
    try std.testing.expectEqual(expected_disc, beta_out);

    // Gaussian fold + QK4_256 tile packing round-trip SNR check.
    var prng = std.Random.DefaultPrng.init(0xD59A_1234);
    const rand = prng.random();
    for (hw_t) |*x| x.* = @as(f64, rand.floatNorm(f32)) * 0.05;
    for (&hb_disc) |*x| x.* = @as(f64, rand.floatNorm(f32)) * 0.05;
    for (&u_disc) |*x| x.* = @as(f64, rand.floatNorm(f32)) * 0.1;

    foldPhiBetaRow(&u_disc, hw_t, &hb_disc, &phi_out, &beta_out);

    // Cross-check scalar binary64 reference against SIMD foldPhiBetaRow.
    for (0..RANK) |r| {
        var ref_s: f64 = 0.0;
        for (0..h) |d| ref_s += u_disc[d] * hw_t[r * h + d];
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_s)), phi_out[r], 1e-6);
    }
    var ref_b: f64 = 0.0;
    for (0..h) |d| ref_b += u_disc[d] * hb_disc[d];
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_b)), beta_out, 1e-6);

    var tile: [kpack.QK4_TILE_BYTES]u8 = undefined;
    packQk4_256Tile(&phi_out, &tile);
    var rec: [256]f32 = undefined;
    dequantQk4_256TileForTest(&tile, &rec);

    var sig: f64 = 0.0;
    var err: f64 = 0.0;
    for (0..256) |i| {
        const diff = @as(f64, phi_out[i]) - @as(f64, rec[i]);
        sig += @as(f64, phi_out[i]) * @as(f64, phi_out[i]);
        err += diff * diff;
    }
    const snr_db = 10.0 * @log10(sig / err);
    try std.testing.expect(snr_db > 19.0);
}

test "DSpark fingerprint determinism and vktf cache header round-trip" {
    const a = std.testing.allocator;
    const fp1 = computeFingerprint("/m/mtp.safetensors", 1000, 55, "/m/ink2.gguf", 17_000_000_000, 99);
    const fp2 = computeFingerprint("/m/mtp.safetensors", 1000, 55, "/m/ink2.gguf", 17_000_000_000, 99);
    const fp3 = computeFingerprint("/m/mtp.safetensors", 1000, 56, "/m/ink2.gguf", 17_000_000_000, 99);
    const fp4 = computeFingerprint("/m/mtp.safetensors", 1000, 55, "/m/ink2.gguf", 17_000_000_001, 99);
    try std.testing.expectEqual(fp1, fp2);
    try std.testing.expect(fp1 != fp3);
    try std.testing.expect(fp1 != fp4);

    const p1 = try resolveMtpPath(a, "/models/mtp.safetensors");
    defer a.free(p1);
    try std.testing.expectEqualStrings("/models/mtp.safetensors", p1);
    const p2 = try resolveMtpPath(a, "/models/inkling2");
    defer a.free(p2);
    try std.testing.expect(std.mem.endsWith(u8, p2, "mtp.safetensors"));

    const tmp_vktf = "/tmp/vulkan_tf_dspark_cache_test.vktf";
    defer {
        const z = a.dupeSentinel(u8, tmp_vktf, 0) catch unreachable;
        defer a.free(z);
        if (comptime is_windows) {
            const w32 = struct {
                extern "kernel32" fn DeleteFileA([*:0]const u8) callconv(.winapi) i32;
            };
            _ = w32.DeleteFileA(z.ptr);
        } else {
            const px = struct {
                extern "c" fn unlink([*:0]const u8) c_int;
            };
            _ = px.unlink(z.ptr);
        }
    }

    var w = pack_cache.Writer.init(a);
    defer w.deinit();

    var phi_tile: [kpack.QK4_TILE_BYTES]u8 = undefined;
    for (&phi_tile, 0..) |*b, i| b.* = @truncate(i * 11 + 3);
    const fuse_vals = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    try w.addBytes("phi", 1, RANK, pack_cache.FORMAT_QK4_256, &phi_tile);
    try w.addBytes("fuse_weight", 1, 4, FORMAT_F32, std.mem.sliceAsBytes(&fuse_vals));
    try w.saveToPath(tmp_vktf, fp1);

    const meta = statFileMeta(a, tmp_vktf) orelse return error.TestUnexpectedResult;
    try std.testing.expect(meta.size > 0);

    const mapped = try os.mapFile(a, tmp_vktf);
    defer os.unmapFile(mapped);
    const parsed = try pack_cache.validateMapped(mapped, fp1);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_entries);
    try std.testing.expectEqual(fp1, parsed.hdr.fingerprint);
    try std.testing.expectEqualStrings("phi", parsed.entries[0].nameSlice());
    try std.testing.expectEqual(pack_cache.FORMAT_QK4_256, parsed.entries[0].format);
    try std.testing.expectEqualStrings("fuse_weight", parsed.entries[1].nameSlice());
    try std.testing.expectEqual(FORMAT_F32, parsed.entries[1].format);
    try std.testing.expectError(error.InvalidHeader, pack_cache.validateMapped(mapped, fp3));
}

test "DSpark Wave 5-7 API, stats layout, burst target ref, and kappa grid contract" {
    try std.testing.expectEqual(@as(u32, 24), RNN_WIDTH / 32);
    try std.testing.expectEqual(@as(u32, 4), kdsp.GROUP_STAT_FLOATS);
    try std.testing.expectEqual(@as(u32, 16), kdsp.GROUP_STAT_BYTES);
    const dummy_refs = TargetRefs{
        .token_embd = .{},
        .embed_norm = .{},
        .lm_head_qk4 = .{},
        .unpadded_vocab = UNPADDED_VOCAB,
        .use_wmma = false,
        .embed_norm_pipe = .{},
        .f32_to_f16 = .{},
        .gemv_qk4 = .{},
    };
    try std.testing.expectEqual(@as(?gpu.Pipeline, null), dummy_refs.gemm_qk4_m8_burst);
    const enc_fn: *const fn (*DSparkDrafter, *gpu.Encoder, u32, u32, u32, TargetRefs) void = &DSparkDrafter.encodeDraftBlock;
    const abs_fn: *const fn (*DSparkDrafter, *gpu.Encoder, gpu.BufferRef, u32, u32, TargetRefs) void = &DSparkDrafter.absorb;
    const read_probs_fn: *const fn (*DSparkDrafter, u32, []u32, []f32) gpu.Error!usize = &DSparkDrafter.readDraftedTokensWithProbs;
    const read_fn: *const fn (*DSparkDrafter, u32, []u32) gpu.Error!usize = &DSparkDrafter.readDraftedTokens;
    const draft_fn: *const fn (*DSparkDrafter, u32, u32, u32, TargetRefs, []u32) gpu.Error!usize = &DSparkDrafter.draftBlock;
    std.mem.doNotOptimizeAway(enc_fn);
    std.mem.doNotOptimizeAway(abs_fn);
    std.mem.doNotOptimizeAway(read_probs_fn);
    std.mem.doNotOptimizeAway(read_fn);
    std.mem.doNotOptimizeAway(draft_fn);
    std.mem.doNotOptimizeAway(&Pipelines.compile);
    std.mem.doNotOptimizeAway(&DSparkDrafter.init);
}

test "DSpark Wave 10 reach_buf contract and encodeDraftBlock slot bindings" {
    const vk = @import("vk.zig");
    try std.testing.expect(@hasField(DSparkDrafter, "reach_buf"));
    try std.testing.expect(@TypeOf(@as(DSparkDrafter, undefined).reach_buf) == gpu.Buffer);
    try std.testing.expectEqual(@as(f32, 0.05), kdsp.REACH_EARLY_EXIT_THRESH_F32);

    const P_PREP: vk.VkPipeline = 101;
    const P_INIT: vk.VkPipeline = 102;
    const P_RESID: vk.VkPipeline = 103;
    const P_QKV: vk.VkPipeline = 104;
    const P_ATTN: vk.VkPipeline = 105;
    const P_SWIGLU: vk.VkPipeline = 106;
    const P_KAPPA: vk.VkPipeline = 107;
    const P_RECURRENT: vk.VkPipeline = 108;
    const P_LOGITS_S0: vk.VkPipeline = 109;
    const P_LOGITS_S1: vk.VkPipeline = 110;
    const P_EMBED: vk.VkPipeline = 201;
    const P_GEMV: vk.VkPipeline = 202;

    const DispatchRec = struct {
        pipe: vk.VkPipeline,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        count: usize = 0,
        recs: [32]DispatchRec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.cur_pipe == P_PREP or self.cur_pipe == P_RECURRENT or self.cur_pipe == P_LOGITS_S0 or self.cur_pipe == P_LOGITS_S1) {
                if (self.count < self.recs.len) {
                    self.recs[self.count] = .{
                        .pipe = self.cur_pipe,
                        .gx = gx,
                        .gy = gy,
                        .gz = gz,
                        .slots = self.cur_slots,
                    };
                    self.count += 1;
                }
            }
        }
        fn barrier(_: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.barrier;

    var drafter: DSparkDrafter = .{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{
            .ctx = &ctx,
            .rnn_rec = .{ .gpu_addr = 0x10000 },
            .markov_w1 = .{ .gpu_addr = 0x20000 },
            .phi = .{ .gpu_addr = 0x30000 },
            .beta = .{ .gpu_addr = 0x40000 },
        },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 512,
        .use_wmma = false,
        .rings = .{ 512, 512, 512 },
        .tok_id_buf = .{ .gpu_addr = 0x50000 },
        .state_buf_0 = .{ .gpu_addr = 0x60000 },
        .state_buf_1 = .{ .gpu_addr = 0x70000 },
        .reach_buf = .{ .gpu_addr = 0x80000 },
        .held_buf = .{ .gpu_addr = 0x90000 },
        .probs_buf = .{ .gpu_addr = 0xA0000 },
        .base_ref = .{ .gpu_addr = 0xB0000 },
        .kappa_ref = .{ .gpu_addr = 0xC0000 },
        .lambda_ref = .{ .gpu_addr = 0xD0000 },
        .stats_buf = .{ .gpu_addr = 0xE0000 },
    };

    const target = TargetRefs{
        .token_embd = .{},
        .embed_norm = .{},
        .lm_head_qk4 = .{},
        .unpadded_vocab = UNPADDED_VOCAB,
        .use_wmma = false,
        .embed_norm_pipe = .{ .handle = P_EMBED },
        .f32_to_f16 = .{},
        .gemv_qk4 = .{ .handle = P_GEMV },
    };

    var rec = Recorder{};
    var enc = gpu.Encoder{
        .ctx = &ctx,
        .cmd = @ptrCast(&rec),
    };
    const anchor_tok: u32 = 12345;
    const depth: u32 = MAX_DRAFT_DEPTH;
    drafter.encodeDraftBlock(&enc, anchor_tok, 77, depth, target);

    try std.testing.expectEqual(@as(usize, 1 + depth * 3), rec.count);

    const prep = rec.recs[0];
    try std.testing.expectEqual(P_PREP, prep.pipe);
    try std.testing.expectEqual(@as(u32, 1), prep.gx);
    try std.testing.expectEqual(@as(u64, 0x50000), prep.slots.addrs[0]);
    try std.testing.expectEqual(@as(u64, 0x90000), prep.slots.addrs[1]);
    try std.testing.expectEqual(@as(u64, 0x60000), prep.slots.addrs[2]);
    try std.testing.expectEqual(@as(u64, 0x80000), prep.slots.addrs[3]);
    try std.testing.expectEqual(@as(u64, anchor_tok), prep.slots.addrs[4]);

    const num_groups: u32 = kdsp.LOGITS_STAGE0_GROUPS;
    try std.testing.expectEqual(@as(u32, 320), num_groups);
    const states = [2]u64{ 0x60000, 0x70000 };
    for (0..depth) |step| {
        const r_rec = rec.recs[1 + step * 3 + 0];
        try std.testing.expectEqual(P_RECURRENT, r_rec.pipe);
        try std.testing.expectEqual(kdsp.RECURRENT_GROUPS, r_rec.gx);
        try std.testing.expectEqual(@as(u32, 1), r_rec.gy);
        try std.testing.expectEqual(@as(u32, 1), r_rec.gz);
        try std.testing.expectEqual(states[step & 1], r_rec.slots.addrs[0]);
        try std.testing.expectEqual(@as(u64, 0xC0000) + step * @as(usize, RNN_WIDTH) * 4, r_rec.slots.addrs[1]);
        try std.testing.expectEqual(@as(u64, 0x10000), r_rec.slots.addrs[2]);
        try std.testing.expectEqual(@as(u64, 0x20000), r_rec.slots.addrs[3]);
        try std.testing.expectEqual(states[(step + 1) & 1], r_rec.slots.addrs[4]);
        try std.testing.expectEqual(@as(u64, 0xD0000), r_rec.slots.addrs[5]);
        try std.testing.expectEqual(@as(u64, 0x90000), r_rec.slots.addrs[6]);
        try std.testing.expectEqual(@as(u64, 0x80000), r_rec.slots.addrs[7]);
        try std.testing.expectEqual(@as(u64, step), r_rec.slots.addrs[8]);

        const s0_rec = rec.recs[1 + step * 3 + 1];
        try std.testing.expectEqual(P_LOGITS_S0, s0_rec.pipe);
        try std.testing.expectEqual(num_groups, s0_rec.gx);
        try std.testing.expectEqual(@as(u64, 0xB0000) + step * @as(usize, UNPADDED_VOCAB) * 4, s0_rec.slots.addrs[0]);
        try std.testing.expectEqual(@as(u64, 0x30000), s0_rec.slots.addrs[1]);
        try std.testing.expectEqual(@as(u64, 0x40000), s0_rec.slots.addrs[2]);
        try std.testing.expectEqual(@as(u64, 0xD0000), s0_rec.slots.addrs[3]);
        try std.testing.expectEqual(@as(u64, 0xE0000), s0_rec.slots.addrs[4]);
        try std.testing.expectEqual(@as(u64, 0x80000), s0_rec.slots.addrs[5]);
        const exp_s0_pack: u64 = @as(u64, UNPADDED_VOCAB) | (@as(u64, @intCast(step)) << 32);
        try std.testing.expectEqual(exp_s0_pack, s0_rec.slots.addrs[6]);

        const s1_rec = rec.recs[1 + step * 3 + 2];
        try std.testing.expectEqual(P_LOGITS_S1, s1_rec.pipe);
        try std.testing.expectEqual(@as(u32, 1), s1_rec.gx);
        try std.testing.expectEqual(@as(u64, 0xE0000), s1_rec.slots.addrs[0]);
        try std.testing.expectEqual(@as(u64, 0x90000), s1_rec.slots.addrs[1]);
        try std.testing.expectEqual(@as(u64, 0xA0000), s1_rec.slots.addrs[2]);
        try std.testing.expectEqual(@as(u64, 0x80000), s1_rec.slots.addrs[3]);
        const exp_s1_pack: u64 = @as(u64, num_groups) | (@as(u64, @intCast(step)) << 32);
        try std.testing.expectEqual(exp_s1_pack, s1_rec.slots.addrs[4]);
    }
}

test "DSpark Wave 16 scratch buffer bounds cover x_f16, abs_x_f16 (4 fusions), and 320-WG stats_buf" {
    const layout = computeScratchLayout();

    const abs_x_f16_cap = layout.abs_k_raw - layout.abs_x_f16;
    const need_abs_x_f16 = 4 * @as(usize, ABSORB_CHUNK) * @as(usize, HIDDEN_SIZE) * 2;
    try std.testing.expect(abs_x_f16_cap >= need_abs_x_f16);
    try std.testing.expectEqual(need_abs_x_f16, ABS_X_F16_BYTES);
    try std.testing.expectEqual(@as(usize, 0), layout.abs_x_f16 % 256);

    const x_f16_cap = layout.q_raw - layout.x_f16;
    const need_h = @as(usize, BLOCK_ROWS) * @as(usize, HIDDEN_SIZE) * 2;
    const need_q = @as(usize, BLOCK_ROWS) * @as(usize, Q_DIM) * 2;
    const need_inter = @as(usize, BLOCK_ROWS) * @as(usize, INTER_SIZE) * 2;
    try std.testing.expect(x_f16_cap >= need_h);
    try std.testing.expect(x_f16_cap >= need_q);
    try std.testing.expect(x_f16_cap >= need_inter);
    try std.testing.expectEqual(@as(usize, 0), layout.x_f16 % 256);

    const stats_cap = layout.total_bytes - layout.stats;
    const need_stats = @as(usize, kdsp.LOGITS_STAGE0_GROUPS) * @as(usize, kdsp.GROUP_STAT_BYTES);
    try std.testing.expectEqual(@as(usize, 320 * 16), need_stats);
    try std.testing.expect(stats_cap >= need_stats);
    try std.testing.expect(stats_cap < 8192);
    try std.testing.expectEqual(@as(usize, 0), layout.stats % 256);
}

test "DSpark Wave 16 fused FP16 dispatch contracts in encodeDraftBlock and absorb" {
    const vk = @import("vk.zig");

    const P_PREP: vk.VkPipeline = 101;
    const P_FUSE: vk.VkPipeline = 102;
    const P_CTX_KV: vk.VkPipeline = 103;
    const P_INIT: vk.VkPipeline = 104;
    const P_RESID: vk.VkPipeline = 105;
    const P_QKV: vk.VkPipeline = 106;
    const P_ATTN: vk.VkPipeline = 107;
    const P_SWIGLU: vk.VkPipeline = 108;
    const P_KAPPA: vk.VkPipeline = 109;
    const P_RECURRENT: vk.VkPipeline = 110;
    const P_LOGITS_S0: vk.VkPipeline = 111;
    const P_LOGITS_S1: vk.VkPipeline = 112;
    const P_EMBED: vk.VkPipeline = 201;
    const P_F32_TO_F16: vk.VkPipeline = 202;
    const P_GEMV: vk.VkPipeline = 203;
    const P_WMMA_M16: vk.VkPipeline = 204;
    const P_WMMA: vk.VkPipeline = 205;
    const P_SPLITK: vk.VkPipeline = 206;

    const DispatchRec = struct {
        pipe: vk.VkPipeline,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        count: usize = 0,
        barriers: usize = 0,
        recs: [256]DispatchRec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{
                    .pipe = self.cur_pipe,
                    .gx = gx,
                    .gy = gy,
                    .gz = gz,
                    .slots = self.cur_slots,
                };
            }
            self.count += 1;
        }
        fn barrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).barriers += 1;
        }
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.barrier;

    const X_NORM_ADDR: u64 = 0x110000;
    const X_F16_ADDR: u64 = 0x120000;
    const ATTN_OUT_ADDR: u64 = 0x130000;
    const ACT_ADDR: u64 = 0x140000;
    const ABS_FUSED_ADDR: u64 = 0x150000;
    const ABS_X_F16_ADDR: u64 = 0x160000;
    const NEWEST_F_ADDR: u64 = 0x170000;
    const TAPS_ADDR: u64 = 0x180000;

    var drafter: DSparkDrafter = .{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{ .ctx = &ctx },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .fuse_taps = .{ .handle = P_FUSE },
            .context_kv = .{ .handle = P_CTX_KV },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 512,
        .use_wmma = true,
        .rings = .{ 512, 512, 512 },
        .abs_fused = .{ .gpu_addr = ABS_FUSED_ADDR },
        .abs_x_f16 = .{ .gpu_addr = ABS_X_F16_ADDR },
        .newest_f = .{ .gpu_addr = NEWEST_F_ADDR },
        .x_norm = .{ .gpu_addr = X_NORM_ADDR },
        .x_f16 = .{ .gpu_addr = X_F16_ADDR },
        .attn_out = .{ .gpu_addr = ATTN_OUT_ADDR },
        .act_ref = .{ .gpu_addr = ACT_ADDR },
        .stats_buf = .{ .gpu_addr = 0x190000 },
    };

    const wmma_target = TargetRefs{
        .token_embd = .{},
        .embed_norm = .{},
        .lm_head_qk4 = .{ .gpu_addr = 0x200000 },
        .unpadded_vocab = UNPADDED_VOCAB,
        .use_wmma = true,
        .embed_norm_pipe = .{ .handle = P_EMBED },
        .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
        .gemv_qk4 = .{ .handle = P_GEMV },
        .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
        .gemm_wmma_qk4 = .{ .handle = P_WMMA },
        .split_k_reduce = .{ .handle = P_SPLITK },
    };

    // 1. WMMA encodeDraftBlock: 12 layer f32_to_f16 eliminated, only 1 remains for base_in, 320-WG logits.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, MAX_DRAFT_DEPTH, wmma_target);
        try std.testing.expect(rec.count <= rec.recs.len);

        var f32_to_f16_n: usize = 0;
        var resid_n: usize = 0;
        var attn_n: usize = 0;
        var swiglu_n: usize = 0;
        var wmma_m16_n: usize = 0;
        var s0_n: usize = 0;
        var s1_n: usize = 0;

        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_F32_TO_F16) {
                f32_to_f16_n += 1;
                try std.testing.expectEqual(X_NORM_ADDR + @as(u64, HIDDEN_SIZE) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[1]);
                try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH * HIDDEN_SIZE), r.slots.addrs[2]);
            } else if (r.pipe == P_RESID) {
                const flags: u32 = @truncate(r.slots.addrs[5] >> 32);
                if (resid_n == 0) {
                    try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[4]);
                    try std.testing.expectEqual(kdsp.RESID_NORM_FLAG_INIT | kdsp.RESID_NORM_FLAG_OUT_F16, flags);
                } else if (resid_n == 6) {
                    try std.testing.expectEqual(X_NORM_ADDR, r.slots.addrs[4]);
                    try std.testing.expectEqual(@as(u32, 0), flags);
                } else {
                    try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[4]);
                    try std.testing.expectEqual(kdsp.RESID_NORM_FLAG_OUT_F16, flags);
                }
                resid_n += 1;
            } else if (r.pipe == P_QKV) {
                const flags: u32 = @truncate(r.slots.addrs[8] >> 32);
                try std.testing.expectEqual(kdsp.BLOCK_QKV_FLAG_INTERLEAVED, flags);
            } else if (r.pipe == P_ATTN) {
                const flags: u32 = @truncate(r.slots.addrs[7]);
                const exp_local: u32 = if (attn_n != 1) kdsp.ATTN_FLAG_LOCAL else 0;
                try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[5]);
                try std.testing.expectEqual(exp_local | kdsp.ATTN_FLAG_OUT_F16, flags);
                attn_n += 1;
            } else if (r.pipe == P_SWIGLU) {
                const flags: u32 = @truncate(r.slots.addrs[3] >> 32);
                try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(kdsp.SWIGLU_FLAG_OUT_F16 | kdsp.SWIGLU_FLAG_INTERLEAVED, flags);
                swiglu_n += 1;
            } else if (r.pipe == P_WMMA_M16) {
                try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[0]);
                wmma_m16_n += 1;
            } else if (r.pipe == P_KAPPA) {
                try std.testing.expectEqual(X_NORM_ADDR, r.slots.addrs[0]);
                try std.testing.expectEqual(NEWEST_F_ADDR, r.slots.addrs[1]);
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, r.gx);
                s0_n += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                const ng: u32 = @truncate(r.slots.addrs[4]);
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, ng);
                s1_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), f32_to_f16_n);
        try std.testing.expectEqual(@as(usize, 7), resid_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS), attn_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS), swiglu_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 4 + 1), wmma_m16_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s0_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s1_n);
    }

    // 2. Non-WMMA encodeDraftBlock stays 100% FP32 with zero OUT_F16 flags.
    {
        var no_wmma_drafter = drafter;
        no_wmma_drafter.use_wmma = false;
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        no_wmma_drafter.encodeDraftBlock(&enc, 42, 10, 1, wmma_target);
        try std.testing.expect(rec.count <= rec.recs.len);

        var resid_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            try std.testing.expect(r.pipe != P_F32_TO_F16);
            try std.testing.expect(r.pipe != P_WMMA_M16);
            try std.testing.expect(r.pipe != P_WMMA);
            if (r.pipe == P_RESID) {
                const flags: u32 = @truncate(r.slots.addrs[5] >> 32);
                const exp_f: u32 = if (resid_n == 0) kdsp.RESID_NORM_FLAG_INIT else 0;
                try std.testing.expectEqual(X_NORM_ADDR, r.slots.addrs[4]);
                try std.testing.expectEqual(exp_f, flags);
                resid_n += 1;
            } else if (r.pipe == P_QKV) {
                const flags: u32 = @truncate(r.slots.addrs[8] >> 32);
                try std.testing.expectEqual(kdsp.BLOCK_QKV_FLAG_INTERLEAVED, flags);
            } else if (r.pipe == P_ATTN) {
                const flags: u32 = @truncate(r.slots.addrs[7]);
                try std.testing.expectEqual(ATTN_OUT_ADDR, r.slots.addrs[5]);
                try std.testing.expectEqual(@as(u32, 0), flags & kdsp.ATTN_FLAG_OUT_F16);
            } else if (r.pipe == P_SWIGLU) {
                const flags: u32 = @truncate(r.slots.addrs[3] >> 32);
                try std.testing.expectEqual(ACT_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u32, 0), flags & kdsp.SWIGLU_FLAG_OUT_F16);
                try std.testing.expectEqual(kdsp.SWIGLU_FLAG_INTERLEAVED, flags);
            }
        }
        try std.testing.expectEqual(@as(usize, 7), resid_n);
    }

    // 3. WMMA absorb (chunk = 4 >= 2) fuses FP16 output in fuse_taps and skips f32_to_f16.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.absorb(&enc, .{ .gpu_addr = TAPS_ADDR }, 0, 4, wmma_target);

        var fuse_n: usize = 0;
        var f32_to_f16_n: usize = 0;
        var wmma_n: usize = 0;
        const c_stride_f16: u64 = 4 * @as(u64, HIDDEN_SIZE) * 2;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_FUSE) {
                try std.testing.expectEqual(ABS_X_F16_ADDR, r.slots.addrs[3]);
                try std.testing.expectEqual(NEWEST_F_ADDR, r.slots.addrs[4]);
                try std.testing.expectEqual(@as(u64, 4) | (@as(u64, 4 | kdsp.FUSE_TAPS_OUT_F16_BIT) << 32), r.slots.addrs[5]);
                fuse_n += 1;
            } else if (r.pipe == P_F32_TO_F16) {
                f32_to_f16_n += 1;
            } else if (r.pipe == P_WMMA_M16) {
                const li: u64 = wmma_n / 2;
                try std.testing.expectEqual(ABS_X_F16_ADDR + li * c_stride_f16, r.slots.addrs[0]);
                wmma_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), fuse_n);
        try std.testing.expectEqual(@as(usize, 0), f32_to_f16_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 2), wmma_n);
    }

    // 4. Absorb chunk = 1 keeps FP32 fuse_taps + GEMV path untouched even when use_wmma = true.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.absorb(&enc, .{ .gpu_addr = TAPS_ADDR }, 4, 1, wmma_target);

        var fuse_n: usize = 0;
        var gemv_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            try std.testing.expect(r.pipe != P_F32_TO_F16);
            try std.testing.expect(r.pipe != P_WMMA_M16);
            try std.testing.expect(r.pipe != P_WMMA);
            if (r.pipe == P_FUSE) {
                try std.testing.expectEqual(ABS_FUSED_ADDR, r.slots.addrs[3]);
                try std.testing.expectEqual(NEWEST_F_ADDR, r.slots.addrs[4]);
                try std.testing.expectEqual(@as(u64, 1) | (@as(u64, 1) << 32), r.slots.addrs[5]);
                fuse_n += 1;
            } else if (r.pipe == P_GEMV) {
                gemv_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), fuse_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 2), gemv_n);
    }

    // 5. Multi-chunk absorb (ABSORB_CHUNK + 1) mixes FP16 WMMA on chunk 0 and FP32 GEMV on tail chunk 1.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.absorb(&enc, .{ .gpu_addr = TAPS_ADDR }, 5, ABSORB_CHUNK + 1, wmma_target);

        var fuse_n: usize = 0;
        var wmma_full_n: usize = 0;
        var gemv_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            try std.testing.expect(r.pipe != P_F32_TO_F16);
            if (r.pipe == P_FUSE) {
                if (fuse_n == 0) {
                    try std.testing.expectEqual(ABS_X_F16_ADDR, r.slots.addrs[3]);
                    try std.testing.expectEqual(@as(u64, 0), r.slots.addrs[4]);
                    try std.testing.expectEqual(@as(u64, ABSORB_CHUNK) | (@as(u64, ABSORB_CHUNK | kdsp.FUSE_TAPS_OUT_F16_BIT) << 32), r.slots.addrs[5]);
                } else {
                    try std.testing.expectEqual(ABS_FUSED_ADDR, r.slots.addrs[3]);
                    try std.testing.expectEqual(NEWEST_F_ADDR, r.slots.addrs[4]);
                    try std.testing.expectEqual(@as(u64, 1) | (@as(u64, 1) << 32), r.slots.addrs[5]);
                }
                fuse_n += 1;
            } else if (r.pipe == P_WMMA) {
                wmma_full_n += 1;
            } else if (r.pipe == P_GEMV) {
                gemv_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 2), fuse_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 2), wmma_full_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 2), gemv_n);
    }

    // 6. Non-WMMA absorb (rows = 4) keeps FP32 fuse_taps + GEMV path untouched.
    {
        var no_wmma_drafter = drafter;
        no_wmma_drafter.use_wmma = false;
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        no_wmma_drafter.absorb(&enc, .{ .gpu_addr = TAPS_ADDR }, 0, 4, wmma_target);
        try std.testing.expect(rec.count <= rec.recs.len);

        var fuse_n: usize = 0;
        var gemv_n: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            try std.testing.expect(r.pipe != P_F32_TO_F16);
            try std.testing.expect(r.pipe != P_WMMA_M16);
            try std.testing.expect(r.pipe != P_WMMA);
            if (r.pipe == P_FUSE) {
                try std.testing.expectEqual(ABS_FUSED_ADDR, r.slots.addrs[3]);
                try std.testing.expectEqual(NEWEST_F_ADDR, r.slots.addrs[4]);
                try std.testing.expectEqual(@as(u64, 4) | (@as(u64, 4) << 32), r.slots.addrs[5]);
                fuse_n += 1;
            } else if (r.pipe == P_GEMV) {
                gemv_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), fuse_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 2 * 4), gemv_n);
    }
}

test "DSpark Wave 17 parseDraftVocabLimit and effectiveDraftVocab contracts" {
    try std.testing.expectEqual(@as(u32, 1024), MIN_DRAFT_VOCAB);

    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit(null));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit(""));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit(" \t\r\n"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit("0"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit(" 0\n"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit("invalid"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit("-1024"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit("+65536"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit("65536x"));
    try std.testing.expectEqual(@as(u32, 0), parseDraftVocabLimit("99999999999"));
    try std.testing.expectEqual(MIN_DRAFT_VOCAB, parseDraftVocabLimit("1"));
    try std.testing.expectEqual(MIN_DRAFT_VOCAB, parseDraftVocabLimit("512"));
    try std.testing.expectEqual(MIN_DRAFT_VOCAB, parseDraftVocabLimit("1023"));
    try std.testing.expectEqual(@as(u32, 1024), parseDraftVocabLimit("1024"));
    try std.testing.expectEqual(@as(u32, 32768), parseDraftVocabLimit("32768"));
    try std.testing.expectEqual(@as(u32, 65536), parseDraftVocabLimit(" 65536\n"));
    try std.testing.expectEqual(@as(u32, 98304), parseDraftVocabLimit("98304"));
    try std.testing.expectEqual(@as(u32, 131072), parseDraftVocabLimit("131072"));
    try std.testing.expectEqual(UNPADDED_VOCAB, parseDraftVocabLimit("200058"));
    try std.testing.expectEqual(@as(u32, 500000), parseDraftVocabLimit("500000"));

    try std.testing.expectEqual(UNPADDED_VOCAB, effectiveDraftVocab(200064, 0));
    try std.testing.expectEqual(UNPADDED_VOCAB, effectiveDraftVocab(UNPADDED_VOCAB, 0));
    try std.testing.expectEqual(@as(u32, 32768), effectiveDraftVocab(200064, 32768));
    try std.testing.expectEqual(@as(u32, 65536), effectiveDraftVocab(200064, 65536));
    try std.testing.expectEqual(@as(u32, 98304), effectiveDraftVocab(200064, 98304));
    try std.testing.expectEqual(@as(u32, 131072), effectiveDraftVocab(200064, 131072));
    try std.testing.expectEqual(MIN_DRAFT_VOCAB, effectiveDraftVocab(200064, 1));
    try std.testing.expectEqual(MIN_DRAFT_VOCAB, effectiveDraftVocab(200064, 512));
    try std.testing.expectEqual(@as(u32, 1024), effectiveDraftVocab(200064, 1024));
    try std.testing.expectEqual(UNPADDED_VOCAB, effectiveDraftVocab(200064, 500000));
    try std.testing.expectEqual(@as(u32, 512), effectiveDraftVocab(512, 0));
    try std.testing.expectEqual(@as(u32, 512), effectiveDraftVocab(512, 64));
    try std.testing.expectEqual(@as(u32, 512), effectiveDraftVocab(512, 65536));
    try std.testing.expectEqual(@as(u32, 0), effectiveDraftVocab(0, 65536));
    try std.testing.expectEqual(@as(u32, 0), effectiveDraftVocab(0, 0));
}

test "DSpark Wave 17 encodeDraftBlock draft_vocab_limit dispatch contracts" {
    const vk = @import("vk.zig");
    try std.testing.expect(@hasField(DSparkDrafter, "draft_vocab_limit"));

    const P_PREP: vk.VkPipeline = 101;
    const P_INIT: vk.VkPipeline = 102;
    const P_RESID: vk.VkPipeline = 103;
    const P_QKV: vk.VkPipeline = 104;
    const P_ATTN: vk.VkPipeline = 105;
    const P_SWIGLU: vk.VkPipeline = 106;
    const P_KAPPA: vk.VkPipeline = 107;
    const P_RECURRENT: vk.VkPipeline = 108;
    const P_LOGITS_S0: vk.VkPipeline = 109;
    const P_LOGITS_S1: vk.VkPipeline = 110;
    const P_EMBED: vk.VkPipeline = 201;
    const P_F32_TO_F16: vk.VkPipeline = 202;
    const P_GEMV: vk.VkPipeline = 203;
    const P_WMMA_M16: vk.VkPipeline = 204;
    const P_WMMA: vk.VkPipeline = 205;
    const P_SPLITK: vk.VkPipeline = 206;

    const DispatchRec = struct {
        pipe: vk.VkPipeline,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        count: usize = 0,
        recs: [256]DispatchRec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{
                    .pipe = self.cur_pipe,
                    .gx = gx,
                    .gy = gy,
                    .gz = gz,
                    .slots = self.cur_slots,
                };
            }
            self.count += 1;
        }
        fn barrier(_: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.barrier;

    const LM_HEAD_ADDR: u64 = 0x200000;
    const BASE_ADDR: u64 = 0x1A0000;
    const PHI_ADDR: u64 = 0x1B0000;
    const BETA_ADDR: u64 = 0x1C0000;

    var drafter: DSparkDrafter = .{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{
            .ctx = &ctx,
            .phi = .{ .gpu_addr = PHI_ADDR },
            .beta = .{ .gpu_addr = BETA_ADDR },
        },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 512,
        .use_wmma = true,
        .rings = .{ 512, 512, 512 },
        .base_ref = .{ .gpu_addr = BASE_ADDR },
        .stats_buf = .{ .gpu_addr = 0x1D0000 },
    };
    try std.testing.expectEqual(@as(u32, 0), drafter.draft_vocab_limit);

    const target = TargetRefs{
        .token_embd = .{},
        .embed_norm = .{},
        .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
        .unpadded_vocab = 200064,
        .use_wmma = true,
        .embed_norm_pipe = .{ .handle = P_EMBED },
        .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
        .gemv_qk4 = .{ .handle = P_GEMV },
        .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
        .gemm_wmma_qk4 = .{ .handle = P_WMMA },
        .split_k_reduce = .{ .handle = P_SPLITK },
    };

    // 1. Default full vocab (draft_vocab_limit = 0) scores all UNPADDED_VOCAB rows.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, MAX_DRAFT_DEPTH, target);
        try std.testing.expect(rec.count <= rec.recs.len);

        var base_n: usize = 0;
        var s0_step: usize = 0;
        var s1_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(ceilDiv(UNPADDED_VOCAB, kpack.WMMA_TILE_N), r.gx);
                try std.testing.expectEqual(@as(u32, 1), r.gy);
                try std.testing.expectEqual(@as(u32, 1), r.gz);
                try std.testing.expectEqual(BASE_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH) | (@as(u64, UNPADDED_VOCAB) << 32), r.slots.addrs[3]);
                try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 1) << 32), r.slots.addrs[4]);
                base_n += 1;
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, r.gx);
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, UNPADDED_VOCAB) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(@as(u64, UNPADDED_VOCAB) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                try std.testing.expectEqual(@as(u64, kdsp.LOGITS_STAGE0_GROUPS) | (@as(u64, @intCast(s1_step)) << 32), r.slots.addrs[4]);
                s1_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s0_step);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s1_step);
    }

    // 2. Subset draft_vocab_limit = 65536 dispatches base_in with 1024 WGs and logits_stage0 with vocab_count = 65536.
    {
        drafter.setDraftVocabLimit(65536);
        try std.testing.expectEqual(@as(u32, 65536), drafter.draft_vocab_limit);

        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, MAX_DRAFT_DEPTH, target);
        try std.testing.expect(rec.count <= rec.recs.len);

        var base_n: usize = 0;
        var s0_step: usize = 0;
        var s1_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(@as(u32, 1024), r.gx);
                try std.testing.expectEqual(@as(u32, 1), r.gy);
                try std.testing.expectEqual(@as(u32, 1), r.gz);
                try std.testing.expectEqual(BASE_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH) | (@as(u64, 65536) << 32), r.slots.addrs[3]);
                try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 1) << 32), r.slots.addrs[4]);
                base_n += 1;
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, r.gx);
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, 65536) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(PHI_ADDR, r.slots.addrs[1]);
                try std.testing.expectEqual(BETA_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, 65536) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                try std.testing.expectEqual(@as(u64, kdsp.LOGITS_STAGE0_GROUPS) | (@as(u64, @intCast(s1_step)) << 32), r.slots.addrs[4]);
                s1_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s0_step);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s1_step);
    }

    // 3. Subset draft_vocab_limit = 32768 keeps split_k = 1 with 512 WGs and 320 stage0 groups.
    {
        drafter.setDraftVocabLimit(32768);
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, MAX_DRAFT_DEPTH, target);

        var base_n: usize = 0;
        var s0_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(@as(u32, 512), r.gx);
                try std.testing.expectEqual(@as(u32, 1), r.gz);
                try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH) | (@as(u64, 32768) << 32), r.slots.addrs[3]);
                try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 1) << 32), r.slots.addrs[4]);
                base_n += 1;
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, r.gx);
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, 32768) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(@as(u64, 32768) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s0_step);
    }

    // 4. Tiny vocab clamp (500 -> MIN_DRAFT_VOCAB = 1024) scales num_groups down to 128 without empty WGs.
    {
        drafter.setDraftVocabLimit(500);
        try std.testing.expectEqual(MIN_DRAFT_VOCAB, drafter.draft_vocab_limit);

        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, 2, target);

        var base_n: usize = 0;
        var s0_step: usize = 0;
        var s1_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(@as(u32, 16), r.gx);
                try std.testing.expectEqual(@as(u64, 2) | (@as(u64, 1024) << 32), r.slots.addrs[3]);
                base_n += 1;
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(@as(u32, 128), r.gx);
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, 1024) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(@as(u64, 1024) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                try std.testing.expectEqual(@as(u64, 128) | (@as(u64, @intCast(s1_step)) << 32), r.slots.addrs[4]);
                s1_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, 2), s0_step);
        try std.testing.expectEqual(@as(usize, 2), s1_step);
    }

    // 5. Non-WMMA GEMV path honors draft_vocab_limit = 65536 consistently across base_in and logits_stage0.
    {
        var gemv_drafter = drafter;
        gemv_drafter.use_wmma = false;
        gemv_drafter.setDraftVocabLimit(65536);

        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        gemv_drafter.encodeDraftBlock(&enc, 42, 10, 2, target);

        var base_row: usize = 0;
        var s0_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_GEMV and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(ceilDiv(65536, kpack.QK4_ROWS_PER_WG), r.gx);
                try std.testing.expectEqual(BASE_ADDR + base_row * @as(u64, 65536) * 4, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 65536) << 32), r.slots.addrs[3]);
                base_row += 1;
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, r.gx);
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, 65536) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(@as(u64, 65536) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 2), base_row);
        try std.testing.expectEqual(@as(usize, 2), s0_step);
    }

    // 6. Resetting draft_vocab_limit back to 0 restores full vocab.
    drafter.setDraftVocabLimit(0);
    try std.testing.expectEqual(@as(u32, 0), drafter.draft_vocab_limit);
}

test "DSpark Wave 18 parseDraftVocabMode and parseHotForce contracts" {
    try std.testing.expectEqual(@as(u32, 65536), HOT_VOCAB_MAX);
    try std.testing.expectEqual(@as(u32, 32768), DEFAULT_HOT_VOCAB);
    try std.testing.expectEqual(@as(u32, 0xFFFFFFFF), HOT_RANK_NONE);

    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode(null));
    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode(""));
    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode(" \t\r\n"));
    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode("invalid"));
    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode("-1024"));
    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode("+32768"));
    try std.testing.expectEqual(VocabMode{ .hot = DEFAULT_HOT_VOCAB }, parseDraftVocabMode("99999999999"));

    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode("0"));
    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode(" 0\n"));
    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode("full"));
    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode("FULL"));
    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode(" Full\t"));
    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode("200058"));
    try std.testing.expectEqual(VocabMode.full, parseDraftVocabMode("500000"));

    try std.testing.expectEqual(VocabMode{ .hot = MIN_DRAFT_VOCAB }, parseDraftVocabMode("1"));
    try std.testing.expectEqual(VocabMode{ .hot = MIN_DRAFT_VOCAB }, parseDraftVocabMode("500"));
    try std.testing.expectEqual(VocabMode{ .hot = 1024 }, parseDraftVocabMode("1024"));
    try std.testing.expectEqual(VocabMode{ .hot = 16384 }, parseDraftVocabMode("16384"));
    try std.testing.expectEqual(VocabMode{ .hot = 32768 }, parseDraftVocabMode(" 32768\n"));
    try std.testing.expectEqual(VocabMode{ .hot = 65536 }, parseDraftVocabMode("65536"));

    try std.testing.expectEqual(VocabMode{ .prefix = 65537 }, parseDraftVocabMode("65537"));
    try std.testing.expectEqual(VocabMode{ .prefix = 98304 }, parseDraftVocabMode("98304"));
    try std.testing.expectEqual(VocabMode{ .prefix = 131072 }, parseDraftVocabMode("131072"));
    try std.testing.expectEqual(VocabMode{ .prefix = 200057 }, parseDraftVocabMode("200057"));

    try std.testing.expect(!parseHotForce(null));
    try std.testing.expect(!parseHotForce(""));
    try std.testing.expect(!parseHotForce("0"));
    try std.testing.expect(!parseHotForce("true"));
    try std.testing.expect(!parseHotForce("10"));
    try std.testing.expect(parseHotForce("1"));
    try std.testing.expect(parseHotForce(" 1\r\n"));
}

test "DSpark Wave 18 buildHotVocabRanking pins specials, sorts by L2 norm, and is exact inverse" {
    const a = std.testing.allocator;
    const rank_u: usize = RANK;

    // 1. Small deterministic ordering, tie-breaking, and inverse check.
    {
        const vc: u32 = 300;
        const max_hot: u32 = 264;
        const w1 = try a.alloc(u16, @as(usize, vc) * rank_u);
        defer a.free(w1);
        @memset(w1, 0);

        // Give non-pinned tokens distinct norms and an exact tie (260 vs 270 -> 260 wins).
        w1[280 * rank_u + 0] = f32ToBf16(10.0);
        w1[270 * rank_u + 0] = f32ToBf16(5.0);
        w1[260 * rank_u + 0] = f32ToBf16(5.0);
        w1[290 * rank_u + 0] = f32ToBf16(3.0);
        w1[290 * rank_u + 1] = f32ToBf16(4.0);
        w1[258 * rank_u + 0] = f32ToBf16(2.0);
        w1[299 * rank_u + 0] = f32ToBf16(1.0);

        const r1 = try buildHotVocabRanking(a, w1, vc, max_hot);
        defer a.free(r1.hot_ids);
        defer a.free(r1.hot_rank);
        const r2 = try buildHotVocabRanking(a, w1, vc, max_hot);
        defer a.free(r2.hot_ids);
        defer a.free(r2.hot_rank);

        try std.testing.expectEqualSlices(u32, r1.hot_ids, r2.hot_ids);
        try std.testing.expectEqualSlices(u32, r1.hot_rank, r2.hot_rank);
        try std.testing.expectEqual(@as(usize, max_hot), r1.hot_ids.len);
        try std.testing.expectEqual(@as(usize, vc), r1.hot_rank.len);

        for (0..256) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(i)), r1.hot_ids[i]);
            try std.testing.expectEqual(@as(u32, @intCast(i)), r1.hot_rank[i]);
        }

        // Remaining sorted: 280 (100), then tie at 25 -> 260, 270, 290, then 258 (4), 299 (1), then zero-norm ties 256, 257.
        const exp_tail = [_]u32{ 280, 260, 270, 290, 258, 299, 256, 257 };
        try std.testing.expectEqualSlices(u32, &exp_tail, r1.hot_ids[256..264]);

        for (r1.hot_ids, 0..) |id, slot| {
            try std.testing.expectEqual(@as(u32, @intCast(slot)), r1.hot_rank[id]);
        }
        var active_cnt: usize = 0;
        for (r1.hot_rank, 0..) |rk, tok| {
            if (rk != HOT_RANK_NONE) {
                try std.testing.expectEqual(@as(u32, @intCast(tok)), r1.hot_ids[rk]);
                active_cnt += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, max_hot), active_cnt);
        try std.testing.expectEqual(HOT_RANK_NONE, r1.hot_rank[259]);
    }

    // 2. Full UNPADDED_VOCAB pins 0..255 and tail specials 199998..200057 (including EOS 199999) first.
    {
        const vc: u32 = UNPADDED_VOCAB;
        const max_hot: u32 = 324;
        const w1 = try a.alloc(u16, @as(usize, vc) * rank_u);
        defer a.free(w1);
        @memset(w1, 0);

        w1[149876 * rank_u + 0] = f32ToBf16(93.0);
        w1[120000 * rank_u + 0] = f32ToBf16(136.0);
        w1[50000 * rank_u + 0] = f32ToBf16(101.0);
        w1[199999 * rank_u + 0] = f32ToBf16(0.25);

        const res = try buildHotVocabRanking(a, w1, vc, max_hot);
        defer a.free(res.hot_ids);
        defer a.free(res.hot_rank);

        for (0..256) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(i)), res.hot_ids[i]);
            try std.testing.expectEqual(@as(u32, @intCast(i)), res.hot_rank[i]);
        }
        for (0..60) |i| {
            const spec_id: u32 = 199998 + @as(u32, @intCast(i));
            try std.testing.expectEqual(spec_id, res.hot_ids[256 + i]);
            try std.testing.expectEqual(@as(u32, @intCast(256 + i)), res.hot_rank[spec_id]);
        }
        try std.testing.expectEqual(@as(u32, 120000), res.hot_ids[316]);
        try std.testing.expectEqual(@as(u32, 50000), res.hot_ids[317]);
        try std.testing.expectEqual(@as(u32, 149876), res.hot_ids[318]);
        try std.testing.expectEqual(@as(u32, 316), res.hot_rank[120000]);
        try std.testing.expectEqual(@as(u32, 317), res.hot_rank[50000]);
        try std.testing.expectEqual(@as(u32, 318), res.hot_rank[149876]);
        try std.testing.expectEqual(@as(u32, 257), res.hot_rank[199999]);
    }
}

test "DSpark Wave 18 foldBatchWorker hot packing and vktf hot_ids cache reconstruction" {
    const a = std.testing.allocator;
    const h: usize = HIDDEN_SIZE;
    const lm_tiles: usize = h / kpack.QK4_TILE_ELEMS;
    const lm_row_bytes: usize = lm_tiles * kpack.QK4_TILE_BYTES;

    const abs_off: usize = 100;
    const batch_n: usize = 4;
    const hot_max: u32 = 4;

    const raw_f32 = try a.alloc(f32, batch_n * h);
    defer a.free(raw_f32);
    for (0..batch_n) |r| {
        for (0..h) |d| {
            const sign: f32 = if (((r + d) & 1) == 0) 1.0 else -1.0;
            raw_f32[r * h + d] = sign * @as(f32, @floatFromInt(r + 1)) * 0.1 * @as(f32, @floatFromInt((d % 17) + 1));
        }
    }

    const hw_t = try a.alloc(f64, @as(usize, RANK) * h);
    defer a.free(hw_t);
    @memset(hw_t, 0.0);
    for (0..RANK) |rk| hw_t[rk * h + rk] = 0.5;
    var hb: [HIDDEN_SIZE]f64 = @splat(0.0);
    hb[0] = 1.0;
    hb[1] = 2.0;

    const phi_dst = try a.alloc(u8, batch_n * kpack.QK4_TILE_BYTES);
    defer a.free(phi_dst);
    const beta_dst = try a.alloc(f32, batch_n);
    defer a.free(beta_dst);
    const hot_lm = try a.alloc(u8, @as(usize, hot_max) * lm_row_bytes);
    defer a.free(hot_lm);
    @memset(hot_lm, 0);
    const hot_phi = try a.alloc(u8, @as(usize, hot_max) * kpack.QK4_TILE_BYTES);
    defer a.free(hot_phi);
    @memset(hot_phi, 0);
    const hot_beta = try a.alloc(f32, hot_max);
    defer a.free(hot_beta);
    @memset(hot_beta, -999.0);

    var hot_rank: [abs_off + batch_n]u32 = @splat(HOT_RANK_NONE);
    hot_rank[abs_off + 1] = 2;
    hot_rank[abs_off + 3] = 0;

    foldBatchWorker(.{
        .ggml_type = .f32,
        .raw = std.mem.sliceAsBytes(raw_f32),
        .row_raw_bytes = h * 4,
        .hw_t_f64 = hw_t,
        .hb_f64 = &hb,
        .phi_dst = phi_dst,
        .beta_dst = beta_dst,
        .hot_rank = &hot_rank,
        .hot_lm_head_dst = hot_lm,
        .hot_phi_dst = hot_phi,
        .hot_beta_dst = hot_beta,
        .hot_max = hot_max,
        .abs_row_offset = abs_off,
        .row_start = 0,
        .row_end = batch_n,
    });

    try std.testing.expectEqualSlices(u8, phi_dst[1 * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES], hot_phi[2 * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES]);
    try std.testing.expectEqualSlices(u8, phi_dst[3 * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES], hot_phi[0 * kpack.QK4_TILE_BYTES ..][0..kpack.QK4_TILE_BYTES]);
    try std.testing.expectEqual(beta_dst[1], hot_beta[2]);
    try std.testing.expectEqual(beta_dst[3], hot_beta[0]);
    try std.testing.expectEqual(@as(f32, -999.0), hot_beta[1]);
    try std.testing.expectEqual(@as(f32, -999.0), hot_beta[3]);

    var rec_tile: [256]f32 = undefined;
    dequantQk4_256TileForTest(hot_lm[0 * lm_row_bytes ..][0..kpack.QK4_TILE_BYTES], &rec_tile);
    for (0..256) |j| {
        try std.testing.expectApproxEqAbs(raw_f32[3 * h + j], rec_tile[j], 1.2);
    }

    // Verify warm-cache hot_ids -> hot_rank_host reconstruction from a .vktf file.
    const tmp_vktf = "/tmp/vulkan_tf_dspark_hot_ids_test.vktf";
    defer {
        const z = a.dupeSentinel(u8, tmp_vktf, 0) catch unreachable;
        defer a.free(z);
        if (comptime is_windows) {
            const w32 = struct {
                extern "kernel32" fn DeleteFileA([*:0]const u8) callconv(.winapi) i32;
            };
            _ = w32.DeleteFileA(z.ptr);
        } else {
            const px = struct {
                extern "c" fn unlink([*:0]const u8) c_int;
            };
            _ = px.unlink(z.ptr);
        }
    }
    const fp: u64 = 0xCAFE_BEEF_1234_5678;
    const ids = [_]u32{ 10, 199999, 149876, 42 };
    var w = pack_cache.Writer.init(a);
    defer w.deinit();
    try w.addBytes("hot_ids", 1, ids.len, FORMAT_U32, std.mem.sliceAsBytes(&ids));
    try w.saveToPath(tmp_vktf, fp);

    const rebuilt = loadHotRankFromCacheFile(a, tmp_vktf, fp, UNPADDED_VOCAB, ids.len) orelse return error.TestUnexpectedResult;
    defer a.free(rebuilt);
    try std.testing.expectEqual(@as(u32, 0), rebuilt[10]);
    try std.testing.expectEqual(@as(u32, 1), rebuilt[199999]);
    try std.testing.expectEqual(@as(u32, 2), rebuilt[149876]);
    try std.testing.expectEqual(@as(u32, 3), rebuilt[42]);
    try std.testing.expectEqual(HOT_RANK_NONE, rebuilt[11]);
}

test "DSpark Wave 18 configureForPrompt coverage guard and hot vs full encodeDraftBlock dispatch" {
    const a = std.testing.allocator;
    const vk = @import("vk.zig");

    const P_PREP: vk.VkPipeline = 101;
    const P_INIT: vk.VkPipeline = 102;
    const P_RESID: vk.VkPipeline = 103;
    const P_QKV: vk.VkPipeline = 104;
    const P_ATTN: vk.VkPipeline = 105;
    const P_SWIGLU: vk.VkPipeline = 106;
    const P_KAPPA: vk.VkPipeline = 107;
    const P_RECURRENT: vk.VkPipeline = 108;
    const P_LOGITS_S0: vk.VkPipeline = 109;
    const P_LOGITS_S1: vk.VkPipeline = 110;
    const P_EMBED: vk.VkPipeline = 201;
    const P_F32_TO_F16: vk.VkPipeline = 202;
    const P_GEMV: vk.VkPipeline = 203;
    const P_WMMA_M16: vk.VkPipeline = 204;
    const P_WMMA: vk.VkPipeline = 205;
    const P_SPLITK: vk.VkPipeline = 206;

    const DispatchRec = struct {
        pipe: vk.VkPipeline,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        count: usize = 0,
        recs: [256]DispatchRec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{
                    .pipe = self.cur_pipe,
                    .gx = gx,
                    .gy = gy,
                    .gz = gz,
                    .slots = self.cur_slots,
                };
            }
            self.count += 1;
        }
        fn barrier(_: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.barrier;

    const hot_rank = try a.alloc(u32, UNPADDED_VOCAB);
    defer a.free(hot_rank);
    @memset(hot_rank, HOT_RANK_NONE);
    hot_rank[149876] = 400;
    hot_rank[120000] = 401;
    hot_rank[50000] = 402;
    hot_rank[10] = 10;
    hot_rank[80000] = 40000;

    const LM_HEAD_ADDR: u64 = 0x200000;
    const PHI_ADDR: u64 = 0x210000;
    const BETA_ADDR: u64 = 0x220000;
    const HOT_LM_HEAD_ADDR: u64 = 0x300000;
    const HOT_PHI_ADDR: u64 = 0x310000;
    const HOT_BETA_ADDR: u64 = 0x320000;
    const HOT_IDS_ADDR: u64 = 0x330000;
    const BASE_ADDR: u64 = 0x400000;
    const REACH_ADDR: u64 = 0x410000;

    var drafter: DSparkDrafter = .{
        .a = a,
        .ctx = &ctx,
        .w = .{
            .ctx = &ctx,
            .phi = .{ .gpu_addr = PHI_ADDR },
            .beta = .{ .gpu_addr = BETA_ADDR },
            .hot_lm_head = .{ .gpu_addr = HOT_LM_HEAD_ADDR },
            .hot_phi = .{ .gpu_addr = HOT_PHI_ADDR },
            .hot_beta = .{ .gpu_addr = HOT_BETA_ADDR },
            .hot_ids = .{ .gpu_addr = HOT_IDS_ADDR },
            .hot_rank_host = hot_rank,
        },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 512,
        .use_wmma = true,
        .vocab_mode = .{ .hot = DEFAULT_HOT_VOCAB },
        .hot_force = false,
        .hot_active = false,
        .rings = .{ 512, 512, 512 },
        .reach_buf = .{ .gpu_addr = REACH_ADDR },
        .base_ref = .{ .gpu_addr = BASE_ADDR },
        .stats_buf = .{ .gpu_addr = 0x420000 },
    };

    const target = TargetRefs{
        .token_embd = .{},
        .embed_norm = .{},
        .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
        .unpadded_vocab = 200064,
        .use_wmma = true,
        .embed_norm_pipe = .{ .handle = P_EMBED },
        .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
        .gemv_qk4 = .{ .handle = P_GEMV },
        .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
        .gemm_wmma_qk4 = .{ .handle = P_WMMA },
        .split_k_reduce = .{ .handle = P_SPLITK },
    };

    // 1. Prompt-coverage guard: 3/4 (75%) enables hot vocab, 2/4 (50%) and rank >= 32768 auto-disable, hot_force overrides.
    const prompt_75 = [_]u32{ 149876, 120000, 50000, 99999 };
    drafter.configureForPrompt(&prompt_75);
    try std.testing.expect(drafter.hot_active);
    try std.testing.expect(drafter.isHotVocabActive());
    try std.testing.expectEqual(@as(u32, 32768), drafter.activeDraftVocab(200064));

    const prompt_50 = [_]u32{ 149876, 120000, 80000, 250000 };
    drafter.configureForPrompt(&prompt_50);
    try std.testing.expect(!drafter.hot_active);
    try std.testing.expect(!drafter.isHotVocabActive());
    try std.testing.expectEqual(UNPADDED_VOCAB, drafter.activeDraftVocab(200064));

    // With hot_k = 65536, token 80000 (rank 40000) becomes a hit -> 3/4 = 75% enables hot vocab.
    drafter.vocab_mode = .{ .hot = 65536 };
    drafter.configureForPrompt(&prompt_50);
    try std.testing.expect(drafter.hot_active);
    try std.testing.expectEqual(@as(u32, 65536), drafter.activeDraftVocab(200064));

    // Rare prompt (<75%) falls back to full unless hot_force is enabled.
    const prompt_rare = [_]u32{ 99991, 99992, 99993, 99994 };
    drafter.vocab_mode = .{ .hot = DEFAULT_HOT_VOCAB };
    drafter.configureForPrompt(&prompt_rare);
    try std.testing.expect(!drafter.hot_active);
    drafter.hot_force = true;
    drafter.configureForPrompt(&prompt_rare);
    try std.testing.expect(drafter.hot_active);
    drafter.hot_force = false;

    // Empty prompt keeps hot vocab enabled; .full and .prefix keep it disabled even with hot_force.
    drafter.configureForPrompt(&.{});
    try std.testing.expect(drafter.hot_active);
    drafter.hot_force = true;
    drafter.vocab_mode = .full;
    drafter.configureForPrompt(&prompt_75);
    try std.testing.expect(!drafter.hot_active);
    try std.testing.expectEqual(UNPADDED_VOCAB, drafter.activeDraftVocab(200064));
    drafter.vocab_mode = .{ .prefix = 98304 };
    drafter.configureForPrompt(&prompt_75);
    try std.testing.expect(!drafter.hot_active);
    try std.testing.expectEqual(@as(u32, 98304), drafter.activeDraftVocab(200064));
    drafter.hot_force = false;

    // 2. Hot path encodeDraftBlock binds hot_lm_head, hot_phi, hot_beta, and Slot 5 = hot_ids on logits_stage1.
    drafter.vocab_mode = .{ .hot = DEFAULT_HOT_VOCAB };
    drafter.configureForPrompt(&prompt_75);
    try std.testing.expect(drafter.isHotVocabActive());
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, MAX_DRAFT_DEPTH, target);

        var base_n: usize = 0;
        var s0_step: usize = 0;
        var s1_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == HOT_LM_HEAD_ADDR) {
                try std.testing.expectEqual(@as(u32, 512), r.gx);
                try std.testing.expectEqual(@as(u32, 1), r.gz);
                try std.testing.expectEqual(BASE_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH) | (@as(u64, 32768) << 32), r.slots.addrs[3]);
                try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 1) << 32), r.slots.addrs[4]);
                base_n += 1;
            } else if (r.pipe == P_WMMA_M16) {
                try std.testing.expect(r.slots.addrs[1] != LM_HEAD_ADDR);
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(kdsp.LOGITS_STAGE0_GROUPS, r.gx);
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, 32768) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(HOT_PHI_ADDR, r.slots.addrs[1]);
                try std.testing.expectEqual(HOT_BETA_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, 32768) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                try std.testing.expectEqual(@as(u64, kdsp.LOGITS_STAGE0_GROUPS) | (@as(u64, @intCast(s1_step)) << 32), r.slots.addrs[4]);
                try std.testing.expectEqual(HOT_IDS_ADDR, r.slots.addrs[5]);
                s1_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s0_step);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s1_step);
    }

    // 3. Auto-fallback to full 200K vocab binds target.lm_head_qk4, phi, beta, and explicitly zeroes Slot 5 on logits_stage1.
    drafter.configureForPrompt(&prompt_rare);
    try std.testing.expect(!drafter.isHotVocabActive());
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, MAX_DRAFT_DEPTH, target);

        var base_n: usize = 0;
        var s0_step: usize = 0;
        var s1_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(ceilDiv(UNPADDED_VOCAB, kpack.WMMA_TILE_N), r.gx);
                try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH) | (@as(u64, UNPADDED_VOCAB) << 32), r.slots.addrs[3]);
                base_n += 1;
            } else if (r.pipe == P_WMMA_M16) {
                try std.testing.expect(r.slots.addrs[1] != HOT_LM_HEAD_ADDR);
            } else if (r.pipe == P_LOGITS_S0) {
                try std.testing.expectEqual(BASE_ADDR + s0_step * @as(u64, UNPADDED_VOCAB) * 4, r.slots.addrs[0]);
                try std.testing.expectEqual(PHI_ADDR, r.slots.addrs[1]);
                try std.testing.expectEqual(BETA_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(@as(u64, UNPADDED_VOCAB) | (@as(u64, @intCast(s0_step)) << 32), r.slots.addrs[6]);
                s0_step += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                try std.testing.expectEqual(@as(u64, 0), r.slots.addrs[5]);
                s1_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s0_step);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_DEPTH), s1_step);
    }

    // 4. Prefix mode (98304) uses target.lm_head_qk4, phi, beta, and Slot 5 = 0; reset() restores default hot_active.
    drafter.vocab_mode = .{ .prefix = 98304 };
    drafter.configureForPrompt(&prompt_75);
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlock(&enc, 42, 10, 2, target);

        var base_n: usize = 0;
        var s1_step: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) {
                try std.testing.expectEqual(ceilDiv(98304, kpack.WMMA_TILE_N), r.gx);
                try std.testing.expectEqual(@as(u64, 2) | (@as(u64, 98304) << 32), r.slots.addrs[3]);
                base_n += 1;
            } else if (r.pipe == P_LOGITS_S1) {
                try std.testing.expectEqual(@as(u64, 0), r.slots.addrs[5]);
                s1_step += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), base_n);
        try std.testing.expectEqual(@as(usize, 2), s1_step);
    }

    drafter.vocab_mode = .{ .hot = DEFAULT_HOT_VOCAB };
    drafter.hot_active = false;
    drafter.reset();
    try std.testing.expect(drafter.isHotVocabActive());
}

test "DSpark Wave 20b dynamic reach threshold and Step 5 kappa/f32_to_f16 overlap" {
    const vk = @import("vk.zig");
    const P_PREP: vk.VkPipeline = 101;
    const P_INIT: vk.VkPipeline = 102;
    const P_RESID: vk.VkPipeline = 103;
    const P_QKV: vk.VkPipeline = 104;
    const P_ATTN: vk.VkPipeline = 105;
    const P_SWIGLU: vk.VkPipeline = 106;
    const P_KAPPA: vk.VkPipeline = 107;
    const P_RECURRENT: vk.VkPipeline = 108;
    const P_LOGITS_S0: vk.VkPipeline = 109;
    const P_LOGITS_S1: vk.VkPipeline = 110;
    const P_EMBED: vk.VkPipeline = 201;
    const P_F32_TO_F16: vk.VkPipeline = 202;
    const P_WMMA_M16: vk.VkPipeline = 203;
    const P_GEMV: vk.VkPipeline = 204;
    const P_SPLITK: vk.VkPipeline = 205;

    const Rec = struct {
        pipe: vk.VkPipeline,
        epoch: usize,
        gx: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        epoch: usize = 0,
        count: usize = 0,
        recs: [512]Rec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, _: u32, _: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{ .pipe = self.cur_pipe, .epoch = self.epoch, .gx = gx, .slots = self.cur_slots };
                self.count += 1;
            }
        }
        fn pipelineBarrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).epoch += 1;
        }
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.pipelineBarrier;

    const X_NORM_ADDR: u64 = 0x110000;
    const X_F16_ADDR: u64 = 0x120000;
    const NEWEST_F_ADDR: u64 = 0x130000;
    const KAPPA_ADDR: u64 = 0x140000;
    const BASE_ADDR: u64 = 0x150000;
    const LM_HEAD_ADDR: u64 = 0x160000;
    const REACH_ADDR: u64 = 0x170000;

    var drafter: DSparkDrafter = .{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{
            .ctx = &ctx,
            .rnn_kappa = .{ .gpu_addr = 0x20000 },
            .rnn_bias = .{ .gpu_addr = 0x21000 },
            .rnn_rec = .{ .gpu_addr = 0x22000 },
            .markov_w1 = .{ .gpu_addr = 0x23000 },
            .phi = .{ .gpu_addr = 0x24000 },
            .beta = .{ .gpu_addr = 0x25000 },
        },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 4096,
        .rings = .{ 512, 4096, 512 },
        .reach_buf = .{ .gpu_addr = REACH_ADDR },
        .x_norm = .{ .gpu_addr = X_NORM_ADDR },
        .x_f16 = .{ .gpu_addr = X_F16_ADDR },
        .newest_f = .{ .gpu_addr = NEWEST_F_ADDR },
        .kappa_ref = .{ .gpu_addr = KAPPA_ADDR },
        .base_ref = .{ .gpu_addr = BASE_ADDR },
        .use_wmma = true,
    };

    const target = TargetRefs{
        .embed_norm_pipe = .{ .handle = P_EMBED },
        .token_embd = .{ .gpu_addr = 0x30000 },
        .embed_norm = .{ .gpu_addr = 0x31000 },
        .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
        .unpadded_vocab = UNPADDED_VOCAB,
        .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
        .gemv_qk4 = .{ .handle = P_GEMV },
        .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
        .split_k_reduce = .{ .handle = P_SPLITK },
        .use_wmma = true,
    };

    // 1. WMMA d=7 with dynamic threshold 0.38 overlaps kappa + f32_to_f16 in the exact same barrier epoch before WMMA base_logits.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        const dyn_t: f32 = 0.38;
        drafter.encodeDraftBlockWithThresh(&enc, 777, 10, MAX_DRAFT_DEPTH, target, dyn_t);

        const exp_slot4: u64 = @as(u64, 777) | (@as(u64, @as(u32, @bitCast(dyn_t))) << 32);
        try std.testing.expectEqual(P_PREP, rec.recs[0].pipe);
        try std.testing.expectEqual(exp_slot4, rec.recs[0].slots.addrs[4]);

        var kappa_rec: ?Rec = null;
        var cast_rec: ?Rec = null;
        var base_rec: ?Rec = null;
        var first_rec_step: ?Rec = null;
        for (rec.recs[0..rec.count]) |r| {
            if (r.pipe == P_KAPPA) kappa_rec = r;
            if (r.pipe == P_F32_TO_F16) cast_rec = r;
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] == LM_HEAD_ADDR) base_rec = r;
            if (r.pipe == P_RECURRENT and first_rec_step == null) first_rec_step = r;
        }
        try std.testing.expect(kappa_rec != null);
        try std.testing.expect(cast_rec != null);
        try std.testing.expect(base_rec != null);
        try std.testing.expect(first_rec_step != null);
        try std.testing.expectEqual(kdsp.RECURRENT_GROUPS, first_rec_step.?.gx);

        // Exact zero barriers between kappa and f32_to_f16, 1 shared barrier before base_logits, 1 barrier before recurrent step 0.
        try std.testing.expectEqual(kappa_rec.?.epoch, cast_rec.?.epoch);
        try std.testing.expectEqual(kappa_rec.?.epoch + 1, base_rec.?.epoch);
        try std.testing.expectEqual(base_rec.?.epoch + 1, first_rec_step.?.epoch);

        try std.testing.expectEqual(X_NORM_ADDR, kappa_rec.?.slots.addrs[0]);
        try std.testing.expectEqual(NEWEST_F_ADDR, kappa_rec.?.slots.addrs[1]);
        try std.testing.expectEqual(KAPPA_ADDR, kappa_rec.?.slots.addrs[4]);
        try std.testing.expectEqual(X_NORM_ADDR + @as(u64, HIDDEN_SIZE) * 4, cast_rec.?.slots.addrs[0]);
        try std.testing.expectEqual(X_F16_ADDR, cast_rec.?.slots.addrs[1]);
        try std.testing.expectEqual(@as(u64, MAX_DRAFT_DEPTH * HIDDEN_SIZE), cast_rec.?.slots.addrs[2]);
        try std.testing.expectEqual(X_F16_ADDR, base_rec.?.slots.addrs[0]);
        try std.testing.expectEqual(BASE_ADDR, base_rec.?.slots.addrs[2]);
    }

    // 2. encodeDraftBlock wrapper and invalid/default thresholds preserve slot 4 hi == 0 for 100% backward compatibility.
    for ([_]f32{ kdsp.REACH_EARLY_EXIT_THRESH_F32, 0.0, -0.5, std.math.nan(f32) }) |t_val| {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlockWithThresh(&enc, 55, 10, 2, target, t_val);
        try std.testing.expectEqual(@as(u64, 55), rec.recs[0].slots.addrs[4]);
    }

    // 3. Non-WMMA path stays 100% FP32 with zero f32_to_f16 dispatches and intact base GEMV -> barrier -> kappa -> barrier.
    {
        var no_wmma = drafter;
        no_wmma.use_wmma = false;
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        no_wmma.encodeDraftBlockWithThresh(&enc, 88, 10, 2, target, 0.25);
        try std.testing.expect(rec.count <= rec.recs.len);

        const exp_slot4: u64 = @as(u64, 88) | (@as(u64, @as(u32, @bitCast(@as(f32, 0.25)))) << 32);
        try std.testing.expectEqual(exp_slot4, rec.recs[0].slots.addrs[4]);

        var base_epoch: ?usize = null;
        var kappa_epoch: ?usize = null;
        var rec_epoch: ?usize = null;
        for (rec.recs[0..rec.count]) |r| {
            try std.testing.expect(r.pipe != P_F32_TO_F16);
            try std.testing.expect(r.pipe != P_WMMA_M16);
            if (r.pipe == P_GEMV and r.slots.addrs[1] == LM_HEAD_ADDR) base_epoch = r.epoch;
            if (r.pipe == P_KAPPA) kappa_epoch = r.epoch;
            if (r.pipe == P_RECURRENT and rec_epoch == null) rec_epoch = r.epoch;
        }
        try std.testing.expect(base_epoch != null);
        try std.testing.expect(kappa_epoch != null);
        try std.testing.expect(rec_epoch != null);
        try std.testing.expectEqual(base_epoch.? + 1, kappa_epoch.?);
        try std.testing.expectEqual(kappa_epoch.? + 1, rec_epoch.?);
    }

    // 4. WMMA drafter with d == 1 skips f32_to_f16 in Step 5 and uses FP32 GEMV for single-row base logits.
    {
        var rec = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec) };
        drafter.encodeDraftBlockWithThresh(&enc, 99, 10, 1, target, 0.38);

        var gemv_base: usize = 0;
        for (rec.recs[0..rec.count]) |r| {
            try std.testing.expect(r.pipe != P_F32_TO_F16);
            if (r.pipe == P_GEMV and r.slots.addrs[1] == LM_HEAD_ADDR) gemv_base += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), gemv_base);
    }
}

test "DSpark Wave 21 ScratchLayout disjointness between absorb and draft Steps 0..3" {
    const ovl_fn: *const fn (*DSparkDrafter, *gpu.Encoder, gpu.BufferRef, u32, u32, u32, u32, u32, TargetRefs, f32) void = &DSparkDrafter.encodeAbsorbAndDraftWithThresh;
    std.mem.doNotOptimizeAway(ovl_fn);

    const layout = computeScratchLayout();
    const Region = struct { start: usize, size: usize };

    const abs_regions = [_]Region{
        .{ .start = layout.abs_fused, .size = 4 * @as(usize, ABSORB_CHUNK) * HIDDEN_SIZE * 4 },
        .{ .start = layout.abs_x_f16, .size = ABS_X_F16_BYTES },
        .{ .start = layout.abs_k_raw, .size = 3 * @as(usize, ABSORB_CHUNK) * KV_DIM * 4 },
        .{ .start = layout.abs_v_raw, .size = 3 * @as(usize, ABSORB_CHUNK) * KV_DIM * 4 },
        .{ .start = layout.newest_f, .size = @as(usize, HIDDEN_SIZE) * 4 },
        .{ .start = layout.splitk, .size = SPLITK_BUF_BYTES },
    };
    const draft03_regions = [_]Region{
        .{ .start = layout.anchor, .size = @as(usize, HIDDEN_SIZE) * 4 },
        .{ .start = layout.x, .size = @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4 },
        .{ .start = layout.resid, .size = @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4 },
        .{ .start = layout.x_norm, .size = @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4 },
        .{ .start = layout.x_f16, .size = X_F16_BYTES },
    };

    for (abs_regions) |r| {
        try std.testing.expectEqual(@as(usize, 0), r.start % 256);
        try std.testing.expect(r.size > 0);
        try std.testing.expect(r.start + r.size <= layout.total_bytes);
    }
    for (draft03_regions) |r| {
        try std.testing.expectEqual(@as(usize, 0), r.start % 256);
        try std.testing.expect(r.size > 0);
        try std.testing.expect(r.start + r.size <= layout.total_bytes);
    }

    for (abs_regions, 0..) |a, i| {
        for (abs_regions[i + 1 ..]) |b| {
            try std.testing.expect(a.start + a.size <= b.start or b.start + b.size <= a.start);
        }
        for (draft03_regions) |d| {
            try std.testing.expect(a.start + a.size <= d.start or d.start + d.size <= a.start);
        }
    }
    for (draft03_regions, 0..) |a, i| {
        for (draft03_regions[i + 1 ..]) |b| {
            try std.testing.expect(a.start + a.size <= b.start or b.start + b.size <= a.start);
        }
    }
}

test "DSpark Wave 21 encodeAbsorbAndDraftWithThresh lockstep overlap, barrier savings, and committed parity" {
    const a = std.testing.allocator;
    const vk = @import("vk.zig");

    const P_PREP: vk.VkPipeline = 101;
    const P_FUSE: vk.VkPipeline = 102;
    const P_CTX_KV: vk.VkPipeline = 103;
    const P_INIT: vk.VkPipeline = 104;
    const P_RESID: vk.VkPipeline = 105;
    const P_QKV: vk.VkPipeline = 106;
    const P_ATTN: vk.VkPipeline = 107;
    const P_SWIGLU: vk.VkPipeline = 108;
    const P_KAPPA: vk.VkPipeline = 109;
    const P_RECURRENT: vk.VkPipeline = 110;
    const P_LOGITS_S0: vk.VkPipeline = 111;
    const P_LOGITS_S1: vk.VkPipeline = 112;
    const P_EMBED: vk.VkPipeline = 201;
    const P_F32_TO_F16: vk.VkPipeline = 202;
    const P_GEMV: vk.VkPipeline = 203;
    const P_WMMA_M16: vk.VkPipeline = 204;
    const P_WMMA: vk.VkPipeline = 205;
    const P_SPLITK: vk.VkPipeline = 206;

    const Rec = struct {
        pipe: vk.VkPipeline,
        epoch: usize,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        epoch: usize = 0,
        count: usize = 0,
        recs: []Rec,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{
                    .pipe = self.cur_pipe,
                    .epoch = self.epoch,
                    .gx = gx,
                    .gy = gy,
                    .gz = gz,
                    .slots = self.cur_slots,
                };
            }
            self.count += 1;
        }
        fn pipelineBarrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).epoch += 1;
        }
    };

    const ser_buf = try a.alloc(Rec, 2048);
    defer a.free(ser_buf);
    const ovl_buf = try a.alloc(Rec, 2048);
    defer a.free(ovl_buf);

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.pipelineBarrier;

    const layout = computeScratchLayout();
    const SCRATCH_BASE: u64 = 0x1000_0000;
    const TAPS_ADDR: u64 = 0x2000_0000;
    const LM_HEAD_ADDR: u64 = 0x3000_0000;

    var base_drafter: DSparkDrafter = .{
        .a = a,
        .ctx = &ctx,
        .w = .{
            .ctx = &ctx,
            .fuse_weight = .{ .gpu_addr = 0x10000 },
            .mask_embed = .{ .gpu_addr = 0x11000 },
            .norm = .{ .gpu_addr = 0x12000 },
            .dflare_norm = .{ .gpu_addr = 0x13000 },
            .rnn_bias = .{ .gpu_addr = 0x14000 },
            .rnn_rec = .{ .gpu_addr = 0x15000 },
            .rnn_kappa = .{ .gpu_addr = 0x16000 },
            .markov_w1 = .{ .gpu_addr = 0x17000 },
            .phi = .{ .gpu_addr = 0x18000 },
            .beta = .{ .gpu_addr = 0x19000 },
        },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .fuse_taps = .{ .handle = P_FUSE },
            .context_kv = .{ .handle = P_CTX_KV },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 4096,
        .use_wmma = true,
        .vocab_mode = .full,
        .rings = .{ 512, 4096, 512 },
        .ctx_k = .{ .{ .gpu_addr = 0x4000_0000 }, .{ .gpu_addr = 0x4100_0000 }, .{ .gpu_addr = 0x4200_0000 } },
        .ctx_v = .{ .{ .gpu_addr = 0x4300_0000 }, .{ .gpu_addr = 0x4400_0000 }, .{ .gpu_addr = 0x4500_0000 } },
        .tok_id_buf = .{ .gpu_addr = 0x5000_0000 },
        .state_buf_0 = .{ .gpu_addr = 0x5001_0000 },
        .state_buf_1 = .{ .gpu_addr = 0x5002_0000 },
        .reach_buf = .{ .gpu_addr = 0x5003_0000 },
        .held_buf = .{ .gpu_addr = 0x5004_0000 },
        .probs_buf = .{ .gpu_addr = 0x5005_0000 },
        .abs_fused = .{ .gpu_addr = SCRATCH_BASE + layout.abs_fused },
        .abs_x_f16 = .{ .gpu_addr = SCRATCH_BASE + layout.abs_x_f16 },
        .abs_k_raw = .{ .gpu_addr = SCRATCH_BASE + layout.abs_k_raw },
        .abs_v_raw = .{ .gpu_addr = SCRATCH_BASE + layout.abs_v_raw },
        .newest_f = .{ .gpu_addr = SCRATCH_BASE + layout.newest_f },
        .anchor = .{ .gpu_addr = SCRATCH_BASE + layout.anchor },
        .x_ref = .{ .gpu_addr = SCRATCH_BASE + layout.x },
        .resid = .{ .gpu_addr = SCRATCH_BASE + layout.resid },
        .next_resid = .{ .gpu_addr = SCRATCH_BASE + layout.next_resid },
        .x_norm = .{ .gpu_addr = SCRATCH_BASE + layout.x_norm },
        .y_ref = .{ .gpu_addr = SCRATCH_BASE + layout.y },
        .x_f16 = .{ .gpu_addr = SCRATCH_BASE + layout.x_f16 },
        .q_raw = .{ .gpu_addr = SCRATCH_BASE + layout.q_raw },
        .k_raw = .{ .gpu_addr = SCRATCH_BASE + layout.k_raw },
        .v_raw = .{ .gpu_addr = SCRATCH_BASE + layout.v_raw },
        .q_f16 = .{ .gpu_addr = SCRATCH_BASE + layout.q_f16 },
        .k_f16 = .{ .gpu_addr = SCRATCH_BASE + layout.k_f16 },
        .v_f16 = .{ .gpu_addr = SCRATCH_BASE + layout.v_f16 },
        .attn_out = .{ .gpu_addr = SCRATCH_BASE + layout.attn_out },
        .gate_ref = .{ .gpu_addr = SCRATCH_BASE + layout.gate },
        .up_ref = .{ .gpu_addr = SCRATCH_BASE + layout.up },
        .act_ref = .{ .gpu_addr = SCRATCH_BASE + layout.act },
        .splitk_ref = .{ .gpu_addr = SCRATCH_BASE + layout.splitk },
        .base_ref = .{ .gpu_addr = SCRATCH_BASE + layout.base },
        .kappa_ref = .{ .gpu_addr = SCRATCH_BASE + layout.kappa },
        .lambda_ref = .{ .gpu_addr = SCRATCH_BASE + layout.lambda },
        .stats_buf = .{ .gpu_addr = SCRATCH_BASE + layout.stats },
    };
    for (0..NUM_LAYERS) |li| {
        const baddr: u64 = 0x60000 + @as(u64, @intCast(li)) * 0x10000;
        base_drafter.w.layers[li] = .{
            .input_norm = .{ .gpu_addr = baddr + 0x0100 },
            .post_norm = .{ .gpu_addr = baddr + 0x0200 },
            .q_norm = .{ .gpu_addr = baddr + 0x0300 },
            .k_norm = .{ .gpu_addr = baddr + 0x0400 },
            .k_norm_ctx = .{ .gpu_addr = baddr + 0x0500 },
            .qkv = .{ .gpu_addr = baddr + 0x0600 },
            .k_ctx = .{ .gpu_addr = baddr + 0x0900 },
            .v_ctx = .{ .gpu_addr = baddr + 0x0A00 },
            .o = .{ .gpu_addr = baddr + 0x0B00 },
            .gate_up = .{ .gpu_addr = baddr + 0x0C00 },
            .down = .{ .gpu_addr = baddr + 0x0E00 },
        };
        base_drafter.w.layers[li].deriveFusedViews();
    }

    const tap_row_bytes: u64 = 4 * @as(u64, HIDDEN_SIZE) * 4;
    const absorb_cases = [_]u32{ 0, 1, 2, 4, 8, 70, ABSORB_CHUNK, ABSORB_CHUNK + 1, ABSORB_CHUNK + 4 };
    const depth_cases = [_]u32{ 0, 1, MAX_DRAFT_DEPTH };
    const start_pos: u32 = 25;
    const anchor_tok: u32 = 4321;
    const reach_thresh: f32 = 0.27;
    const exp_prep_slot4: u64 = @as(u64, anchor_tok) | (@as(u64, @as(u32, @bitCast(reach_thresh))) << 32);

    // 1. Full matrix across draft_wmma, absorb_rows (single and multi-chunk), and depth.
    for ([_]bool{ true, false }) |draft_wmma| {
        const target = TargetRefs{
            .token_embd = .{ .gpu_addr = 0x3100_0000 },
            .embed_norm = .{ .gpu_addr = 0x3200_0000 },
            .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
            .unpadded_vocab = UNPADDED_VOCAB,
            .use_wmma = draft_wmma,
            .embed_norm_pipe = .{ .handle = P_EMBED },
            .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
            .gemv_qk4 = .{ .handle = P_GEMV },
            .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
            .gemm_wmma_qk4 = .{ .handle = P_WMMA },
            .split_k_reduce = .{ .handle = P_SPLITK },
        };

        for (absorb_cases) |absorb_rows| {
            for (depth_cases) |depth| {
                const anchor_pos: u32 = start_pos + absorb_rows;

                var ser_drafter = base_drafter;
                ser_drafter.use_wmma = draft_wmma;
                ser_drafter.committed = 13;
                var ser_rec = Recorder{ .recs = ser_buf };
                var ser_enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&ser_rec) };
                ser_drafter.absorb(&ser_enc, .{ .gpu_addr = TAPS_ADDR }, start_pos, absorb_rows, target);
                ser_drafter.encodeDraftBlockWithThresh(&ser_enc, anchor_tok, anchor_pos, depth, target, reach_thresh);
                try std.testing.expect(ser_rec.count <= ser_buf.len);

                var ovl_drafter = base_drafter;
                ovl_drafter.use_wmma = draft_wmma;
                ovl_drafter.committed = 13;
                var ovl_rec = Recorder{ .recs = ovl_buf };
                var ovl_enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&ovl_rec) };
                ovl_drafter.encodeAbsorbAndDraftWithThresh(&ovl_enc, .{ .gpu_addr = TAPS_ADDR }, start_pos, absorb_rows, anchor_tok, anchor_pos, depth, target, reach_thresh);
                try std.testing.expect(ovl_rec.count <= ovl_buf.len);

                const exp_committed: u32 = if (absorb_rows == 0) 13 else start_pos + absorb_rows;
                try std.testing.expectEqual(exp_committed, ser_drafter.committed);
                try std.testing.expectEqual(exp_committed, ovl_drafter.committed);
                try std.testing.expectEqual(ser_rec.count, ovl_rec.count);

                if (absorb_rows == 0 or depth == 0) {
                    try std.testing.expectEqual(ser_rec.epoch, ovl_rec.epoch);
                    for (ser_buf[0..ser_rec.count], ovl_buf[0..ovl_rec.count]) |s, o| {
                        try std.testing.expectEqual(s.pipe, o.pipe);
                        try std.testing.expectEqual(s.epoch, o.epoch);
                        try std.testing.expectEqual(s.gx, o.gx);
                        try std.testing.expectEqual(s.gy, o.gy);
                        try std.testing.expectEqual(s.gz, o.gz);
                        try std.testing.expectEqual(s.slots.addrs, o.slots.addrs);
                    }
                    continue;
                }

                const prefix_rows: u32 = ((absorb_rows - 1) / ABSORB_CHUNK) * ABSORB_CHUNK;
                const final_chunk: u32 = absorb_rows - prefix_rows;
                const final_fits_sk = draft_wmma and final_chunk >= 2 and final_chunk <= 16;
                const exp_saved: usize = if (final_fits_sk) 4 else 3;
                try std.testing.expectEqual(ser_rec.epoch - exp_saved, ovl_rec.epoch);

                const ovl_recs = ovl_buf[0..ovl_rec.count];
                var last_fuse: ?Rec = null;
                var prep_rec: ?Rec = null;
                var embed_rec: ?Rec = null;
                var init_rec: ?Rec = null;
                var first_resid: ?Rec = null;
                var first_step4_idx: ?usize = null;
                var attn_seen: usize = 0;

                for (ovl_recs, 0..) |r, idx| {
                    if (r.pipe == P_FUSE) last_fuse = r;
                    if (r.pipe == P_PREP) prep_rec = r;
                    if (r.pipe == P_EMBED) embed_rec = r;
                    if (r.pipe == P_INIT) init_rec = r;
                    if (r.pipe == P_RESID and first_resid == null) first_resid = r;
                    if (r.pipe == P_ATTN) {
                        const got_committed: u32 = @truncate(r.slots.addrs[6]);
                        try std.testing.expectEqual(exp_committed, got_committed);
                        attn_seen += 1;
                    }
                    if (first_resid != null and first_step4_idx == null and r.epoch > first_resid.?.epoch) {
                        first_step4_idx = idx;
                    }
                }
                try std.testing.expectEqual(@as(usize, NUM_LAYERS), attn_seen);
                try std.testing.expect(last_fuse != null);
                try std.testing.expect(prep_rec != null);
                try std.testing.expect(embed_rec != null);
                try std.testing.expect(init_rec != null);
                try std.testing.expect(first_resid != null);
                try std.testing.expect(first_step4_idx != null);

                const base_epoch = last_fuse.?.epoch;
                try std.testing.expectEqual(TAPS_ADDR + @as(u64, prefix_rows) * tap_row_bytes, last_fuse.?.slots.addrs[0]);
                try std.testing.expectEqual(SCRATCH_BASE + layout.newest_f, last_fuse.?.slots.addrs[4]);
                try std.testing.expectEqual(base_epoch, prep_rec.?.epoch);
                try std.testing.expectEqual(exp_prep_slot4, prep_rec.?.slots.addrs[4]);
                try std.testing.expectEqual(base_epoch + 1, embed_rec.?.epoch);
                try std.testing.expectEqual(base_epoch + 2, init_rec.?.epoch);
                try std.testing.expectEqual(base_epoch + 3, first_resid.?.epoch);

                const exp_kv_proj_pipe: vk.VkPipeline = if (!draft_wmma or final_chunk < 2)
                    P_GEMV
                else if (final_chunk > 16)
                    P_WMMA
                else
                    P_WMMA_M16;
                var kv_proj_n: usize = 0;
                var sk_red_n: usize = 0;
                var ctx_kv_n: usize = 0;
                for (ovl_recs) |r| {
                    if (r.epoch == base_epoch + 1 and r.pipe == exp_kv_proj_pipe) kv_proj_n += 1;
                    if (r.epoch == base_epoch + 2 and r.pipe == P_SPLITK) sk_red_n += 1;
                    if (r.pipe == P_CTX_KV and r.epoch >= base_epoch) {
                        const exp_ctx_epoch: usize = if (final_fits_sk) base_epoch + 3 else base_epoch + 2;
                        try std.testing.expectEqual(exp_ctx_epoch, r.epoch);
                        try std.testing.expectEqual(@as(u64, start_pos + prefix_rows) | (@as(u64, final_chunk) << 32), r.slots.addrs[5]);
                        ctx_kv_n += 1;
                    }
                }
                const exp_kv_proj_n: usize = if (exp_kv_proj_pipe == P_GEMV) NUM_LAYERS * 2 * @as(usize, final_chunk) else NUM_LAYERS * 2;
                try std.testing.expectEqual(exp_kv_proj_n, kv_proj_n);
                try std.testing.expectEqual(@as(usize, if (final_fits_sk) NUM_LAYERS * 2 else 0), sk_red_n);
                try std.testing.expectEqual(@as(usize, NUM_LAYERS), ctx_kv_n);

                // Every Step 4..6 dispatch is bit-identical to serial with exact shifted barrier epoch.
                const step4_start = first_step4_idx.?;
                try std.testing.expectEqual(base_epoch + 4, ovl_recs[step4_start].epoch);
                for (step4_start..ovl_rec.count) |idx| {
                    const s = ser_buf[idx];
                    const o = ovl_recs[idx];
                    try std.testing.expectEqual(s.pipe, o.pipe);
                    try std.testing.expectEqual(s.epoch - exp_saved, o.epoch);
                    try std.testing.expectEqual(s.gx, o.gx);
                    try std.testing.expectEqual(s.gy, o.gy);
                    try std.testing.expectEqual(s.gz, o.gz);
                    try std.testing.expectEqual(s.slots.addrs, o.slots.addrs);
                }
            }
        }
    }

    // 2. WMMA without split_k_reduce or without m16 takes the !fits_sk lockstep path (-3 barriers).
    for ([_]bool{ true, false }) |has_m16| {
        const target_no_sk = TargetRefs{
            .token_embd = .{ .gpu_addr = 0x3100_0000 },
            .embed_norm = .{ .gpu_addr = 0x3200_0000 },
            .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
            .unpadded_vocab = UNPADDED_VOCAB,
            .use_wmma = true,
            .embed_norm_pipe = .{ .handle = P_EMBED },
            .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
            .gemv_qk4 = .{ .handle = P_GEMV },
            .gemm_wmma_qk4_m16 = if (has_m16) .{ .handle = P_WMMA_M16 } else null,
            .gemm_wmma_qk4 = .{ .handle = P_WMMA },
            .split_k_reduce = null,
        };
        var ser_d = base_drafter;
        var ser_r = Recorder{ .recs = ser_buf };
        var ser_e = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&ser_r) };
        ser_d.absorb(&ser_e, .{ .gpu_addr = TAPS_ADDR }, 10, 4, target_no_sk);
        ser_d.encodeDraftBlockWithThresh(&ser_e, anchor_tok, 14, MAX_DRAFT_DEPTH, target_no_sk, reach_thresh);

        var ovl_d = base_drafter;
        var ovl_r = Recorder{ .recs = ovl_buf };
        var ovl_e = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&ovl_r) };
        ovl_d.encodeAbsorbAndDraftWithThresh(&ovl_e, .{ .gpu_addr = TAPS_ADDR }, 10, 4, anchor_tok, 14, MAX_DRAFT_DEPTH, target_no_sk, reach_thresh);

        try std.testing.expectEqual(@as(u32, 14), ovl_d.committed);
        try std.testing.expectEqual(ser_r.count, ovl_r.count);
        try std.testing.expectEqual(ser_r.epoch - 3, ovl_r.epoch);
    }

    // 3. Zero effective vocab with absorb_rows > 0 and depth > 0 still absorbs and updates committed cleanly.
    {
        const target_zero_v = TargetRefs{
            .token_embd = .{ .gpu_addr = 0x3100_0000 },
            .embed_norm = .{ .gpu_addr = 0x3200_0000 },
            .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
            .unpadded_vocab = 0,
            .use_wmma = true,
            .embed_norm_pipe = .{ .handle = P_EMBED },
            .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
            .gemv_qk4 = .{ .handle = P_GEMV },
            .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
            .gemm_wmma_qk4 = .{ .handle = P_WMMA },
            .split_k_reduce = .{ .handle = P_SPLITK },
        };
        var ser_d = base_drafter;
        var ser_r = Recorder{ .recs = ser_buf };
        var ser_e = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&ser_r) };
        ser_d.absorb(&ser_e, .{ .gpu_addr = TAPS_ADDR }, 10, 4, target_zero_v);
        ser_d.encodeDraftBlockWithThresh(&ser_e, anchor_tok, 14, MAX_DRAFT_DEPTH, target_zero_v, reach_thresh);

        var ovl_d = base_drafter;
        var ovl_r = Recorder{ .recs = ovl_buf };
        var ovl_e = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&ovl_r) };
        ovl_d.encodeAbsorbAndDraftWithThresh(&ovl_e, .{ .gpu_addr = TAPS_ADDR }, 10, 4, anchor_tok, 14, MAX_DRAFT_DEPTH, target_zero_v, reach_thresh);

        try std.testing.expectEqual(@as(u32, 14), ovl_d.committed);
        try std.testing.expectEqual(ser_r.count, ovl_r.count);
        try std.testing.expectEqual(ser_r.epoch, ovl_r.epoch);
    }
}

test "DSpark Wave 22 recurrent pipeline requests wave32 and dispatches 16 workgroups" {
    const a = std.testing.allocator;
    const vk = @import("vk.zig");

    const MockDev = struct {
        next_mod: u64 = 1,
        next_pipe: u64 = 100,
        created_count: usize = 0,
        destroyed_count: usize = 0,
        pipe_wave32_req: [16]bool = @splat(false),
        pipe_full_sg: [16]bool = @splat(false),

        fn fromDev(dev: vk.VkDevice) *@This() {
            return @ptrCast(@alignCast(dev));
        }
        fn createShaderModule(dev: vk.VkDevice, _: *const vk.VkShaderModuleCreateInfo, _: ?*const anyopaque, out_mod: *vk.VkShaderModule) callconv(vk.VKAPI_CALL) vk.VkResult {
            const self = fromDev(dev);
            out_mod.* = self.next_mod;
            self.next_mod += 1;
            return vk.VK_SUCCESS;
        }
        fn destroyShaderModule(_: vk.VkDevice, _: vk.VkShaderModule, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}
        fn createComputePipelines(dev: vk.VkDevice, _: vk.VkPipelineCache, count: u32, p_infos: [*]const vk.VkComputePipelineCreateInfo, _: ?*const anyopaque, p_pipes: [*]vk.VkPipeline) callconv(vk.VKAPI_CALL) vk.VkResult {
            const self = fromDev(dev);
            for (0..count) |idx| {
                const stage = p_infos[idx].stage;
                const slot = self.created_count;
                if (slot < self.pipe_wave32_req.len) {
                    if (stage.pNext) |pnext| {
                        const req: *const vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo = @ptrCast(@alignCast(pnext));
                        self.pipe_wave32_req[slot] = (req.requiredSubgroupSize == 32);
                    }
                    self.pipe_full_sg[slot] = (stage.flags & vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) != 0;
                }
                p_pipes[idx] = self.next_pipe;
                self.next_pipe += 1;
                self.created_count += 1;
            }
            return vk.VK_SUCCESS;
        }
        fn destroyPipeline(dev: vk.VkDevice, _: vk.VkPipeline, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromDev(dev).destroyed_count += 1;
        }
    };

    var mock = MockDev{};
    var ctx: gpu.Context = undefined;
    ctx.device = @ptrCast(&mock);
    ctx.pipeline_cache = vk.VK_NULL_HANDLE;
    ctx.pipeline_layout = vk.VK_NULL_HANDLE;
    ctx.has_full_subgroups = true;
    ctx.capture_isa = false;
    ctx.caps = .{
        .has_subgroup_size_ctrl = true,
        .min_subgroup_size = 32,
        .max_subgroup_size = 64,
        .has_exec_props = false,
    };
    ctx.dev.createShaderModule = &MockDev.createShaderModule;
    ctx.dev.destroyShaderModule = &MockDev.destroyShaderModule;
    ctx.dev.createComputePipelines = &MockDev.createComputePipelines;
    ctx.dev.destroyPipeline = &MockDev.destroyPipeline;

    var pipes = try Pipelines.compile(a, &ctx);
    defer pipes.deinit();

    try std.testing.expectEqual(@as(usize, 12), mock.created_count);
    try std.testing.expect(pipes.recurrent.wave32);
    try std.testing.expect(pipes.attention.wave32);
    try std.testing.expect(pipes.logits_stage0.wave32);
    // Compile index 9 is dspark_recurrent (0=prep, 1=fuse, 2=ctx_kv, 3=init, 4=resid, 5=qkv, 6=attn, 7=swiglu, 8=kappa, 9=recurrent).
    try std.testing.expect(mock.pipe_wave32_req[9]);
    try std.testing.expect(mock.pipe_full_sg[9]);
    try std.testing.expectEqual(@as(u32, 16), kdsp.RECURRENT_GROUPS);
}

test "DSpark Wave 23 v3 cache fingerprint, bindFromCache, scratch bounds, and fused QK4 packing" {
    const a = std.testing.allocator;

    // 1. v3 cache version string invalidates v2 fingerprints automatically.
    try std.testing.expectEqualStrings("inkling2_dspark_v3", CACHE_VERSION);
    const mtp_path = "/m/mtp.safetensors";
    const gguf_path = "/m/ink2.gguf";
    const mtp_sz: u64 = 123456;
    const mtp_mt: i64 = 789;
    const gguf_sz: u64 = 987654321;
    const gguf_mt: i64 = 321;
    const fp_v3 = computeFingerprint(mtp_path, mtp_sz, mtp_mt, gguf_path, gguf_sz, gguf_mt);
    var fp_v2: u64 = 0xcbf29ce484222325;
    fnvUpdate(&fp_v2, "inkling2_dspark_v2");
    fnvUpdate(&fp_v2, mtp_path);
    fnvUpdate(&fp_v2, std.mem.asBytes(&mtp_sz));
    fnvUpdate(&fp_v2, std.mem.asBytes(&mtp_mt));
    fnvUpdate(&fp_v2, gguf_path);
    fnvUpdate(&fp_v2, std.mem.asBytes(&gguf_sz));
    fnvUpdate(&fp_v2, std.mem.asBytes(&gguf_mt));
    const dims = [_]u32{
        NUM_LAYERS,
        HIDDEN_SIZE,
        Q_DIM,
        KV_DIM,
        INTER_SIZE,
        RANK,
        RNN_WIDTH,
        UNPADDED_VOCAB,
        VOCAB_PADDED,
        HOT_VOCAB_MAX,
    };
    fnvUpdate(&fp_v2, std.mem.sliceAsBytes(&dims));
    try std.testing.expect(fp_v3 != fp_v2);

    // 2. Contiguous QK4_256 concat matches independent packing byte-for-byte with 0 extra bytes.
    const k_test: usize = 512;
    const n0: usize = 24;
    const n1: usize = 8;
    const n2: usize = 8;
    const s0 = try a.alloc(u16, n0 * k_test);
    defer a.free(s0);
    const s1 = try a.alloc(u16, n1 * k_test);
    defer a.free(s1);
    const s2 = try a.alloc(u16, n2 * k_test);
    defer a.free(s2);
    for (s0, 0..) |*x, i| x.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.05);
    for (s1, 0..) |*x, i| x.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 83)) - 41)) * 0.04);
    for (s2, 0..) |*x, i| x.* = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 71)) - 35)) * 0.06);

    const fused = try packBf16SlicesConcatToQk4_256(a, &.{ s0, s1, s2 }, &.{ n0, n1, n2 }, k_test);
    defer a.free(fused);
    const b0 = kpack.qk4ByteSize(n0, k_test);
    const b1 = kpack.qk4ByteSize(n1, k_test);
    const b2 = kpack.qk4ByteSize(n2, k_test);
    try std.testing.expectEqual(b0 + b1 + b2, fused.len);

    const ref0 = try a.alloc(u8, b0);
    defer a.free(ref0);
    const ref1 = try a.alloc(u8, b1);
    defer a.free(ref1);
    const ref2 = try a.alloc(u8, b2);
    defer a.free(ref2);
    packBf16ToQk4_256Into(s0, n0, k_test, ref0);
    packBf16ToQk4_256Into(s1, n1, k_test, ref1);
    packBf16ToQk4_256Into(s2, n2, k_test, ref2);
    try std.testing.expectEqualSlices(u8, ref0, fused[0..b0]);
    try std.testing.expectEqualSlices(u8, ref1, fused[b0 .. b0 + b1]);
    try std.testing.expectEqualSlices(u8, ref2, fused[b0 + b1 ..]);

    // 3. ScratchLayout contiguous spans hold fused [BLOCK_ROWS, Q_DIM+2*KV_DIM] and [BLOCK_ROWS, 2*INTER_SIZE].
    const layout = computeScratchLayout();
    const qkv_span = layout.q_f16 - layout.q_raw;
    const need_qkv = @as(usize, BLOCK_ROWS) * @as(usize, Q_DIM + 2 * KV_DIM) * 4;
    try std.testing.expectEqual(need_qkv, qkv_span);
    try std.testing.expectEqual(@as(usize, 0), layout.q_raw % 256);

    const gu_span = layout.act - layout.gate;
    const need_gu = @as(usize, BLOCK_ROWS) * @as(usize, 2 * INTER_SIZE) * 4;
    try std.testing.expectEqual(need_gu, gu_span);
    try std.testing.expectEqual(@as(usize, 0), layout.gate % 256);

    // 4. DrafterWeights.bindFromCache binds v3 fused qkv/gate_up, derives zero-cost sub-views, and rejects missing fused keys.
    var dummy_ctx: gpu.Context = undefined;
    var pc = pack_cache.PackCache{ .a = a, .ctx = &dummy_ctx, .fingerprint = fp_v3 };
    defer {
        var it = pc.entries.keyIterator();
        while (it.next()) |kp| a.free(kp.*);
        pc.entries.deinit(a);
    }

    const addEntry = struct {
        fn put(alloc: std.mem.Allocator, cache: *pack_cache.PackCache, next_addr: *u64, name: []const u8, byte_len: usize, fmt: u32) !u64 {
            const addr = next_addr.*;
            next_addr.* += pack_cache.align4K(byte_len);
            const kdup = try alloc.dupe(u8, name);
            errdefer alloc.free(kdup);
            try cache.entries.put(alloc, kdup, .{
                .ref = .{ .gpu_addr = addr },
                .n = 1,
                .k = 1,
                .byte_len = byte_len,
                .format = fmt,
            });
            return addr;
        }
    }.put;

    var next_addr: u64 = 0x1000_0000;
    _ = try addEntry(a, &pc, &next_addr, "fuse_weight", 16 * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "mask_embed", HIDDEN_SIZE * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "norm", HIDDEN_SIZE * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "dflare_norm", 4 * HIDDEN_SIZE * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "rnn_bias", RNN_WIDTH * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "rnn_rec", 2 * RANK * RNN_WIDTH * 2, FORMAT_F16);
    _ = try addEntry(a, &pc, &next_addr, "rnn_kappa", 2 * HIDDEN_SIZE * RNN_WIDTH * 2, FORMAT_F16);
    _ = try addEntry(a, &pc, &next_addr, "markov_w1", @as(usize, VOCAB_PADDED) * RANK * 2, FORMAT_F16);
    _ = try addEntry(a, &pc, &next_addr, "phi", @as(usize, UNPADDED_VOCAB) * kpack.QK4_TILE_BYTES, pack_cache.FORMAT_QK4_256);
    _ = try addEntry(a, &pc, &next_addr, "beta", @as(usize, UNPADDED_VOCAB) * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "hot_lm_head", kpack.qk4ByteSize(HOT_VOCAB_MAX, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256);
    _ = try addEntry(a, &pc, &next_addr, "hot_phi", @as(usize, HOT_VOCAB_MAX) * kpack.QK4_TILE_BYTES, pack_cache.FORMAT_QK4_256);
    _ = try addEntry(a, &pc, &next_addr, "hot_beta", @as(usize, HOT_VOCAB_MAX) * 4, FORMAT_F32);
    _ = try addEntry(a, &pc, &next_addr, "hot_ids", @as(usize, HOT_VOCAB_MAX) * 4, FORMAT_U32);

    var qkv_addrs: [NUM_LAYERS]u64 = undefined;
    var gu_addrs: [NUM_LAYERS]u64 = undefined;
    var nb: [64]u8 = undefined;
    for (0..NUM_LAYERS) |li| {
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "input_norm"), HIDDEN_SIZE * 4, FORMAT_F32);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "post_norm"), HIDDEN_SIZE * 4, FORMAT_F32);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "q_norm"), HEAD_DIM * 4, FORMAT_F32);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "k_norm"), HEAD_DIM * 4, FORMAT_F32);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "k_norm_ctx"), HEAD_DIM * 4, FORMAT_F32);
        qkv_addrs[li] = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "qkv"), kpack.qk4ByteSize(Q_DIM + 2 * KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "k_ctx"), kpack.qk4ByteSize(KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "v_ctx"), kpack.qk4ByteSize(KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "o"), kpack.qk4ByteSize(HIDDEN_SIZE, Q_DIM), pack_cache.FORMAT_QK4_256);
        gu_addrs[li] = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "gate_up"), kpack.qk4ByteSize(2 * INTER_SIZE, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256);
        _ = try addEntry(a, &pc, &next_addr, fmtLayer(&nb, li, "down"), kpack.qk4ByteSize(HIDDEN_SIZE, INTER_SIZE), pack_cache.FORMAT_QK4_256);
    }

    var dw = DrafterWeights{ .ctx = &dummy_ctx };
    try std.testing.expect(dw.bindFromCache(&pc));
    const q_bytes = kpack.qk4ByteSize(Q_DIM, HIDDEN_SIZE);
    const kv_bytes = kpack.qk4ByteSize(KV_DIM, HIDDEN_SIZE);
    const inter_bytes = kpack.qk4ByteSize(INTER_SIZE, HIDDEN_SIZE);
    for (0..NUM_LAYERS) |li| {
        const lw = dw.layers[li];
        try std.testing.expectEqual(qkv_addrs[li], lw.qkv.gpu_addr);
        try std.testing.expectEqual(qkv_addrs[li], lw.q.gpu_addr);
        try std.testing.expectEqual(qkv_addrs[li] + q_bytes, lw.k.gpu_addr);
        try std.testing.expectEqual(qkv_addrs[li] + q_bytes + kv_bytes, lw.v.gpu_addr);
        try std.testing.expectEqual(gu_addrs[li], lw.gate_up.gpu_addr);
        try std.testing.expectEqual(gu_addrs[li], lw.gate.gpu_addr);
        try std.testing.expectEqual(gu_addrs[li] + inter_bytes, lw.up.gpu_addr);
    }

    // Removing a v3 fused entry (as in a v2 cache) fails bindFromCache cleanly.
    const removed = pc.entries.fetchRemove("l.1.gate_up").?;
    a.free(removed.key);
    try std.testing.expect(!dw.bindFromCache(&pc));
}

test "DSpark Wave 23 parseDsparkSplitK, fused QKV/gate_up dispatch (7->4), and sk=1 vs sk=2 barriers" {
    const vk = @import("vk.zig");

    // 1. parseDsparkSplitK accepts 1 or 2 and defaults to 2 on unset/invalid inputs.
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK(null));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK(""));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK(" \t\r\n"));
    try std.testing.expectEqual(@as(u32, 1), parseDsparkSplitK("1"));
    try std.testing.expectEqual(@as(u32, 1), parseDsparkSplitK(" 1\r\n"));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("2"));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("\t2 "));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("0"));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("3"));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("-1"));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("10"));
    try std.testing.expectEqual(@as(u32, 2), parseDsparkSplitK("invalid"));

    const P_PREP: vk.VkPipeline = 101;
    const P_INIT: vk.VkPipeline = 102;
    const P_RESID: vk.VkPipeline = 103;
    const P_QKV: vk.VkPipeline = 104;
    const P_ATTN: vk.VkPipeline = 105;
    const P_SWIGLU: vk.VkPipeline = 106;
    const P_KAPPA: vk.VkPipeline = 107;
    const P_RECURRENT: vk.VkPipeline = 108;
    const P_LOGITS_S0: vk.VkPipeline = 109;
    const P_LOGITS_S1: vk.VkPipeline = 110;
    const P_EMBED: vk.VkPipeline = 201;
    const P_F32_TO_F16: vk.VkPipeline = 202;
    const P_GEMV: vk.VkPipeline = 203;
    const P_WMMA_M16: vk.VkPipeline = 204;
    const P_SPLITK: vk.VkPipeline = 205;

    const Rec = struct {
        pipe: vk.VkPipeline,
        gx: u32,
        gy: u32,
        gz: u32,
        slots: gpu.PushSlots,
    };
    const Recorder = struct {
        cur_pipe: vk.VkPipeline = 0,
        cur_slots: gpu.PushSlots = .{},
        count: usize = 0,
        barriers: usize = 0,
        recs: [256]Rec = undefined,

        fn fromCmd(cmd: vk.VkCommandBuffer) *@This() {
            return @ptrCast(@alignCast(cmd));
        }
        fn bindPipeline(cmd: vk.VkCommandBuffer, _: i32, pipe: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).cur_pipe = pipe;
        }
        fn pushConstants(cmd: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, p_vals: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            const src: *const gpu.PushSlots = @ptrCast(@alignCast(p_vals));
            fromCmd(cmd).cur_slots = src.*;
        }
        fn dispatch(cmd: vk.VkCommandBuffer, gx: u32, gy: u32, gz: u32) callconv(vk.VKAPI_CALL) void {
            const self = fromCmd(cmd);
            if (self.count < self.recs.len) {
                self.recs[self.count] = .{ .pipe = self.cur_pipe, .gx = gx, .gy = gy, .gz = gz, .slots = self.cur_slots };
            }
            self.count += 1;
        }
        fn barrier(cmd: vk.VkCommandBuffer, _: vk.VkPipelineStageFlags, _: vk.VkPipelineStageFlags, _: vk.VkDependencyFlags, _: u32, _: ?[*]const vk.VkMemoryBarrier, _: u32, _: ?*const anyopaque, _: u32, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
            fromCmd(cmd).barriers += 1;
        }
    };

    var ctx: gpu.Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0;
    ctx.stats = .{};
    ctx.dev.cmdBindPipeline = &Recorder.bindPipeline;
    ctx.dev.cmdPushConstants = &Recorder.pushConstants;
    ctx.dev.cmdDispatch = &Recorder.dispatch;
    ctx.dev.cmdPipelineBarrier = &Recorder.barrier;

    const Q_RAW_ADDR: u64 = 0x10_0000;
    const GATE_ADDR: u64 = 0x20_0000;
    const Y_ADDR: u64 = 0x30_0000;
    const X_F16_ADDR: u64 = 0x40_0000;
    const ACT_ADDR: u64 = 0x50_0000;
    const SPLITK_ADDR: u64 = 0x60_0000;
    const LM_HEAD_ADDR: u64 = 0x70_0000;

    var drafter: DSparkDrafter = .{
        .a = std.testing.allocator,
        .ctx = &ctx,
        .w = .{ .ctx = &ctx },
        .p = .{
            .ctx = &ctx,
            .prep_draft = .{ .handle = P_PREP },
            .init_rows = .{ .handle = P_INIT },
            .residual_norm = .{ .handle = P_RESID },
            .block_qkv = .{ .handle = P_QKV },
            .attention = .{ .handle = P_ATTN },
            .swiglu = .{ .handle = P_SWIGLU },
            .kappa = .{ .handle = P_KAPPA },
            .recurrent = .{ .handle = P_RECURRENT },
            .logits_stage0 = .{ .handle = P_LOGITS_S0 },
            .logits_stage1 = .{ .handle = P_LOGITS_S1 },
        },
        .max_context = 512,
        .use_wmma = true,
        .vocab_mode = .full,
        .rings = .{ 512, 512, 512 },
        .q_raw = .{ .gpu_addr = Q_RAW_ADDR },
        .gate_ref = .{ .gpu_addr = GATE_ADDR },
        .y_ref = .{ .gpu_addr = Y_ADDR },
        .x_f16 = .{ .gpu_addr = X_F16_ADDR },
        .act_ref = .{ .gpu_addr = ACT_ADDR },
        .splitk_ref = .{ .gpu_addr = SPLITK_ADDR },
    };
    try std.testing.expectEqual(@as(u32, 2), drafter.dspark_split_k);

    for (0..NUM_LAYERS) |li| {
        const base: u64 = 0x80_0000 + @as(u64, @intCast(li)) * 0x10_0000;
        drafter.w.layers[li] = .{
            .qkv = .{ .gpu_addr = base + 0x1000 },
            .o = .{ .gpu_addr = base + 0x2000 },
            .gate_up = .{ .gpu_addr = base + 0x3000 },
            .down = .{ .gpu_addr = base + 0x4000 },
        };
        drafter.w.layers[li].deriveFusedViews();
    }

    const target = TargetRefs{
        .token_embd = .{},
        .embed_norm = .{},
        .lm_head_qk4 = .{ .gpu_addr = LM_HEAD_ADDR },
        .unpadded_vocab = UNPADDED_VOCAB,
        .use_wmma = true,
        .embed_norm_pipe = .{ .handle = P_EMBED },
        .f32_to_f16 = .{ .handle = P_F32_TO_F16 },
        .gemv_qk4 = .{ .handle = P_GEMV },
        .gemm_wmma_qk4_m16 = .{ .handle = P_WMMA_M16 },
        .split_k_reduce = .{ .handle = P_SPLITK },
    };

    // 2. WMMA sk=2: 4 dense WMMA dispatches/layer (12 + 1 base = 13), interleaved block_qkv & swiglu, 6 split_k_reduce.
    var rec_sk2 = Recorder{};
    {
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_sk2) };
        drafter.encodeDraftBlock(&enc, 99, 123, MAX_DRAFT_DEPTH, target);
        try std.testing.expect(rec_sk2.count <= rec_sk2.recs.len);

        var wmma_layer_n: usize = 0;
        var qkv_k_n: usize = 0;
        var swiglu_n: usize = 0;
        var splitk_n: usize = 0;
        for (rec_sk2.recs[0..rec_sk2.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] != LM_HEAD_ADDR) {
                const li = wmma_layer_n / 4;
                const kind = wmma_layer_n % 4;
                const lw = drafter.w.layers[li];
                switch (kind) {
                    0 => {
                        try std.testing.expectEqual(lw.qkv.gpu_addr, r.slots.addrs[1]);
                        try std.testing.expectEqual(Q_RAW_ADDR, r.slots.addrs[2]);
                        try std.testing.expectEqual(@as(u64, BLOCK_ROWS) | (@as(u64, Q_DIM + 2 * KV_DIM) << 32), r.slots.addrs[3]);
                        try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 1) << 32), r.slots.addrs[4]);
                        try std.testing.expectEqual(ceilDiv(Q_DIM + 2 * KV_DIM, kpack.WMMA_TILE_N), r.gx);
                        try std.testing.expectEqual(@as(u32, 1), r.gz);
                    },
                    1 => {
                        try std.testing.expectEqual(lw.o.gpu_addr, r.slots.addrs[1]);
                        try std.testing.expectEqual(SPLITK_ADDR, r.slots.addrs[2]);
                        try std.testing.expectEqual(@as(u64, BLOCK_ROWS) | (@as(u64, HIDDEN_SIZE) << 32), r.slots.addrs[3]);
                        try std.testing.expectEqual(@as(u64, Q_DIM) | (@as(u64, 2) << 32), r.slots.addrs[4]);
                        try std.testing.expectEqual(@as(u32, 2), r.gz);
                    },
                    2 => {
                        try std.testing.expectEqual(lw.gate_up.gpu_addr, r.slots.addrs[1]);
                        try std.testing.expectEqual(GATE_ADDR, r.slots.addrs[2]);
                        try std.testing.expectEqual(@as(u64, BLOCK_ROWS) | (@as(u64, 2 * INTER_SIZE) << 32), r.slots.addrs[3]);
                        try std.testing.expectEqual(@as(u64, HIDDEN_SIZE) | (@as(u64, 1) << 32), r.slots.addrs[4]);
                        try std.testing.expectEqual(ceilDiv(2 * INTER_SIZE, kpack.WMMA_TILE_N), r.gx);
                        try std.testing.expectEqual(@as(u32, 1), r.gz);
                    },
                    3 => {
                        try std.testing.expectEqual(lw.down.gpu_addr, r.slots.addrs[1]);
                        try std.testing.expectEqual(SPLITK_ADDR, r.slots.addrs[2]);
                        try std.testing.expectEqual(@as(u64, BLOCK_ROWS) | (@as(u64, HIDDEN_SIZE) << 32), r.slots.addrs[3]);
                        try std.testing.expectEqual(@as(u64, INTER_SIZE) | (@as(u64, 2) << 32), r.slots.addrs[4]);
                        try std.testing.expectEqual(@as(u32, 2), r.gz);
                    },
                    else => unreachable,
                }
                wmma_layer_n += 1;
            } else if (r.pipe == P_QKV) {
                try std.testing.expectEqual(Q_RAW_ADDR, r.slots.addrs[0]);
                try std.testing.expectEqual(@as(u64, 123) | (@as(u64, kdsp.BLOCK_QKV_FLAG_INTERLEAVED) << 32), r.slots.addrs[8]);
                qkv_k_n += 1;
            } else if (r.pipe == P_SWIGLU) {
                try std.testing.expectEqual(GATE_ADDR, r.slots.addrs[0]);
                try std.testing.expectEqual(X_F16_ADDR, r.slots.addrs[2]);
                const exp_f = kdsp.SWIGLU_FLAG_OUT_F16 | kdsp.SWIGLU_FLAG_INTERLEAVED;
                try std.testing.expectEqual(@as(u64, BLOCK_ROWS * INTER_SIZE) | (@as(u64, exp_f) << 32), r.slots.addrs[3]);
                swiglu_n += 1;
            } else if (r.pipe == P_SPLITK) {
                try std.testing.expectEqual(Y_ADDR, r.slots.addrs[1]);
                splitk_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 4), wmma_layer_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS), qkv_k_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS), swiglu_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 2), splitk_n);
    }

    // 3. WMMA sk=1: eliminates all 6 split_k_reduce dispatches and 6 barriers, writing o/down directly to y_ref.
    var rec_sk1 = Recorder{};
    {
        var d_sk1 = drafter;
        d_sk1.dspark_split_k = 1;
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_sk1) };
        d_sk1.encodeDraftBlock(&enc, 99, 123, MAX_DRAFT_DEPTH, target);
        try std.testing.expect(rec_sk1.count <= rec_sk1.recs.len);

        var wmma_layer_n: usize = 0;
        var splitk_n: usize = 0;
        for (rec_sk1.recs[0..rec_sk1.count]) |r| {
            if (r.pipe == P_WMMA_M16 and r.slots.addrs[1] != LM_HEAD_ADDR) {
                const kind = wmma_layer_n % 4;
                if (kind == 1 or kind == 3) {
                    try std.testing.expectEqual(Y_ADDR, r.slots.addrs[2]);
                    try std.testing.expectEqual(@as(u32, 1), @as(u32, @truncate(r.slots.addrs[4] >> 32)));
                    try std.testing.expectEqual(@as(u32, 1), r.gz);
                }
                wmma_layer_n += 1;
            } else if (r.pipe == P_SPLITK) {
                splitk_n += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 4), wmma_layer_n);
        try std.testing.expectEqual(@as(usize, 0), splitk_n);
        try std.testing.expectEqual(rec_sk2.barriers - 6, rec_sk1.barriers);
        try std.testing.expectEqual(rec_sk2.count - 6, rec_sk1.count);
    }

    // 4. Non-WMMA GEMV fallback also dispatches fused qkv/gate_up (32 GEMVs/layer) with FP32 interleaved swiglu.
    {
        var d_gemv = drafter;
        d_gemv.use_wmma = false;
        var rec_g = Recorder{};
        var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrCast(&rec_g) };
        d_gemv.encodeDraftBlock(&enc, 99, 123, 1, target);
        try std.testing.expect(rec_g.count <= rec_g.recs.len);

        var layer_gemv_n: usize = 0;
        var qkv_gemv_n: usize = 0;
        var gu_gemv_n: usize = 0;
        for (rec_g.recs[0..rec_g.count]) |r| {
            if (r.pipe == P_GEMV and r.slots.addrs[1] != LM_HEAD_ADDR) {
                const n_dim: u32 = @truncate(r.slots.addrs[3] >> 32);
                if (n_dim == Q_DIM + 2 * KV_DIM) qkv_gemv_n += 1;
                if (n_dim == 2 * INTER_SIZE) gu_gemv_n += 1;
                layer_gemv_n += 1;
            } else if (r.pipe == P_SWIGLU) {
                try std.testing.expectEqual(ACT_ADDR, r.slots.addrs[2]);
                try std.testing.expectEqual(kdsp.SWIGLU_FLAG_INTERLEAVED, @as(u32, @truncate(r.slots.addrs[3] >> 32)));
            }
        }
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * 4 * BLOCK_ROWS), layer_gemv_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * BLOCK_ROWS), qkv_gemv_n);
        try std.testing.expectEqual(@as(usize, NUM_LAYERS * BLOCK_ROWS), gu_gemv_n);
    }
}
