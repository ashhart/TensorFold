// Bare-metal Vulkan 5-layer DFlash2 speculative drafter engine for Inkling 2 Mini.
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const st = @import("safetensors.zig");
const pack_cache = @import("pack_cache.zig");
const kpack = @import("kernels_pack.zig");
const kops = @import("kernels_ops.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const sampler = @import("sampler.zig");

const is_windows = builtin.os.tag == .windows;

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kdsp.ceilDiv;

pub const NUM_LAYERS: usize = kdsp.DFLASH2_NUM_LAYERS;
pub const HIDDEN_SIZE: u32 = kdsp.HIDDEN_SIZE;
pub const Q_DIM: u32 = kdsp.DFLASH2_Q_DIM;
pub const KV_DIM: u32 = kdsp.KV_DIM;
pub const HEAD_DIM: u32 = kdsp.HEAD_DIM;
pub const INTER_SIZE: u32 = kdsp.DFLASH2_INTER_SIZE;
pub const BLOCK_ROWS: u32 = kdsp.BLOCK_ROWS;
pub const RANK: u32 = kdsp.RANK;
pub const SWA_WINDOW: u32 = kdsp.DFLASH2_SWA_WINDOW;
pub const UNPADDED_VOCAB: u32 = kdsp.UNPADDED_VOCAB;
pub const VOCAB_PADDED: u32 = kdsp.VOCAB_PADDED;
pub const MAX_DRAFT_DEPTH: u32 = kdsp.MAX_DRAFT_DEPTH;
pub const MASK_TOKEN_ID: u32 = kdsp.DFLASH2_MASK_TOKEN_ID;
pub const TOP_K: u32 = kdsp.DFLASH2_TOP_K;
pub const CONV_PROJ_DIM: u32 = kdsp.DFLASH2_CONV_PROJ_DIM;
pub const ABSORB_CHUNK: u32 = dspark.ABSORB_CHUNK;

pub const CACHE_VERSION: []const u8 = "inkling2_dflash2_v2";
pub const HOT_VOCAB_MAX: u32 = dspark.HOT_VOCAB_MAX;
pub const MIN_DRAFT_VOCAB: u32 = dspark.MIN_DRAFT_VOCAB;
pub const HOT_RANK_NONE: u32 = dspark.HOT_RANK_NONE;

const SPLITK_BUF_BYTES: usize = 2 * 1024 * 1024;
const X_F16_COLS: u32 = @max(@max(HIDDEN_SIZE, Q_DIM), INTER_SIZE);
const ABS_X_F16_BYTES: usize = @as(usize, ABSORB_CHUNK) * 4 * @as(usize, HIDDEN_SIZE) * 2;
const X_F16_BYTES: usize = @as(usize, BLOCK_ROWS) * @as(usize, X_F16_COLS) * 2;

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

pub fn resolveWeightsPath(a: std.mem.Allocator, path_in: []const u8) ![]u8 {
    if (path_in.len >= 12 and std.ascii.eqlIgnoreCase(path_in[path_in.len - 12 ..], ".safetensors")) {
        return a.dupe(u8, path_in);
    }
    const model_st = try std.fs.path.join(a, &.{ path_in, "model.safetensors" });
    if (statFileMeta(a, model_st) != null) return model_st;
    a.free(model_st);
    return std.fs.path.join(a, &.{ path_in, "mtp.safetensors" });
}

pub fn isDflash2Path(a: std.mem.Allocator, path_in: []const u8) bool {
    const resolved = resolveWeightsPath(a, path_in) catch return false;
    defer a.free(resolved);
    var ckpt = st.Checkpoint.openFile(a, resolved) catch return false;
    defer ckpt.close();
    return ckpt.getOptional("fc.weight") != null and
        ckpt.getOptional("candidate_selector.hidden_projection.weight") != null;
}

pub fn computeFingerprint(st_path: []const u8, st_size: u64, st_mtime: i64) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, CACHE_VERSION);
    fnvUpdate(&h, st_path);
    fnvUpdate(&h, std.mem.asBytes(&st_size));
    fnvUpdate(&h, std.mem.asBytes(&st_mtime));
    const dims = [_]u32{
        NUM_LAYERS,
        HIDDEN_SIZE,
        Q_DIM,
        KV_DIM,
        INTER_SIZE,
        RANK,
        SWA_WINDOW,
        UNPADDED_VOCAB,
        VOCAB_PADDED,
        CONV_PROJ_DIM,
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
    const fname = std.fmt.bufPrint(&fname_buf, "ink2_dflash2_{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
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
        const f_bits: u32 = @bitCast(dspark.bf16ToF32(h));
        std.mem.writeInt(u32, out[i * 4 ..][0..4], f_bits, .little);
    }
    return out;
}

fn bf16TensorToF16Bytes(a: std.mem.Allocator, t: st.Tensor) ![]u8 {
    const src = t.asSlice(u16);
    const out = try a.alloc(u8, src.len * 2);
    errdefer a.free(out);
    for (src, 0..) |h, i| {
        std.mem.writeInt(u16, out[i * 2 ..][0..2], dspark.bf16ToF16(h), .little);
    }
    return out;
}

fn packSingleBf16ToQk4_256(a: std.mem.Allocator, t: st.Tensor, n: usize, k: usize) ![]u8 {
    const slices = [_][]align(1) const u16{t.asSlice(u16)};
    const rows = [_]usize{n};
    return dspark.packBf16SlicesConcatToQk4_256(a, &slices, &rows, k);
}

fn fmtLayer(buf: *[64]u8, li: usize, suf: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "l.{d}.{s}", .{ li, suf }) catch unreachable;
}

fn fmtCkpt(buf: *[96]u8, li: usize, suf: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suf }) catch unreachable;
}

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

const LayerWeights = struct {
    input_norm: BufferRef = .{},
    post_norm: BufferRef = .{},
    q_norm: BufferRef = .{},
    k_norm: BufferRef = .{},
    attn_conv_base: BufferRef = .{},
    attn_conv_proj: BufferRef = .{},
    mlp_conv_base: BufferRef = .{},
    mlp_conv_proj: BufferRef = .{},
    qkv: BufferRef = .{},
    kv: BufferRef = .{},
    o: BufferRef = .{},
    gate_up: BufferRef = .{},
    down: BufferRef = .{},

    fn deriveViews(self: *LayerWeights) void {
        const q_bytes = kpack.qk4ByteSize(Q_DIM, HIDDEN_SIZE);
        self.kv = self.qkv.at(q_bytes);
    }
};

fn buildHotRankFromIdBytes(a: std.mem.Allocator, hot_ids_bytes: []const u8, vocab_count: u32) ![]u32 {
    const count: usize = hot_ids_bytes.len / 4;
    const hot_rank = try a.alloc(u32, vocab_count);
    @memset(hot_rank, HOT_RANK_NONE);
    for (0..count) |i| {
        const tok = std.mem.readInt(u32, hot_ids_bytes[i * 4 ..][0..4], .little);
        if (tok < vocab_count) hot_rank[tok] = @intCast(i);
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
        if (std.mem.eql(u8, e.nameSlice(), "hot_ids") and e.byte_len == exp_bytes and e.format == dspark.FORMAT_U32) {
            const start = data_base + @as(usize, @intCast(e.data_off));
            return buildHotRankFromIdBytes(a, mapped[start .. start + exp_bytes], vocab_count) catch return null;
        }
    }
    return null;
}

const DFlash2Weights = struct {
    a: ?std.mem.Allocator = null,
    ctx: *gpu.Context,
    cache: ?pack_cache.PackCache = null,
    weights_buf: ?Buffer = null,
    weight_bytes: usize = 0,
    cache_hit: bool = false,
    fingerprint: u64 = 0,

    fc: BufferRef = .{},
    hidden_norm: BufferRef = .{},
    norm: BufferRef = .{},
    sel_h_proj: BufferRef = .{},
    pred_cb: BufferRef = .{},
    succ_cb: BufferRef = .{},
    hot_ids: BufferRef = .{},
    hot_rank_host: []u32 = &.{},
    layers: [NUM_LAYERS]LayerWeights = @splat(.{}),

    fn deinit(self: *DFlash2Weights) void {
        if (self.a) |al| {
            if (self.hot_rank_host.len > 0) al.free(self.hot_rank_host);
        }
        if (self.cache) |*c| c.deinit();
        if (self.weights_buf) |b| self.ctx.freeBuffer(b);
        self.* = .{ .ctx = self.ctx };
    }

    fn tryLoadFromCache(a: std.mem.Allocator, ctx: *gpu.Context, cache_path: []const u8, fp: u64) !?DFlash2Weights {
        const pc = try pack_cache.PackCache.tryLoadPath(a, ctx, cache_path, fp, false) orelse return null;
        var w = DFlash2Weights{
            .a = a,
            .ctx = ctx,
            .cache = pc,
            .weight_bytes = pc.total_bytes,
            .cache_hit = true,
            .fingerprint = fp,
        };
        const req = struct {
            fn get(c: *const pack_cache.PackCache, name: []const u8, exp_bytes: usize, exp_fmt: u32) ?BufferRef {
                const e = c.get(name) orelse return null;
                if (e.byte_len != exp_bytes or e.format != exp_fmt) return null;
                return e.ref;
            }
        }.get;

        const cache = &w.cache.?;
        const ok = blk: {
            w.fc = req(cache, "fc", kpack.qk4ByteSize(HIDDEN_SIZE, 4 * HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
            w.hidden_norm = req(cache, "hidden_norm", HIDDEN_SIZE * 4, dspark.FORMAT_F32) orelse break :blk false;
            w.norm = req(cache, "norm", HIDDEN_SIZE * 4, dspark.FORMAT_F32) orelse break :blk false;
            w.sel_h_proj = req(cache, "sel_h_proj", kpack.qk4ByteSize(RANK, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
            w.pred_cb = req(cache, "pred_cb", @as(usize, VOCAB_PADDED) * RANK * 2, dspark.FORMAT_F16) orelse break :blk false;
            w.succ_cb = req(cache, "succ_cb", @as(usize, VOCAB_PADDED) * RANK * 2, dspark.FORMAT_F16) orelse break :blk false;
            w.hot_ids = req(cache, "hot_ids", @as(usize, HOT_VOCAB_MAX) * 4, dspark.FORMAT_U32) orelse break :blk false;

            var nb: [64]u8 = undefined;
            for (0..NUM_LAYERS) |li| {
                const l = &w.layers[li];
                l.input_norm = req(cache, fmtLayer(&nb, li, "input_norm"), HIDDEN_SIZE * 4, dspark.FORMAT_F32) orelse break :blk false;
                l.post_norm = req(cache, fmtLayer(&nb, li, "post_norm"), HIDDEN_SIZE * 4, dspark.FORMAT_F32) orelse break :blk false;
                l.q_norm = req(cache, fmtLayer(&nb, li, "q_norm"), HEAD_DIM * 4, dspark.FORMAT_F32) orelse break :blk false;
                l.k_norm = req(cache, fmtLayer(&nb, li, "k_norm"), HEAD_DIM * 4, dspark.FORMAT_F32) orelse break :blk false;
                l.attn_conv_base = req(cache, fmtLayer(&nb, li, "attn_conv_base"), 4 * HIDDEN_SIZE * 4, dspark.FORMAT_F32) orelse break :blk false;
                l.attn_conv_proj = req(cache, fmtLayer(&nb, li, "attn_conv_proj"), kpack.qk4ByteSize(CONV_PROJ_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
                l.mlp_conv_base = req(cache, fmtLayer(&nb, li, "mlp_conv_base"), 4 * HIDDEN_SIZE * 4, dspark.FORMAT_F32) orelse break :blk false;
                l.mlp_conv_proj = req(cache, fmtLayer(&nb, li, "mlp_conv_proj"), kpack.qk4ByteSize(CONV_PROJ_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
                l.qkv = req(cache, fmtLayer(&nb, li, "qkv"), kpack.qk4ByteSize(Q_DIM + 2 * KV_DIM, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
                l.o = req(cache, fmtLayer(&nb, li, "o"), kpack.qk4ByteSize(HIDDEN_SIZE, Q_DIM), pack_cache.FORMAT_QK4_256) orelse break :blk false;
                l.gate_up = req(cache, fmtLayer(&nb, li, "gate_up"), kpack.qk4ByteSize(2 * INTER_SIZE, HIDDEN_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
                l.down = req(cache, fmtLayer(&nb, li, "down"), kpack.qk4ByteSize(HIDDEN_SIZE, INTER_SIZE), pack_cache.FORMAT_QK4_256) orelse break :blk false;
                l.deriveViews();
            }
            const hr = loadHotRankFromCacheFile(a, cache_path, fp, UNPADDED_VOCAB, HOT_VOCAB_MAX) orelse break :blk false;
            w.hot_rank_host = hr;
            break :blk true;
        };
        if (!ok) {
            w.deinit();
            return null;
        }
        return w;
    }

    fn load(a: std.mem.Allocator, ctx: *gpu.Context, path_in: []const u8) !DFlash2Weights {
        const resolved = try resolveWeightsPath(a, path_in);
        defer a.free(resolved);

        const meta: FileMeta = statFileMeta(a, resolved) orelse .{ .size = 0, .mtime = 0 };
        const fp = computeFingerprint(resolved, meta.size, meta.mtime);
        const cache_path = try cacheFilePath(a, fp);
        defer a.free(cache_path);

        if (!pack_cache.isDisabled()) {
            if (try tryLoadFromCache(a, ctx, cache_path, fp)) |cached| return cached;
        }

        var ckpt = try st.Checkpoint.openFile(a, resolved);
        defer ckpt.close();

        const t_fc = try requireBf16(&ckpt, "fc.weight", &.{ HIDDEN_SIZE, 4 * HIDDEN_SIZE });
        const t_hidden_norm = try requireBf16(&ckpt, "hidden_norm.weight", &.{HIDDEN_SIZE});
        const t_norm = try requireBf16(&ckpt, "norm.weight", &.{HIDDEN_SIZE});
        const t_sel_h = try requireBf16(&ckpt, "candidate_selector.hidden_projection.weight", &.{ RANK, HIDDEN_SIZE });
        const t_pred_cb = try requireBf16(&ckpt, "candidate_selector.predecessor_codebook", &.{ VOCAB_PADDED, RANK });
        const t_succ_cb = try requireBf16(&ckpt, "candidate_selector.successor_codebook", &.{ VOCAB_PADDED, RANK });

        const RawLayer = struct {
            input_norm: st.Tensor,
            post_norm: st.Tensor,
            q_norm: st.Tensor,
            k_norm: st.Tensor,
            attn_conv_base: st.Tensor,
            attn_conv_proj: st.Tensor,
            mlp_conv_base: st.Tensor,
            mlp_conv_proj: st.Tensor,
            q: st.Tensor,
            k: st.Tensor,
            v: st.Tensor,
            o: st.Tensor,
            gate: st.Tensor,
            up: st.Tensor,
            down: st.Tensor,
        };
        var raw_layers: [NUM_LAYERS]RawLayer = undefined;
        var kbuf: [96]u8 = undefined;
        for (0..NUM_LAYERS) |li| {
            raw_layers[li] = .{
                .input_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "input_layernorm.weight"), &.{HIDDEN_SIZE}),
                .post_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "post_attention_layernorm.weight"), &.{HIDDEN_SIZE}),
                .q_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.q_norm.weight"), &.{HEAD_DIM}),
                .k_norm = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.k_norm.weight"), &.{HEAD_DIM}),
                .attn_conv_base = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "attention_conv.base_kernel"), &.{ 2, 2, HIDDEN_SIZE }),
                .attn_conv_proj = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "attention_conv.kernel_projection.weight"), &.{ CONV_PROJ_DIM, HIDDEN_SIZE }),
                .mlp_conv_base = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp_conv.base_kernel"), &.{ 2, 2, HIDDEN_SIZE }),
                .mlp_conv_proj = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp_conv.kernel_projection.weight"), &.{ CONV_PROJ_DIM, HIDDEN_SIZE }),
                .q = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.q_proj.weight"), &.{ Q_DIM, HIDDEN_SIZE }),
                .k = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.k_proj.weight"), &.{ KV_DIM, HIDDEN_SIZE }),
                .v = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.v_proj.weight"), &.{ KV_DIM, HIDDEN_SIZE }),
                .o = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "self_attn.o_proj.weight"), &.{ HIDDEN_SIZE, Q_DIM }),
                .gate = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp.gate_proj.weight"), &.{ INTER_SIZE, HIDDEN_SIZE }),
                .up = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp.up_proj.weight"), &.{ INTER_SIZE, HIDDEN_SIZE }),
                .down = try requireBf16(&ckpt, fmtCkpt(&kbuf, li, "mlp.down_proj.weight"), &.{ HIDDEN_SIZE, INTER_SIZE }),
            };
        }

        var writer = pack_cache.Writer.init(a);
        defer writer.deinit();

        {
            const b = try packSingleBf16ToQk4_256(a, t_fc, HIDDEN_SIZE, 4 * HIDDEN_SIZE);
            defer a.free(b);
            try writer.addBytes("fc", HIDDEN_SIZE, 4 * HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, b);
        }
        {
            const b = try bf16TensorToF32Bytes(a, t_hidden_norm);
            defer a.free(b);
            try writer.addBytes("hidden_norm", 1, HIDDEN_SIZE, dspark.FORMAT_F32, b);
        }
        {
            const b = try bf16TensorToF32Bytes(a, t_norm);
            defer a.free(b);
            try writer.addBytes("norm", 1, HIDDEN_SIZE, dspark.FORMAT_F32, b);
        }
        {
            const b = try packSingleBf16ToQk4_256(a, t_sel_h, RANK, HIDDEN_SIZE);
            defer a.free(b);
            try writer.addBytes("sel_h_proj", RANK, HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, b);
        }
        {
            const b = try bf16TensorToF16Bytes(a, t_pred_cb);
            defer a.free(b);
            try writer.addBytes("pred_cb", VOCAB_PADDED, RANK, dspark.FORMAT_F16, b);
        }
        {
            const b = try bf16TensorToF16Bytes(a, t_succ_cb);
            defer a.free(b);
            try writer.addBytes("succ_cb", VOCAB_PADDED, RANK, dspark.FORMAT_F16, b);
        }
        var w = DFlash2Weights{ .a = a, .ctx = ctx, .fingerprint = fp };
        errdefer w.deinit();
        {
            const ranking = try dspark.buildHotVocabRanking(a, t_succ_cb.asSlice(u16), UNPADDED_VOCAB, HOT_VOCAB_MAX);
            defer a.free(ranking.hot_ids);
            w.hot_rank_host = ranking.hot_rank;
            try writer.addBytes("hot_ids", 1, HOT_VOCAB_MAX, dspark.FORMAT_U32, std.mem.sliceAsBytes(ranking.hot_ids));
        }

        var nb: [64]u8 = undefined;
        for (0..NUM_LAYERS) |li| {
            const rl = raw_layers[li];
            const f32_items = [_]struct { suf: []const u8, t: st.Tensor, rows: u32, cols: u32 }{
                .{ .suf = "input_norm", .t = rl.input_norm, .rows = 1, .cols = HIDDEN_SIZE },
                .{ .suf = "post_norm", .t = rl.post_norm, .rows = 1, .cols = HIDDEN_SIZE },
                .{ .suf = "q_norm", .t = rl.q_norm, .rows = 1, .cols = HEAD_DIM },
                .{ .suf = "k_norm", .t = rl.k_norm, .rows = 1, .cols = HEAD_DIM },
                .{ .suf = "attn_conv_base", .t = rl.attn_conv_base, .rows = 4, .cols = HIDDEN_SIZE },
                .{ .suf = "mlp_conv_base", .t = rl.mlp_conv_base, .rows = 4, .cols = HIDDEN_SIZE },
            };
            for (f32_items) |it| {
                const b = try bf16TensorToF32Bytes(a, it.t);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, it.suf), it.rows, it.cols, dspark.FORMAT_F32, b);
            }

            {
                const qkv_slices = [_][]align(1) const u16{ rl.q.asSlice(u16), rl.k.asSlice(u16), rl.v.asSlice(u16) };
                const qkv_rows = [_]usize{ Q_DIM, KV_DIM, KV_DIM };
                const b = try dspark.packBf16SlicesConcatToQk4_256(a, &qkv_slices, &qkv_rows, HIDDEN_SIZE);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, "qkv"), Q_DIM + 2 * KV_DIM, HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, b);
            }
            {
                const gu_slices = [_][]align(1) const u16{ rl.gate.asSlice(u16), rl.up.asSlice(u16) };
                const gu_rows = [_]usize{ INTER_SIZE, INTER_SIZE };
                const b = try dspark.packBf16SlicesConcatToQk4_256(a, &gu_slices, &gu_rows, HIDDEN_SIZE);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, "gate_up"), 2 * INTER_SIZE, HIDDEN_SIZE, pack_cache.FORMAT_QK4_256, b);
            }

            const qk4_items = [_]struct { suf: []const u8, t: st.Tensor, n: u32, k: u32 }{
                .{ .suf = "attn_conv_proj", .t = rl.attn_conv_proj, .n = CONV_PROJ_DIM, .k = HIDDEN_SIZE },
                .{ .suf = "mlp_conv_proj", .t = rl.mlp_conv_proj, .n = CONV_PROJ_DIM, .k = HIDDEN_SIZE },
                .{ .suf = "o", .t = rl.o, .n = HIDDEN_SIZE, .k = Q_DIM },
                .{ .suf = "down", .t = rl.down, .n = HIDDEN_SIZE, .k = INTER_SIZE },
            };
            for (qk4_items) |it| {
                const b = try packSingleBf16ToQk4_256(a, it.t, it.n, it.k);
                defer a.free(b);
                try writer.addBytes(fmtLayer(&nb, li, it.suf), it.n, it.k, pack_cache.FORMAT_QK4_256, b);
            }
        }

        if (!pack_cache.isDisabled()) {
            writer.saveToPath(cache_path, fp) catch {};
        }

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

        w.fc = map.get("fc").?;
        w.hidden_norm = map.get("hidden_norm").?;
        w.norm = map.get("norm").?;
        w.sel_h_proj = map.get("sel_h_proj").?;
        w.pred_cb = map.get("pred_cb").?;
        w.succ_cb = map.get("succ_cb").?;
        w.hot_ids = map.get("hot_ids").?;
        for (0..NUM_LAYERS) |li| {
            const l = &w.layers[li];
            l.input_norm = map.get(fmtLayer(&nb, li, "input_norm")).?;
            l.post_norm = map.get(fmtLayer(&nb, li, "post_norm")).?;
            l.q_norm = map.get(fmtLayer(&nb, li, "q_norm")).?;
            l.k_norm = map.get(fmtLayer(&nb, li, "k_norm")).?;
            l.attn_conv_base = map.get(fmtLayer(&nb, li, "attn_conv_base")).?;
            l.attn_conv_proj = map.get(fmtLayer(&nb, li, "attn_conv_proj")).?;
            l.mlp_conv_base = map.get(fmtLayer(&nb, li, "mlp_conv_base")).?;
            l.mlp_conv_proj = map.get(fmtLayer(&nb, li, "mlp_conv_proj")).?;
            l.qkv = map.get(fmtLayer(&nb, li, "qkv")).?;
            l.o = map.get(fmtLayer(&nb, li, "o")).?;
            l.gate_up = map.get(fmtLayer(&nb, li, "gate_up")).?;
            l.down = map.get(fmtLayer(&nb, li, "down")).?;
            l.deriveViews();
        }
        return w;
    }
};

const Pipelines = struct {
    ctx: *gpu.Context,
    init_rows: Pipeline = .{},
    rms_norm: Pipeline = .{},
    context_kv: Pipeline = .{},
    grouped_conv: Pipeline = .{},
    grouped_conv_norm: Pipeline = .{},
    block_qkv: Pipeline = .{},
    attention: Pipeline = .{},
    swiglu: Pipeline = .{},
    top16_stage0: Pipeline = .{},
    top16_stage1: Pipeline = .{},
    score_edges: Pipeline = .{},
    gather_rows: Pipeline = .{},

    fn compileOne(a: std.mem.Allocator, ctx: *gpu.Context, words: []u32, name: []const u8, wave32: bool) !Pipeline {
        defer a.free(words);
        return ctx.createPipeline(words, name, wave32);
    }

    fn compile(a: std.mem.Allocator, ctx: *gpu.Context) !Pipelines {
        var p = Pipelines{ .ctx = ctx };
        errdefer p.deinit();

        p.init_rows = try compileOne(a, ctx, try kdsp.buildDsparkInitRows(a), "dflash2_init_rows", false);
        p.rms_norm = try compileOne(a, ctx, try kdsp.buildDflash2RmsNorm(a), "dflash2_rms_norm", false);
        p.context_kv = try compileOne(a, ctx, try kdsp.buildDflash2ContextKv(a), "dflash2_context_kv", false);
        p.grouped_conv = try compileOne(a, ctx, try kdsp.buildDflash2GroupedConv(a), "dflash2_grouped_conv", false);
        p.grouped_conv_norm = try compileOne(a, ctx, try kdsp.buildDflash2GroupedConvNorm(a), "dflash2_conv_norm", false);
        p.block_qkv = try compileOne(a, ctx, try kdsp.buildDflash2BlockQkv(a), "dflash2_block_qkv", false);
        p.attention = try compileOne(a, ctx, try kdsp.buildDflash2Attention(a), "dflash2_attention", true);
        p.swiglu = try compileOne(a, ctx, try kdsp.buildDflash2Swiglu(a), "dflash2_swiglu", false);
        p.top16_stage0 = try compileOne(a, ctx, try kdsp.buildDflash2Top16Stage0(a), "dflash2_top16_s0", true);
        p.top16_stage1 = try compileOne(a, ctx, try kdsp.buildDflash2Top16Stage1(a), "dflash2_top16_s1", true);
        p.score_edges = try compileOne(a, ctx, try kdsp.buildDflash2ScoreEdges(a), "dflash2_score_edges", true);
        p.gather_rows = try compileOne(a, ctx, try kdsp.buildDflash2GatherRowsU32(a), "dflash2_gather_rows", false);
        return p;
    }

    fn deinit(self: *Pipelines) void {
        self.ctx.destroyPipeline(self.init_rows);
        self.ctx.destroyPipeline(self.rms_norm);
        self.ctx.destroyPipeline(self.context_kv);
        self.ctx.destroyPipeline(self.grouped_conv);
        self.ctx.destroyPipeline(self.grouped_conv_norm);
        self.ctx.destroyPipeline(self.block_qkv);
        self.ctx.destroyPipeline(self.attention);
        self.ctx.destroyPipeline(self.swiglu);
        self.ctx.destroyPipeline(self.top16_stage0);
        self.ctx.destroyPipeline(self.top16_stage1);
        self.ctx.destroyPipeline(self.score_edges);
        self.ctx.destroyPipeline(self.gather_rows);
    }
};

const ScratchLayout = struct {
    abs_x_f16: usize,
    abs_fc_out: usize,
    abs_h_f32: usize,
    abs_h_f16: usize,
    abs_kv_raw: usize,
    anchor_pair: usize,
    resid: usize,
    next_resid: usize,
    x_norm: usize,
    conv_coef: usize,
    y_ref: usize,
    x_f16: usize,
    qkv_raw: usize,
    q_f16: usize,
    k_f16: usize,
    v_f16: usize,
    attn_out: usize,
    gate_up_raw: usize,
    act_ref: usize,
    splitk: usize,
    unary_logits: usize,
    h_proj: usize,
    stage_vals: usize,
    stage_idxs: usize,
    cand_vals: usize,
    total_bytes: usize,
};

fn computeScratchLayout() ScratchLayout {
    var off: usize = 0;
    const bump = struct {
        fn alloc(cur: *usize, n_bytes: usize) usize {
            const start = cur.*;
            cur.* += align256(n_bytes);
            return start;
        }
    }.alloc;

    const abs_x_f16 = bump(&off, ABS_X_F16_BYTES);
    const abs_fc_out = bump(&off, @as(usize, ABSORB_CHUNK) * HIDDEN_SIZE * 4);
    const abs_h_f32 = bump(&off, @as(usize, ABSORB_CHUNK) * HIDDEN_SIZE * 4);
    const abs_h_f16 = bump(&off, @as(usize, ABSORB_CHUNK) * HIDDEN_SIZE * 2);
    const abs_kv_raw = bump(&off, NUM_LAYERS * @as(usize, ABSORB_CHUNK) * (2 * @as(usize, KV_DIM)) * 4);
    const anchor_pair = bump(&off, 2 * @as(usize, HIDDEN_SIZE) * 4);
    const resid = bump(&off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const next_resid = bump(&off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const x_norm = bump(&off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const conv_coef = bump(&off, @as(usize, BLOCK_ROWS) * CONV_PROJ_DIM * 4);
    const y_ref = bump(&off, @as(usize, BLOCK_ROWS) * HIDDEN_SIZE * 4);
    const x_f16 = bump(&off, X_F16_BYTES);
    const qkv_raw = bump(&off, @as(usize, BLOCK_ROWS) * (Q_DIM + 2 * KV_DIM) * 4);
    const q_f16 = bump(&off, @as(usize, BLOCK_ROWS) * Q_DIM * 2);
    const k_f16 = bump(&off, @as(usize, BLOCK_ROWS) * KV_DIM * 2);
    const v_f16 = bump(&off, @as(usize, BLOCK_ROWS) * KV_DIM * 2);
    const attn_out = bump(&off, @as(usize, BLOCK_ROWS) * Q_DIM * 4);
    const gate_up_raw = bump(&off, @as(usize, BLOCK_ROWS) * (2 * INTER_SIZE) * 4);
    const act_ref = bump(&off, @as(usize, BLOCK_ROWS) * INTER_SIZE * 4);
    const splitk = bump(&off, SPLITK_BUF_BYTES);
    const unary_logits = bump(&off, @as(usize, MAX_DRAFT_DEPTH) * VOCAB_PADDED * 4);
    const h_proj = bump(&off, @as(usize, MAX_DRAFT_DEPTH) * RANK * 4);
    const stage_vals = bump(&off, @as(usize, MAX_DRAFT_DEPTH) * kdsp.DFLASH2_TOP16_GROUPS * TOP_K * 4);
    const stage_idxs = bump(&off, @as(usize, MAX_DRAFT_DEPTH) * kdsp.DFLASH2_TOP16_GROUPS * TOP_K * 4);
    const cand_vals = bump(&off, @as(usize, MAX_DRAFT_DEPTH) * TOP_K * 4);

    return .{
        .abs_x_f16 = abs_x_f16,
        .abs_fc_out = abs_fc_out,
        .abs_h_f32 = abs_h_f32,
        .abs_h_f16 = abs_h_f16,
        .abs_kv_raw = abs_kv_raw,
        .anchor_pair = anchor_pair,
        .resid = resid,
        .next_resid = next_resid,
        .x_norm = x_norm,
        .conv_coef = conv_coef,
        .y_ref = y_ref,
        .x_f16 = x_f16,
        .qkv_raw = qkv_raw,
        .q_f16 = q_f16,
        .k_f16 = k_f16,
        .v_f16 = v_f16,
        .attn_out = attn_out,
        .gate_up_raw = gate_up_raw,
        .act_ref = act_ref,
        .splitk = splitk,
        .unary_logits = unary_logits,
        .h_proj = h_proj,
        .stage_vals = stage_vals,
        .stage_idxs = stage_idxs,
        .cand_vals = cand_vals,
        .total_bytes = off,
    };
}

pub const DFlash2Drafter = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    w: DFlash2Weights,
    p: Pipelines,
    max_context: u32,
    use_wmma: bool,
    split_k: u32 = 2,
    vocab_mode: dspark.VocabMode = .{ .hot = dspark.DEFAULT_HOT_VOCAB },
    hot_force: bool = false,
    hot_active: bool = false,
    committed: u32 = 0,
    ring: u32,

    kv_cache_bufs: [NUM_LAYERS * 2]Buffer = @splat(.{}),
    ctx_k: [NUM_LAYERS]BufferRef = @splat(.{}),
    ctx_v: [NUM_LAYERS]BufferRef = @splat(.{}),

    hot_lm_head_buf: Buffer = .{},
    scratch_buf: Buffer = .{},
    tok_pair_buf: Buffer = .{},
    cand_ids_buf: Buffer = .{},
    edge_scores_buf: Buffer = .{},

    abs_x_f16: BufferRef = .{},
    abs_fc_out: BufferRef = .{},
    abs_h_f32: BufferRef = .{},
    abs_h_f16: BufferRef = .{},
    abs_kv_raw: BufferRef = .{},
    anchor_pair: BufferRef = .{},
    resid: BufferRef = .{},
    next_resid: BufferRef = .{},
    x_norm: BufferRef = .{},
    conv_coef: BufferRef = .{},
    y_ref: BufferRef = .{},
    x_f16: BufferRef = .{},
    qkv_raw: BufferRef = .{},
    q_f16: BufferRef = .{},
    k_f16: BufferRef = .{},
    v_f16: BufferRef = .{},
    attn_out: BufferRef = .{},
    gate_up_raw: BufferRef = .{},
    act_ref: BufferRef = .{},
    splitk_ref: BufferRef = .{},
    unary_logits: BufferRef = .{},
    h_proj: BufferRef = .{},
    stage_vals: BufferRef = .{},
    stage_idxs: BufferRef = .{},
    cand_vals: BufferRef = .{},

    pub fn init(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        weights_path: []const u8,
        target_lm_head_qk4: BufferRef,
        max_context: u32,
        use_wmma: bool,
    ) !DFlash2Drafter {
        const eff_ctx: u32 = @max(max_context, 1);
        var w = try DFlash2Weights.load(a, ctx, weights_path);
        errdefer w.deinit();

        var p = try Pipelines.compile(a, ctx);
        errdefer p.deinit();

        const ring: u32 = @min(eff_ctx, SWA_WINDOW);
        const kv_bytes: usize = align256(@as(usize, ring) * @as(usize, KV_DIM) * 2);

        var kv_cache_bufs: [NUM_LAYERS * 2]Buffer = @splat(.{});
        var kv_alloc_count: usize = 0;
        errdefer {
            for (0..kv_alloc_count) |ki| ctx.freeBuffer(kv_cache_bufs[ki]);
        }
        var ctx_k: [NUM_LAYERS]BufferRef = undefined;
        var ctx_v: [NUM_LAYERS]BufferRef = undefined;
        for (0..NUM_LAYERS) |li| {
            const kb = try ctx.allocDeviceBuffer(kv_bytes);
            kv_cache_bufs[li * 2 + 0] = kb;
            kv_alloc_count += 1;
            const vb = try ctx.allocDeviceBuffer(kv_bytes);
            kv_cache_bufs[li * 2 + 1] = vb;
            kv_alloc_count += 1;
            ctx_k[li] = kb.view(0);
            ctx_v[li] = vb.view(0);
        }

        const hot_lm_bytes = kpack.qk4ByteSize(HOT_VOCAB_MAX, HIDDEN_SIZE);
        const hot_lm_head_buf = try ctx.allocDeviceBuffer(hot_lm_bytes);
        errdefer ctx.freeBuffer(hot_lm_head_buf);
        if (target_lm_head_qk4.gpu_addr != 0 and w.hot_ids.gpu_addr != 0) {
            const row_u32s: u32 = @intCast(kpack.qk4ByteSize(1, HIDDEN_SIZE) / 4);
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p.gather_rows);
            enc.setRef(target_lm_head_qk4, 0);
            enc.setRef(w.hot_ids, 1);
            enc.setBuffer(hot_lm_head_buf, 0, 2);
            enc.setU32Pair(HOT_VOCAB_MAX, row_u32s, 3);
            enc.dispatchGroups(ceilDiv(row_u32s, kdsp.VEC_WG_SIZE), HOT_VOCAB_MAX, 1);
            enc.end();
            try cb.commit();
            try ctx.waitIdle();
        }

        const tok_pair_buf = try ctx.allocHostBuffer(256);
        errdefer ctx.freeBuffer(tok_pair_buf);
        const cand_ids_buf = try ctx.allocHostBuffer(align256(@as(usize, MAX_DRAFT_DEPTH) * TOP_K * 4));
        errdefer ctx.freeBuffer(cand_ids_buf);
        const edge_scores_buf = try ctx.allocHostBuffer(align256(@as(usize, MAX_DRAFT_DEPTH) * TOP_K * TOP_K * 4));
        errdefer ctx.freeBuffer(edge_scores_buf);

        const layout = computeScratchLayout();
        const scratch_buf = try ctx.allocDeviceBuffer(layout.total_bytes);
        errdefer ctx.freeBuffer(scratch_buf);

        const sk = dspark.parseDsparkSplitK(os.getEnv("VULKAN_TF_DSPARK_SK"));
        const vocab_env = os.getEnv("VULKAN_TF_DFLASH2_VOCAB") orelse os.getEnv("VULKAN_TF_DSPARK_VOCAB");
        const vocab_mode = dspark.parseDraftVocabMode(vocab_env);
        const hot_force = dspark.parseHotForce(os.getEnv("VULKAN_TF_DSPARK_HOT_FORCE"));
        const has_hot = (target_lm_head_qk4.gpu_addr != 0) and (w.hot_ids.gpu_addr != 0) and (w.hot_rank_host.len >= UNPADDED_VOCAB);
        const hot_active = (vocab_mode == .hot) and has_hot;

        return .{
            .a = a,
            .ctx = ctx,
            .w = w,
            .p = p,
            .max_context = eff_ctx,
            .use_wmma = use_wmma and ctx.caps.has_wmma_fp16_f32,
            .split_k = sk,
            .vocab_mode = vocab_mode,
            .hot_force = hot_force,
            .hot_active = hot_active,
            .ring = ring,
            .kv_cache_bufs = kv_cache_bufs,
            .ctx_k = ctx_k,
            .ctx_v = ctx_v,
            .hot_lm_head_buf = hot_lm_head_buf,
            .scratch_buf = scratch_buf,
            .tok_pair_buf = tok_pair_buf,
            .cand_ids_buf = cand_ids_buf,
            .edge_scores_buf = edge_scores_buf,
            .abs_x_f16 = scratch_buf.view(layout.abs_x_f16),
            .abs_fc_out = scratch_buf.view(layout.abs_fc_out),
            .abs_h_f32 = scratch_buf.view(layout.abs_h_f32),
            .abs_h_f16 = scratch_buf.view(layout.abs_h_f16),
            .abs_kv_raw = scratch_buf.view(layout.abs_kv_raw),
            .anchor_pair = scratch_buf.view(layout.anchor_pair),
            .resid = scratch_buf.view(layout.resid),
            .next_resid = scratch_buf.view(layout.next_resid),
            .x_norm = scratch_buf.view(layout.x_norm),
            .conv_coef = scratch_buf.view(layout.conv_coef),
            .y_ref = scratch_buf.view(layout.y_ref),
            .x_f16 = scratch_buf.view(layout.x_f16),
            .qkv_raw = scratch_buf.view(layout.qkv_raw),
            .q_f16 = scratch_buf.view(layout.q_f16),
            .k_f16 = scratch_buf.view(layout.k_f16),
            .v_f16 = scratch_buf.view(layout.v_f16),
            .attn_out = scratch_buf.view(layout.attn_out),
            .gate_up_raw = scratch_buf.view(layout.gate_up_raw),
            .act_ref = scratch_buf.view(layout.act_ref),
            .splitk_ref = scratch_buf.view(layout.splitk),
            .unary_logits = scratch_buf.view(layout.unary_logits),
            .h_proj = scratch_buf.view(layout.h_proj),
            .stage_vals = scratch_buf.view(layout.stage_vals),
            .stage_idxs = scratch_buf.view(layout.stage_idxs),
            .cand_vals = scratch_buf.view(layout.cand_vals),
        };
    }

    pub fn deinit(self: *DFlash2Drafter) void {
        self.ctx.freeBuffer(self.scratch_buf);
        self.ctx.freeBuffer(self.hot_lm_head_buf);
        self.ctx.freeBuffer(self.edge_scores_buf);
        self.ctx.freeBuffer(self.cand_ids_buf);
        self.ctx.freeBuffer(self.tok_pair_buf);
        for (self.kv_cache_bufs) |b| self.ctx.freeBuffer(b);
        self.p.deinit();
        self.w.deinit();
    }

    pub fn reset(self: *DFlash2Drafter) void {
        self.committed = 0;
        self.hot_active = (self.vocab_mode == .hot) and (self.w.hot_ids.gpu_addr != 0) and (self.hot_lm_head_buf.gpu_addr != 0);
    }

    pub fn ensureCapacity(self: *DFlash2Drafter, need_pos: u32) !void {
        if (need_pos > self.max_context) return error.OutOfMemory;
    }

    pub fn configureForPrompt(self: *DFlash2Drafter, prompt_ids: []const u32) void {
        switch (self.vocab_mode) {
            .hot => |k| {
                if (self.w.hot_ids.gpu_addr == 0 or self.hot_lm_head_buf.gpu_addr == 0 or self.w.hot_rank_host.len < UNPADDED_VOCAB) {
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
                    if (tok < self.w.hot_rank_host.len and self.w.hot_rank_host[tok] < eff_k) hits += 1;
                }
                const total: u64 = @intCast(prompt_ids.len);
                self.hot_active = (hits * 4 >= total * 3);
            },
            .full, .prefix => {
                self.hot_active = false;
            },
        }
    }

    fn isHotVocabActive(self: *const DFlash2Drafter) bool {
        return self.hot_active and (self.vocab_mode == .hot) and (self.w.hot_ids.gpu_addr != 0) and (self.hot_lm_head_buf.gpu_addr != 0);
    }

    fn activeDraftVocab(self: *const DFlash2Drafter, unpadded_vocab: u32) u32 {
        const full: u32 = @min(unpadded_vocab, UNPADDED_VOCAB);
        if (full == 0) return 0;
        switch (self.vocab_mode) {
            .full => return full,
            .hot => |k| {
                if (self.isHotVocabActive()) {
                    return @min(full, @min(@max(k, MIN_DRAFT_VOCAB), HOT_VOCAB_MAX));
                }
                return full;
            },
            .prefix => |p| return dspark.effectiveDraftVocab(unpadded_vocab, p),
        }
    }

    pub fn stats(self: *const DFlash2Drafter) dspark.Stats {
        return .{
            .weight_bytes = self.w.weight_bytes,
            .cache_hit = self.w.cache_hit,
            .max_context = self.max_context,
            .committed = self.committed,
        };
    }

    pub fn snapshotFingerprint(self: *const DFlash2Drafter) u64 {
        return self.w.fingerprint;
    }

    pub fn snapshotBufferSizes(self: *const DFlash2Drafter, committed: u32) [4]usize {
        _ = committed;
        const layer_bytes: usize = align256(@as(usize, self.ring) * @as(usize, KV_DIM) * 2);
        return .{ NUM_LAYERS * 2 * layer_bytes, 256, 256, 256 };
    }

    pub fn saveSnapshot(self: *const DFlash2Drafter, cb: gpu.CommandBuffer) !dspark.DSparkDrafter.Snapshot {
        const layer_bytes: usize = align256(@as(usize, self.ring) * @as(usize, KV_DIM) * 2);
        const local_kv = try self.ctx.allocDeviceBuffer(NUM_LAYERS * 2 * layer_bytes);
        errdefer self.ctx.freeBuffer(local_kv);
        const global_k = try self.ctx.allocDeviceBuffer(256);
        errdefer self.ctx.freeBuffer(global_k);
        const global_v = try self.ctx.allocDeviceBuffer(256);
        errdefer self.ctx.freeBuffer(global_v);
        const newest_f_buf = try self.ctx.allocDeviceBuffer(256);
        errdefer self.ctx.freeBuffer(newest_f_buf);

        for (0..NUM_LAYERS * 2) |ki| {
            cb.copyBuffer(local_kv, ki * layer_bytes, self.kv_cache_bufs[ki], 0, layer_bytes);
        }
        return .{
            .committed = self.committed,
            .local_kv = local_kv,
            .global_k = global_k,
            .global_v = global_v,
            .global_pages = null,
            .newest_f_buf = newest_f_buf,
        };
    }

    pub fn prepareSnapshotRestore(self: *DFlash2Drafter, snap: *const dspark.DSparkDrafter.Snapshot) !void {
        try self.ensureCapacity(snap.committed);
    }

    pub fn retainRestoredPages(self: *DFlash2Drafter, snap: *dspark.DSparkDrafter.Snapshot) !void {
        _ = self;
        _ = snap;
    }

    pub fn restoreSnapshot(self: *DFlash2Drafter, cb: gpu.CommandBuffer, snap: *const dspark.DSparkDrafter.Snapshot) void {
        const layer_bytes: usize = align256(@as(usize, self.ring) * @as(usize, KV_DIM) * 2);
        for (0..NUM_LAYERS * 2) |ki| {
            cb.copyBuffer(self.kv_cache_bufs[ki], 0, snap.local_kv, ki * layer_bytes, layer_bytes);
        }
        self.committed = snap.committed;
    }

    pub fn prepareAnchor(self: *DFlash2Drafter, anchor_tok: u32) !void {
        const pair = [2]u32{ anchor_tok, MASK_TOKEN_ID };
        try self.ctx.upload(self.tok_pair_buf, 0, std.mem.sliceAsBytes(&pair));
    }

    const DenseJob = struct {
        w_ref: BufferRef,
        y_ref: BufferRef,
        n: u32,
        split_k: u32,
    };

    fn dispatchF32ToF16(enc: *gpu.Encoder, target: dspark.TargetRefs, src_ref: BufferRef, dst_ref: BufferRef, n_elems: u32) void {
        enc.setPipeline(target.f32_to_f16);
        enc.setRef(src_ref, 0);
        enc.setRef(dst_ref, 1);
        enc.setU32Pair(n_elems, 0, 2);
        enc.dispatchGroups(ceilDiv(n_elems, kops.conv_elems_per_wg), 1, 1);
    }

    fn dispatchGemvRows(
        enc: *gpu.Encoder,
        target: dspark.TargetRefs,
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

    fn dispatchDenseGroupF16(
        self: *const DFlash2Drafter,
        enc: *gpu.Encoder,
        target: dspark.TargetRefs,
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
        self: *const DFlash2Drafter,
        enc: *gpu.Encoder,
        target: dspark.TargetRefs,
        x_f32_ref: BufferRef,
        f16_scratch: BufferRef,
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
        dispatchF32ToF16(enc, target, x_f32_ref, f16_scratch, rows * k);
        enc.barrier();
        self.dispatchDenseGroupF16(enc, target, f16_scratch, rows, k, jobs);
    }

    fn dispatchRmsNorm(self: *const DFlash2Drafter, enc: *gpu.Encoder, x_ref: BufferRef, w_ref: BufferRef, out_ref: BufferRef, rows: u32, out_f16: bool, dual_f16_addr: u64) void {
        enc.setPipeline(self.p.rms_norm);
        enc.setRef(x_ref, 0);
        enc.setRef(w_ref, 1);
        enc.setRef(out_ref, 2);
        enc.setU32Pair(rows, if (out_f16) 1 else 0, 3);
        enc.setAddr(dual_f16_addr, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchGroupedConv(
        self: *const DFlash2Drafter,
        enc: *gpu.Encoder,
        x_ref: BufferRef,
        coef_ref: BufferRef,
        base_ref: BufferRef,
        resid_addr: u64,
        out_ref: BufferRef,
        flags: u32,
    ) void {
        enc.setPipeline(self.p.grouped_conv);
        enc.setRef(x_ref, 0);
        enc.setRef(coef_ref, 1);
        enc.setRef(base_ref, 2);
        enc.setAddr(resid_addr, 3);
        enc.setRef(out_ref, 4);
        enc.setU32Pair(flags, 0, 5);
        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kdsp.VEC_WG_SIZE), BLOCK_ROWS, 1);
    }

    fn dispatchGroupedConvNorm(
        self: *const DFlash2Drafter,
        enc: *gpu.Encoder,
        x_ref: BufferRef,
        coef_ref: BufferRef,
        base_ref: BufferRef,
        resid_ref: BufferRef,
        norm_w_ref: BufferRef,
        new_resid_addr: u64,
        out_f32_addr: u64,
        out_f16_addr: u64,
        rows: u32,
        flags: u32,
    ) void {
        enc.setPipeline(self.p.grouped_conv_norm);
        enc.setRef(x_ref, 0);
        enc.setRef(coef_ref, 1);
        enc.setRef(base_ref, 2);
        enc.setRef(resid_ref, 3);
        enc.setRef(norm_w_ref, 4);
        enc.setAddr(new_resid_addr, 5);
        enc.setAddr(out_f32_addr, 6);
        enc.setAddr(out_f16_addr, 7);
        enc.setU32Pair(rows, flags, 8);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchSingleWaveDenseNoBarrier(
        enc: *gpu.Encoder,
        target: dspark.TargetRefs,
        x_f16_ref: BufferRef,
        x_f32_ref: BufferRef,
        w_ref: BufferRef,
        y_ref: BufferRef,
        rows: u32,
        k: u32,
        n: u32,
        use_wmma: bool,
    ) void {
        if (!use_wmma) {
            dispatchGemvRows(enc, target, x_f32_ref, w_ref, y_ref, rows, k, n);
            return;
        }
        if (rows <= 16 and target.gemm_wmma_qk4_m16 != null) {
            enc.setPipeline(target.gemm_wmma_qk4_m16.?);
            enc.setRef(x_f16_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 1, 4);
            enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
        } else if (target.gemm_wmma_qk4 != null) {
            enc.setPipeline(target.gemm_wmma_qk4.?);
            enc.setRef(x_f16_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 0, 4);
            enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_TILE_M), 1);
        } else {
            enc.setPipeline(target.gemm_wmma_qk4_m16.?);
            enc.setRef(x_f16_ref, 0);
            enc.setRef(w_ref, 1);
            enc.setRef(y_ref, 2);
            enc.setU32Pair(rows, n, 3);
            enc.setU32Pair(k, 1, 4);
            enc.dispatchGroups(ceilDiv(n, kpack.WMMA_TILE_N), ceilDiv(rows, kpack.WMMA_M16_TILE_M), 1);
        }
    }

    fn emitDraftLayer0PreAttnStep(
        self: *const DFlash2Drafter,
        enc: *gpu.Encoder,
        step: u32,
        anchor_pos: u32,
        target: dspark.TargetRefs,
        draft_wmma: bool,
    ) void {
        const lw0 = &self.w.layers[0];
        const dual_f16_addr: u64 = if (draft_wmma) self.x_f16.gpu_addr else 0;
        const pre_conv_flags: u32 = if (draft_wmma) kdsp.DFLASH2_CONV_FLAG_OUT_F16 else 0;
        switch (step) {
            0 => {
                enc.setPipeline(target.embed_norm_pipe);
                enc.setBuffer(self.tok_pair_buf, 0, 0);
                enc.setRef(target.token_embd, 1);
                enc.setRef(target.embed_norm, 2);
                enc.setRef(self.anchor_pair, 3);
                enc.setU32Pair(2, HIDDEN_SIZE, 4);
                enc.dispatchGroups(2, 1, 1);
            },
            1 => {
                enc.setPipeline(self.p.init_rows);
                enc.setRef(self.anchor_pair, 0);
                enc.setRef(self.anchor_pair.at(@as(usize, HIDDEN_SIZE) * 4), 1);
                enc.setRef(self.resid, 2);
                enc.setU32Pair(HIDDEN_SIZE, 0, 3);
                enc.dispatchGroups(BLOCK_ROWS, 1, 1);
            },
            2 => {
                self.dispatchRmsNorm(enc, self.resid, lw0.input_norm, self.x_norm, BLOCK_ROWS, false, dual_f16_addr);
            },
            3 => {
                dispatchSingleWaveDenseNoBarrier(enc, target, self.x_f16, self.x_norm, lw0.attn_conv_proj, self.conv_coef, BLOCK_ROWS, HIDDEN_SIZE, CONV_PROJ_DIM, draft_wmma);
            },
            4 => {
                self.dispatchGroupedConv(enc, self.x_norm, self.conv_coef, lw0.attn_conv_base, 0, if (draft_wmma) self.x_f16 else self.y_ref, pre_conv_flags);
            },
            5 => {
                dispatchSingleWaveDenseNoBarrier(enc, target, self.x_f16, self.y_ref, lw0.qkv, self.qkv_raw, BLOCK_ROWS, HIDDEN_SIZE, Q_DIM + 2 * KV_DIM, draft_wmma);
            },
            6 => {
                enc.setPipeline(self.p.block_qkv);
                enc.setRef(self.qkv_raw, 0);
                enc.setAddr(0, 1);
                enc.setAddr(0, 2);
                enc.setRef(lw0.q_norm, 3);
                enc.setRef(lw0.k_norm, 4);
                enc.setRef(self.q_f16, 5);
                enc.setRef(self.k_f16, 6);
                enc.setRef(self.v_f16, 7);
                enc.setU32Pair(anchor_pos, kdsp.BLOCK_QKV_FLAG_INTERLEAVED, 8);
                enc.dispatchGroups(BLOCK_ROWS * (kdsp.DFLASH2_NUM_HEADS + kdsp.NUM_KV_HEADS * 2), 1, 1);
            },
            else => {},
        }
    }

    pub fn absorb(
        self: *DFlash2Drafter,
        enc: *gpu.Encoder,
        taps_ref: gpu.BufferRef,
        start_pos: u32,
        rows: u32,
        target: dspark.TargetRefs,
    ) void {
        if (rows == 0) return;
        const tap_row_bytes: usize = 4 * @as(usize, HIDDEN_SIZE) * 4;
        const kv_sk: u32 = if (self.split_k == 1) 1 else 2;
        var off: u32 = 0;

        while (off < rows) {
            const chunk: u32 = @min(rows - off, ABSORB_CHUNK);
            const taps_cur = taps_ref.at(@as(usize, off) * tap_row_bytes);
            const allow_wmma = self.use_wmma and target.use_wmma and chunk >= 2 and
                (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);

            const fc_jobs = [_]DenseJob{
                .{ .w_ref = self.w.fc, .y_ref = self.abs_fc_out, .n = HIDDEN_SIZE, .split_k = kv_sk },
            };
            self.dispatchDenseGroup(enc, target, taps_cur, self.abs_x_f16, chunk, 4 * HIDDEN_SIZE, &fc_jobs);

            self.dispatchRmsNorm(enc, self.abs_fc_out, self.w.hidden_norm, if (allow_wmma) self.abs_h_f16 else self.abs_h_f32, chunk, allow_wmma, 0);
            enc.barrier();

            const kv_stride_bytes: usize = @as(usize, chunk) * (2 * @as(usize, KV_DIM)) * 4;
            var kv_jobs: [NUM_LAYERS]DenseJob = undefined;
            for (0..NUM_LAYERS) |li| {
                kv_jobs[li] = .{
                    .w_ref = self.w.layers[li].kv,
                    .y_ref = self.abs_kv_raw.at(li * kv_stride_bytes),
                    .n = 2 * KV_DIM,
                    .split_k = kv_sk,
                };
            }
            if (allow_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.abs_h_f16, chunk, HIDDEN_SIZE, &kv_jobs);
            } else {
                for (kv_jobs) |jb| {
                    dispatchGemvRows(enc, target, self.abs_h_f32, jb.w_ref, jb.y_ref, chunk, HIDDEN_SIZE, jb.n);
                }
                enc.barrier();
            }

            enc.setPipeline(self.p.context_kv);
            for (0..NUM_LAYERS) |li| {
                enc.setRef(self.abs_kv_raw.at(li * kv_stride_bytes), 0);
                enc.setAddr(0, 1);
                enc.setRef(self.w.layers[li].k_norm, 2);
                enc.setRef(self.ctx_k[li], 3);
                enc.setRef(self.ctx_v[li], 4);
                enc.setU32Pair(start_pos + off, chunk, 5);
                enc.setU32Pair(self.ring, 0, 6);
                enc.dispatchGroups(chunk * kdsp.NUM_KV_HEADS, 1, 1);
            }
            enc.barrier();

            off += chunk;
        }
        self.committed = start_pos + rows;
    }

    // Lockstep overlap of context absorb with DFlash2 draft prologue + layer-0 pre-attention (7 shared barriers, zero scratch aliasing).
    pub fn encodeAbsorbAndDraft(
        self: *DFlash2Drafter,
        enc: *gpu.Encoder,
        taps_ref: gpu.BufferRef,
        absorb_start_pos: u32,
        absorb_rows: u32,
        anchor_tok: u32,
        anchor_pos: u32,
        depth: u32,
        target: dspark.TargetRefs,
    ) void {
        if (depth == 0 or self.activeDraftVocab(target.unpadded_vocab) < TOP_K) {
            self.absorb(enc, taps_ref, absorb_start_pos, absorb_rows, target);
            return;
        }
        if (absorb_rows == 0 or absorb_rows > ABSORB_CHUNK) {
            self.absorb(enc, taps_ref, absorb_start_pos, absorb_rows, target);
            self.encodeDraftBlock(enc, anchor_tok, anchor_pos, depth, target);
            return;
        }

        const d: u32 = @min(depth, MAX_DRAFT_DEPTH);
        const draft_wmma = self.use_wmma and target.use_wmma and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        const abs_wmma = self.use_wmma and target.use_wmma and absorb_rows >= 2 and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        const kv_sk: u32 = if (self.split_k == 1) 1 else 2;
        const sk_kv_bytes: usize = align256(@as(usize, absorb_rows) * (2 * @as(usize, KV_DIM)) * @as(usize, kv_sk) * 4);
        const sk_fc_bytes: usize = align256(@as(usize, absorb_rows) * @as(usize, HIDDEN_SIZE) * @as(usize, kv_sk) * 4);
        const use_sk = abs_wmma and kv_sk > 1 and absorb_rows <= 16 and
            target.gemm_wmma_qk4_m16 != null and target.split_k_reduce != null and
            sk_fc_bytes <= SPLITK_BUF_BYTES and (NUM_LAYERS * sk_kv_bytes) <= SPLITK_BUF_BYTES;
        const kv_stride_bytes: usize = @as(usize, absorb_rows) * (2 * @as(usize, KV_DIM)) * 4;

        for (0..7) |step_u| {
            const step: u32 = @intCast(step_u);
            if (!abs_wmma) {
                switch (step) {
                    0 => dispatchGemvRows(enc, target, taps_ref, self.w.fc, self.abs_fc_out, absorb_rows, 4 * HIDDEN_SIZE, HIDDEN_SIZE),
                    1 => self.dispatchRmsNorm(enc, self.abs_fc_out, self.w.hidden_norm, self.abs_h_f32, absorb_rows, false, 0),
                    2 => {
                        for (0..NUM_LAYERS) |li| {
                            dispatchGemvRows(enc, target, self.abs_h_f32, self.w.layers[li].kv, self.abs_kv_raw.at(li * kv_stride_bytes), absorb_rows, HIDDEN_SIZE, 2 * KV_DIM);
                        }
                    },
                    3 => {
                        enc.setPipeline(self.p.context_kv);
                        for (0..NUM_LAYERS) |li| {
                            enc.setRef(self.abs_kv_raw.at(li * kv_stride_bytes), 0);
                            enc.setAddr(0, 1);
                            enc.setRef(self.w.layers[li].k_norm, 2);
                            enc.setRef(self.ctx_k[li], 3);
                            enc.setRef(self.ctx_v[li], 4);
                            enc.setU32Pair(absorb_start_pos, absorb_rows, 5);
                            enc.setU32Pair(self.ring, 0, 6);
                            enc.dispatchGroups(absorb_rows * kdsp.NUM_KV_HEADS, 1, 1);
                        }
                    },
                    else => {},
                }
            } else if (!use_sk) {
                switch (step) {
                    0 => dispatchF32ToF16(enc, target, taps_ref, self.abs_x_f16, absorb_rows * (4 * HIDDEN_SIZE)),
                    1 => dispatchSingleWaveDenseNoBarrier(enc, target, self.abs_x_f16, taps_ref, self.w.fc, self.abs_fc_out, absorb_rows, 4 * HIDDEN_SIZE, HIDDEN_SIZE, true),
                    2 => self.dispatchRmsNorm(enc, self.abs_fc_out, self.w.hidden_norm, self.abs_h_f16, absorb_rows, true, 0),
                    3 => {
                        for (0..NUM_LAYERS) |li| {
                            dispatchSingleWaveDenseNoBarrier(enc, target, self.abs_h_f16, self.abs_h_f32, self.w.layers[li].kv, self.abs_kv_raw.at(li * kv_stride_bytes), absorb_rows, HIDDEN_SIZE, 2 * KV_DIM, true);
                        }
                    },
                    4 => {
                        enc.setPipeline(self.p.context_kv);
                        for (0..NUM_LAYERS) |li| {
                            enc.setRef(self.abs_kv_raw.at(li * kv_stride_bytes), 0);
                            enc.setAddr(0, 1);
                            enc.setRef(self.w.layers[li].k_norm, 2);
                            enc.setRef(self.ctx_k[li], 3);
                            enc.setRef(self.ctx_v[li], 4);
                            enc.setU32Pair(absorb_start_pos, absorb_rows, 5);
                            enc.setU32Pair(self.ring, 0, 6);
                            enc.dispatchGroups(absorb_rows * kdsp.NUM_KV_HEADS, 1, 1);
                        }
                    },
                    else => {},
                }
            } else {
                switch (step) {
                    0 => dispatchF32ToF16(enc, target, taps_ref, self.abs_x_f16, absorb_rows * (4 * HIDDEN_SIZE)),
                    1 => {
                        enc.setPipeline(target.gemm_wmma_qk4_m16.?);
                        enc.setRef(self.abs_x_f16, 0);
                        enc.setRef(self.w.fc, 1);
                        enc.setRef(self.splitk_ref, 2);
                        enc.setU32Pair(absorb_rows, HIDDEN_SIZE, 3);
                        enc.setU32Pair(4 * HIDDEN_SIZE, kv_sk, 4);
                        enc.dispatchGroups(ceilDiv(HIDDEN_SIZE, kpack.WMMA_TILE_N), ceilDiv(absorb_rows, kpack.WMMA_M16_TILE_M), kv_sk);
                    },
                    2 => {
                        const fc_elems = absorb_rows * HIDDEN_SIZE;
                        enc.setPipeline(target.split_k_reduce.?);
                        enc.setRef(self.splitk_ref, 0);
                        enc.setRef(self.abs_fc_out, 1);
                        enc.setU32Pair(fc_elems, kv_sk, 2);
                        enc.dispatchGroups(ceilDiv(fc_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                    },
                    3 => self.dispatchRmsNorm(enc, self.abs_fc_out, self.w.hidden_norm, self.abs_h_f16, absorb_rows, true, 0),
                    4 => {
                        enc.setPipeline(target.gemm_wmma_qk4_m16.?);
                        for (0..NUM_LAYERS) |li| {
                            enc.setRef(self.abs_h_f16, 0);
                            enc.setRef(self.w.layers[li].kv, 1);
                            enc.setRef(self.splitk_ref.at(li * sk_kv_bytes), 2);
                            enc.setU32Pair(absorb_rows, 2 * KV_DIM, 3);
                            enc.setU32Pair(HIDDEN_SIZE, kv_sk, 4);
                            enc.dispatchGroups(ceilDiv(2 * KV_DIM, kpack.WMMA_TILE_N), ceilDiv(absorb_rows, kpack.WMMA_M16_TILE_M), kv_sk);
                        }
                    },
                    5 => {
                        const kv_elems = absorb_rows * (2 * KV_DIM);
                        enc.setPipeline(target.split_k_reduce.?);
                        for (0..NUM_LAYERS) |li| {
                            enc.setRef(self.splitk_ref.at(li * sk_kv_bytes), 0);
                            enc.setRef(self.abs_kv_raw.at(li * kv_stride_bytes), 1);
                            enc.setU32Pair(kv_elems, kv_sk, 2);
                            enc.dispatchGroups(ceilDiv(kv_elems, kpack.SPLITK_REDUCE_WG_SIZE), 1, 1);
                        }
                    },
                    6 => {
                        enc.setPipeline(self.p.context_kv);
                        for (0..NUM_LAYERS) |li| {
                            enc.setRef(self.abs_kv_raw.at(li * kv_stride_bytes), 0);
                            enc.setAddr(0, 1);
                            enc.setRef(self.w.layers[li].k_norm, 2);
                            enc.setRef(self.ctx_k[li], 3);
                            enc.setRef(self.ctx_v[li], 4);
                            enc.setU32Pair(absorb_start_pos, absorb_rows, 5);
                            enc.setU32Pair(self.ring, 0, 6);
                            enc.dispatchGroups(absorb_rows * kdsp.NUM_KV_HEADS, 1, 1);
                        }
                    },
                    else => {},
                }
            }

            self.emitDraftLayer0PreAttnStep(enc, step, anchor_pos, target, draft_wmma);
            enc.barrier();
        }

        self.committed = absorb_start_pos + absorb_rows;
        self.encodeDraftFromLayer0Attn(enc, anchor_tok, anchor_pos, d, target);
    }

    pub fn encodeDraftBlock(
        self: *DFlash2Drafter,
        enc: *gpu.Encoder,
        anchor_tok: u32,
        anchor_pos: u32,
        depth: u32,
        target: dspark.TargetRefs,
    ) void {
        if (depth == 0) return;
        const d: u32 = @min(depth, MAX_DRAFT_DEPTH);
        if (self.activeDraftVocab(target.unpadded_vocab) < TOP_K) return;

        const draft_wmma = self.use_wmma and target.use_wmma and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        for (0..7) |step_u| {
            self.emitDraftLayer0PreAttnStep(enc, @intCast(step_u), anchor_pos, target, draft_wmma);
            enc.barrier();
        }
        self.encodeDraftFromLayer0Attn(enc, anchor_tok, anchor_pos, d, target);
    }

    fn encodeDraftFromLayer0Attn(
        self: *DFlash2Drafter,
        enc: *gpu.Encoder,
        anchor_tok: u32,
        anchor_pos: u32,
        d: u32,
        target: dspark.TargetRefs,
    ) void {
        const use_hot = self.isHotVocabActive();
        const vocab_count: u32 = self.activeDraftVocab(target.unpadded_vocab);
        const draft_wmma = self.use_wmma and target.use_wmma and
            (target.gemm_wmma_qk4_m16 != null or target.gemm_wmma_qk4 != null);
        const head_wmma = draft_wmma and d >= 2;
        const sk: u32 = if (self.split_k == 1) 1 else 2;
        const dual_f16_addr: u64 = if (draft_wmma) self.x_f16.gpu_addr else 0;
        const pre_conv_flags: u32 = if (draft_wmma) kdsp.DFLASH2_CONV_FLAG_OUT_F16 else 0;

        // Five DFlash2 layers with fused side-1 grouped_conv + residual + RMSNorm (10 barriers eliminated).
        for (0..NUM_LAYERS) |li| {
            const lw = &self.w.layers[li];

            if (li > 0) {
                const ac_jobs = [_]DenseJob{
                    .{ .w_ref = lw.attn_conv_proj, .y_ref = self.conv_coef, .n = CONV_PROJ_DIM, .split_k = 1 },
                };
                if (draft_wmma) {
                    self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &ac_jobs);
                } else {
                    self.dispatchDenseGroup(enc, target, self.x_norm, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &ac_jobs);
                }

                self.dispatchGroupedConv(enc, self.x_norm, self.conv_coef, lw.attn_conv_base, 0, if (draft_wmma) self.x_f16 else self.y_ref, pre_conv_flags);
                enc.barrier();

                const qkv_jobs = [_]DenseJob{
                    .{ .w_ref = lw.qkv, .y_ref = self.qkv_raw, .n = Q_DIM + 2 * KV_DIM, .split_k = 1 },
                };
                if (draft_wmma) {
                    self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &qkv_jobs);
                } else {
                    self.dispatchDenseGroup(enc, target, self.y_ref, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &qkv_jobs);
                }

                enc.setPipeline(self.p.block_qkv);
                enc.setRef(self.qkv_raw, 0);
                enc.setAddr(0, 1);
                enc.setAddr(0, 2);
                enc.setRef(lw.q_norm, 3);
                enc.setRef(lw.k_norm, 4);
                enc.setRef(self.q_f16, 5);
                enc.setRef(self.k_f16, 6);
                enc.setRef(self.v_f16, 7);
                enc.setU32Pair(anchor_pos, kdsp.BLOCK_QKV_FLAG_INTERLEAVED, 8);
                enc.dispatchGroups(BLOCK_ROWS * (kdsp.DFLASH2_NUM_HEADS + kdsp.NUM_KV_HEADS * 2), 1, 1);
                enc.barrier();
            }

            const attn_flags: u32 = kdsp.ATTN_FLAG_LOCAL | (if (draft_wmma) kdsp.ATTN_FLAG_OUT_F16 else 0);
            enc.setPipeline(self.p.attention);
            enc.setRef(self.q_f16, 0);
            enc.setRef(self.k_f16, 1);
            enc.setRef(self.v_f16, 2);
            enc.setRef(self.ctx_k[li], 3);
            enc.setRef(self.ctx_v[li], 4);
            enc.setRef(if (draft_wmma) self.x_f16 else self.attn_out, 5);
            enc.setU32Pair(self.committed, self.ring, 6);
            enc.setU32Pair(attn_flags, 0, 7);
            enc.dispatchGroups(kdsp.DFLASH2_NUM_HEADS, BLOCK_ROWS, 1);
            enc.barrier();

            const o_jobs = [_]DenseJob{
                .{ .w_ref = lw.o, .y_ref = self.y_ref, .n = HIDDEN_SIZE, .split_k = sk },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, Q_DIM, &o_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.attn_out, self.x_f16, BLOCK_ROWS, Q_DIM, &o_jobs);
            }

            self.dispatchGroupedConvNorm(
                enc,
                self.y_ref,
                self.conv_coef,
                lw.attn_conv_base,
                self.resid,
                lw.post_norm,
                self.next_resid.gpu_addr,
                self.x_norm.gpu_addr,
                dual_f16_addr,
                BLOCK_ROWS,
                0,
            );
            enc.barrier();

            const mc_jobs = [_]DenseJob{
                .{ .w_ref = lw.mlp_conv_proj, .y_ref = self.conv_coef, .n = CONV_PROJ_DIM, .split_k = 1 },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &mc_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.x_norm, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &mc_jobs);
            }

            self.dispatchGroupedConv(enc, self.x_norm, self.conv_coef, lw.mlp_conv_base, 0, if (draft_wmma) self.x_f16 else self.y_ref, pre_conv_flags);
            enc.barrier();

            const gu_jobs = [_]DenseJob{
                .{ .w_ref = lw.gate_up, .y_ref = self.gate_up_raw, .n = 2 * INTER_SIZE, .split_k = 1 },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &gu_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.y_ref, self.x_f16, BLOCK_ROWS, HIDDEN_SIZE, &gu_jobs);
            }

            const sw_elems: u32 = BLOCK_ROWS * INTER_SIZE;
            const sw_flags: u32 = kdsp.SWIGLU_FLAG_INTERLEAVED | (if (draft_wmma) kdsp.SWIGLU_FLAG_OUT_F16 else 0);
            enc.setPipeline(self.p.swiglu);
            enc.setRef(self.gate_up_raw, 0);
            enc.setAddr(0, 1);
            enc.setRef(if (draft_wmma) self.x_f16 else self.act_ref, 2);
            enc.setU32Pair(sw_elems, sw_flags, 3);
            enc.dispatchGroups(ceilDiv(sw_elems, kdsp.VEC_WG_SIZE), 1, 1);
            enc.barrier();

            const dn_jobs = [_]DenseJob{
                .{ .w_ref = lw.down, .y_ref = self.y_ref, .n = HIDDEN_SIZE, .split_k = sk },
            };
            if (draft_wmma) {
                self.dispatchDenseGroupF16(enc, target, self.x_f16, BLOCK_ROWS, INTER_SIZE, &dn_jobs);
            } else {
                self.dispatchDenseGroup(enc, target, self.act_ref, self.x_f16, BLOCK_ROWS, INTER_SIZE, &dn_jobs);
            }

            if (li + 1 < NUM_LAYERS) {
                self.dispatchGroupedConvNorm(
                    enc,
                    self.y_ref,
                    self.conv_coef,
                    lw.mlp_conv_base,
                    self.next_resid,
                    self.w.layers[li + 1].input_norm,
                    self.resid.gpu_addr,
                    self.x_norm.gpu_addr,
                    dual_f16_addr,
                    BLOCK_ROWS,
                    0,
                );
            } else {
                self.dispatchGroupedConvNorm(
                    enc,
                    self.y_ref,
                    self.conv_coef,
                    lw.mlp_conv_base,
                    self.next_resid,
                    self.w.norm,
                    0,
                    if (head_wmma) 0 else self.x_norm.gpu_addr,
                    if (head_wmma) self.x_f16.gpu_addr else 0,
                    d,
                    kdsp.DFLASH2_CONVNORM_FLAG_SHIFT_ROW1,
                );
            }
            enc.barrier();
        }

        // Batched hot/full lm_head + selector hidden projection directly from fused layer-4 conv-norm output.
        const lm_w = if (use_hot) self.hot_lm_head_buf.view(0) else target.lm_head_qk4;
        const head_jobs = [_]DenseJob{
            .{ .w_ref = lm_w, .y_ref = self.unary_logits, .n = vocab_count, .split_k = 1 },
            .{ .w_ref = self.w.sel_h_proj, .y_ref = self.h_proj, .n = RANK, .split_k = 1 },
        };
        if (head_wmma) {
            self.dispatchDenseGroupF16(enc, target, self.x_f16, d, HIDDEN_SIZE, &head_jobs);
        } else {
            self.dispatchDenseGroup(enc, target, self.x_norm, self.x_f16, d, HIDDEN_SIZE, &head_jobs);
        }

        // Exact Top-16 per draft position + CandidateSelector edge scoring with post-softcap=30.
        enc.setPipeline(self.p.top16_stage0);
        enc.setRef(self.unary_logits, 0);
        enc.setRef(self.stage_vals, 1);
        enc.setRef(self.stage_idxs, 2);
        enc.setU32Pair(vocab_count, d, 3);
        enc.dispatchGroups(kdsp.DFLASH2_TOP16_GROUPS, d, 1);
        enc.barrier();

        enc.setPipeline(self.p.top16_stage1);
        enc.setRef(self.stage_vals, 0);
        enc.setRef(self.stage_idxs, 1);
        enc.setRef(self.cand_vals, 2);
        enc.setBuffer(self.cand_ids_buf, 0, 3);
        enc.setU32Pair(d, 0, 4);
        enc.setAddr(if (use_hot) self.w.hot_ids.gpu_addr else 0, 5);
        enc.dispatchGroups(1, d, 1);
        enc.barrier();

        enc.setPipeline(self.p.score_edges);
        enc.setRef(self.w.pred_cb, 0);
        enc.setRef(self.w.succ_cb, 1);
        enc.setBuffer(self.cand_ids_buf, 0, 2);
        enc.setRef(self.cand_vals, 3);
        enc.setRef(self.h_proj, 4);
        enc.setBuffer(self.edge_scores_buf, 0, 5);
        enc.setU32Pair(anchor_tok, d, 6);
        enc.dispatchGroups(TOP_K, d, 1);
        enc.barrier();
    }

    pub fn readDraftedGreedy(
        self: *DFlash2Drafter,
        depth: u32,
        out_tokens: []u32,
        out_probs: []f32,
    ) !usize {
        if (depth == 0 or out_tokens.len == 0 or out_probs.len == 0) return 0;
        const d: usize = @intCast(@min(@min(depth, MAX_DRAFT_DEPTH), @min(out_tokens.len, out_probs.len)));
        var cand_ids: [MAX_DRAFT_DEPTH * TOP_K]u32 = undefined;
        var scores: [MAX_DRAFT_DEPTH * TOP_K * TOP_K]f32 = undefined;
        try self.ctx.download(self.cand_ids_buf, 0, std.mem.sliceAsBytes(cand_ids[0 .. d * TOP_K]));
        try self.ctx.download(self.edge_scores_buf, 0, std.mem.sliceAsBytes(scores[0 .. d * TOP_K * TOP_K]));
        selectGreedyFromScores(d, cand_ids[0 .. d * TOP_K], scores[0 .. d * TOP_K * TOP_K], out_tokens[0..d], out_probs[0..d]);
        return d;
    }

    pub fn readDraftedSampled(
        self: *DFlash2Drafter,
        a: std.mem.Allocator,
        depth: u32,
        params: sampler.SamplingParams,
        rng: *sampler.Rng,
        out_tokens: []u32,
        out_dists: []sampler.SparseDist,
    ) !usize {
        if (depth == 0 or out_tokens.len == 0 or out_dists.len == 0) return 0;
        const d: usize = @intCast(@min(@min(depth, MAX_DRAFT_DEPTH), @min(out_tokens.len, out_dists.len)));
        var cand_ids: [MAX_DRAFT_DEPTH * TOP_K]u32 = undefined;
        var scores: [MAX_DRAFT_DEPTH * TOP_K * TOP_K]f32 = undefined;
        try self.ctx.download(self.cand_ids_buf, 0, std.mem.sliceAsBytes(cand_ids[0 .. d * TOP_K]));
        try self.ctx.download(self.edge_scores_buf, 0, std.mem.sliceAsBytes(scores[0 .. d * TOP_K * TOP_K]));
        try selectSampledFromScores(a, d, cand_ids[0 .. d * TOP_K], scores[0 .. d * TOP_K * TOP_K], params, rng, out_tokens[0..d], out_dists[0..d]);
        return d;
    }
};

pub fn selectGreedyFromScores(
    d: usize,
    cand_ids: []const u32,
    scores: []const f32,
    out_tokens: []u32,
    out_probs: []f32,
) void {
    var prev_c: usize = 0;
    for (0..d) |l| {
        const row = scores[(l * TOP_K + prev_c) * TOP_K ..][0..TOP_K];
        var best_c: usize = 0;
        var best_v: f32 = row[0];
        for (1..TOP_K) |c| {
            if (row[c] > best_v) {
                best_v = row[c];
                best_c = c;
            }
        }
        var sum_exp: f32 = 0.0;
        for (0..TOP_K) |c| {
            sum_exp += @exp(row[c] - best_v);
        }
        out_tokens[l] = cand_ids[l * TOP_K + best_c];
        out_probs[l] = if (sum_exp > 0.0 and std.math.isFinite(sum_exp)) 1.0 / sum_exp else 1.0;
        prev_c = best_c;
    }
}

pub fn selectSampledFromScores(
    a: std.mem.Allocator,
    d: usize,
    cand_ids: []const u32,
    scores: []const f32,
    params: sampler.SamplingParams,
    rng: *sampler.Rng,
    out_tokens: []u32,
    out_dists: []sampler.SparseDist,
) !void {
    var built: usize = 0;
    errdefer {
        for (0..built) |i| out_dists[i].deinit(a);
    }
    var prev_c: usize = 0;
    for (0..d) |l| {
        const row = scores[(l * TOP_K + prev_c) * TOP_K ..][0..TOP_K];
        var best_c: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (0..TOP_K) |c| {
            if (std.math.isFinite(row[c]) and row[c] > best_v) {
                best_v = row[c];
                best_c = @intCast(c);
            }
        }
        var dist = try sampler.SparseDist.build(a, row, best_c, best_v, params);
        const choice_local: usize = @intCast(dist.sample(rng));
        for (dist.cands.items) |*cand| {
            cand.id = cand_ids[l * TOP_K + @as(usize, @intCast(cand.id))];
        }
        out_dists[l] = dist;
        built += 1;
        out_tokens[l] = cand_ids[l * TOP_K + choice_local];
        prev_c = choice_local;
    }
}

test "dflash2 scratch layout and greedy/sampled selector parity" {
    const a = std.testing.allocator;
    const layout = computeScratchLayout();
    try std.testing.expect(layout.total_bytes > 0);
    try std.testing.expect(layout.total_bytes < 64 * 1024 * 1024);

    const d: usize = 3;
    var cand_ids: [d * TOP_K]u32 = undefined;
    for (0..d) |l| {
        for (0..TOP_K) |c| {
            cand_ids[l * TOP_K + c] = @intCast(1000 + l * 100 + c);
        }
    }

    var scores: [d * TOP_K * TOP_K]f32 = @splat(-5.0);
    scores[(0 * TOP_K + 0) * TOP_K + 3] = 8.0;
    scores[(1 * TOP_K + 3) * TOP_K + 7] = 9.0;
    scores[(1 * TOP_K + 0) * TOP_K + 1] = 20.0;
    scores[(2 * TOP_K + 7) * TOP_K + 11] = 10.0;

    var g_toks: [d]u32 = undefined;
    var g_probs: [d]f32 = undefined;
    selectGreedyFromScores(d, &cand_ids, &scores, &g_toks, &g_probs);
    try std.testing.expectEqual(@as(u32, 1003), g_toks[0]);
    try std.testing.expectEqual(@as(u32, 1107), g_toks[1]);
    try std.testing.expectEqual(@as(u32, 1211), g_toks[2]);
    for (g_probs) |p| try std.testing.expect(p > 0.99 and p <= 1.0);

    var rng = sampler.Rng.init(42);
    var s_toks: [d]u32 = undefined;
    var s_dists: [d]sampler.SparseDist = @splat(.{});
    try selectSampledFromScores(a, d, &cand_ids, &scores, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 16 }, &rng, &s_toks, &s_dists);
    defer for (&s_dists) |*sd| sd.deinit(a);
    for (0..d) |l| {
        try std.testing.expect(s_dists[l].probOf(s_toks[l]) > 0.0);
        var sum_p: f32 = 0.0;
        for (s_dists[l].cands.items) |c| sum_p += c.prob;
        try std.testing.expect(@abs(sum_p - 1.0) < 1e-4);
    }
}
