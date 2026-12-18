//! Part 2 of 9 of inkling2.zig: DispatchConfig to buildPackSpecs.
const builtin = @import("builtin");
const os = @import("os.zig");
const spv = @import("spv.zig");
const gguf = @import("gguf.zig");
const pack_cache = @import("pack_cache.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const DispatchEnv = @import("inkling2_01.zig").DispatchEnv;
const FFN_INTERMEDIATE = @import("inkling2_01.zig").FFN_INTERMEDIATE;
const GATE_RANK = @import("inkling2_01.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const KV_FUSED_ROWS = @import("inkling2_01.zig").KV_FUSED_ROWS;
const LOOP_CORE_LAYERS = @import("inkling2_01.zig").LOOP_CORE_LAYERS;
const LOOP_COUNT = @import("inkling2_01.zig").LOOP_COUNT;
const LOOP_END = @import("inkling2_01.zig").LOOP_END;
const LOOP_START = @import("inkling2_01.zig").LOOP_START;
const NUM_EXPERTS = @import("inkling2_01.zig").NUM_EXPERTS;
const NUM_LAYERS = @import("inkling2_01.zig").NUM_LAYERS;
const PACKED_ENTRY_COUNT = @import("inkling2_01.zig").PACKED_ENTRY_COUNT;
const PipeFlags = @import("inkling2_01.zig").PipeFlags;
const QGRS_STRIDE = @import("inkling2_01.zig").QGRS_STRIDE;
const Q_DIM = @import("inkling2_01.zig").Q_DIM;
const TOP_K = @import("inkling2_01.zig").TOP_K;
const VisitInfo = @import("inkling2_01.zig").VisitInfo;
const isGlobalLayer = @import("inkling2_01.zig").isGlobalLayer;
const is_windows = @import("inkling2_01.zig").is_windows;
const selectFusedMoeTileM = @import("inkling2_01.zig").selectFusedMoeTileM;
const selectMoePrefillTileM = @import("inkling2_01.zig").selectMoePrefillTileM;
const std = @import("inkling2_01.zig").std;
const useAtomicMoeDown = @import("inkling2_01.zig").useAtomicMoeDown;
const useAttnBm64 = @import("inkling2_01.zig").useAttnBm64;
const useAttnBn64 = @import("inkling2_01.zig").useAttnBn64;
const useAttnPrepPrefill = @import("inkling2_01.zig").useAttnPrepPrefill;
const useBgemvF16Act = @import("inkling2_01.zig").useBgemvF16Act;
const useBucketGemvM4 = @import("inkling2_01.zig").useBucketGemvM4;
const useDenseK64 = @import("inkling2_01.zig").useDenseK64;
const useGemvRow2 = @import("inkling2_01.zig").useGemvRow2;
const useIndirectMoe = @import("inkling2_01.zig").useIndirectMoe;
const useKvSplitK = @import("inkling2_01.zig").useKvSplitK;
const useLdsV4 = @import("inkling2_01.zig").useLdsV4;
const useLoopCtrlQkvBlend = @import("inkling2_01.zig").useLoopCtrlQkvBlend;
const useLoopYF16 = @import("inkling2_01.zig").useLoopYF16;
const useM8Burst = @import("inkling2_01.zig").useM8Burst;
const useMoe128K32 = @import("inkling2_01.zig").useMoe128K32;
const useMoeDown64x128 = @import("inkling2_01.zig").useMoeDown64x128;
const useMoeDownF16 = @import("inkling2_01.zig").useMoeDownF16;
const useMoeK64 = @import("inkling2_01.zig").useMoeK64;
const useParBucket = @import("inkling2_01.zig").useParBucket;
const useWaveRmsNorm = @import("inkling2_01.zig").useWaveRmsNorm;

pub const DispatchConfig = struct {
    use_wave_rms: bool = false,
    use_gemv_row2: bool = false,
    use_m8_burst: bool = false,
    use_dense_k64: bool = true,
    use_dense_128x128: bool = false,
    use_moe_k64: bool = true,
    use_lds_v4: bool = true,
    use_m16_v4: bool = false,
    use_qkv_blend: bool = false,
    use_loop_y_f16: bool = false,
    use_attn_prep_prefill: bool = false,
    use_attn_bn64: bool = false,
    use_attn_bm64: bool = false,
    use_kv_sk: bool = false,
    use_atomic_bgemv: bool = false,
    use_bgemv_m4: bool = false,
    use_bgemv_f16_act: bool = false,
    use_par_bucket: bool = false,
    use_down_f16: bool = false,
    use_indirect_moe: bool = true,
    fused_tile_m: ?u32 = null,
    moe_tile_m: u32 = 16,
    use_moe_128_k32: bool = false,
    use_gu_128x128_k32: bool = false,
    use_dn_128x128_f16: bool = false,
    use_dn_128x256_f16: bool = false,
    use_dn_64x128: bool = false,
    use_atomic_dn_64x128: bool = false,
    use_dn_64x128_f16: bool = false,
    prof_on: bool = false,

    pub fn resolve(env: DispatchEnv, pf: PipeFlags, rows: u32, pos0: u32) DispatchConfig {
        const use_lds_v4 = useLdsV4(env.lds_v4, true);
        const use_m16_v4 = use_lds_v4 and pf.has_m16_v4;
        const use_qkv_blend = useLoopCtrlQkvBlend(env.qkv_blend, use_lds_v4, pf.has_loop_ctrl_qkv_k64_v4);
        const use_loop_y_f16 = useLoopYF16(env.loop_y_f16_env, use_lds_v4, pf.has_rms_norm_f16_inout);
        const use_attn_prep_prefill = useAttnPrepPrefill(env.attn_prep_prefill, rows, pf.has_attn_prep_prefill);
        const use_attn_bn64 = useAttnBn64(env.attn_bn64_env, pf.has_attn_bn64);
        const use_attn_bm64 = useAttnBm64(env.attn_bm64_env, rows, pf.has_attn_bm64);
        const use_dense_k64 = useDenseK64(env.k64, env.dense_k64, true);
        const use_dense_128x128 = (rows >= 256) and pf.has_dense_128x128_k32_v4 and (if (env.dense_128x128) |raw| std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "1") else false);
        const use_moe_k64 = useMoeK64(env.k64, true);
        const use_wave_rms = useWaveRmsNorm(rows, env.wave_rms, pf.has_rms_norm_wave);
        const use_gemv_row2 = useGemvRow2(env.gemv_row2, pf.has_gemv_qk4_row2);
        const use_m8_burst = useM8Burst(rows, env.m8_burst, pf.has_gemm_qk4_m8_burst);
        const use_kv_sk = useKvSplitK(rows, env.kv_sk, pf.has_splitk_reduce);
        const use_atomic_bgemv = useAtomicMoeDown(env.atomic_down, pf.has_bgemv_down_atomic);
        const use_bgemv_m4 = !use_atomic_bgemv and useBucketGemvM4(env.bgemv_m4, pf.has_bgemv_m4);
        const use_bgemv_f16_act = !use_atomic_bgemv and useBucketGemvM4(env.bgemv_m4, true) and useBgemvF16Act(env.bgemv_f16_act, pf.has_bgemv_gu_f16_m4, pf.has_bgemv_dn_f16_in_m4, pf.has_unbucket_f16);
        const use_indirect_moe = useIndirectMoe(env.indirect_moe);

        const has_k64_gu = use_moe_k64 and ((use_lds_v4 and pf.has_wmma_64x64_gu_k64_v4) or pf.has_wmma_64x64_gu_k64);
        const has_k64_dn = use_moe_k64 and ((use_lds_v4 and pf.has_wmma_64x128_dn_k64_v4) or pf.has_wmma_64x128_dn_k64);
        const has_dn_64x128_f16 = pf.has_wmma_64x128_dn_f16 or has_k64_dn;
        const use_down_f16 = useMoeDownF16(env.down_f32, has_dn_64x128_f16, pf.has_unbucket_f16);
        const has_atomic_dn_64x128 = useAtomicMoeDown(env.atomic_down, pf.has_wmma_64x128_dn_atomic);
        const has_any_dn_64x128 = pf.has_wmma_64x128_dn or use_down_f16 or has_atomic_dn_64x128;
        const allow_dn_64x128 = useMoeDown64x128(kprefill.WMMA_TILE_M64, env.down_n64, has_any_dn_64x128);
        const has_down_64 = pf.has_wmma_64x64_dn or allow_dn_64x128;
        const has_w25_128 = useMoe128K32(env.moe_128_k32, pf.has_moe_bucket_build_tiled and pf.has_wmma_128x64_gu_k32_v4 and pf.has_wmma_128x128_dn_f16_k32_v4 and pf.has_unbucket_f16);
        const want_w25_dn_f16 = has_w25_128 and useMoeDownF16(env.down_f32, pf.has_wmma_128x128_dn_f16_k32_v4, pf.has_unbucket_f16) and !has_atomic_dn_64x128;
        const has_32 = pf.has_moe_bucket_build_tiled and pf.has_wmma_32x64_gu and pf.has_wmma_32x64_dn;
        const has_64 = pf.has_moe_bucket_build_tiled and pf.has_wmma_64x64_gu and has_down_64;
        const has_128 = pf.has_moe_bucket_build_tiled and pf.has_wmma_128x64_gu and (pf.has_wmma_128x64_dn or want_w25_dn_f16);
        const has_fused_64 = pf.has_moe_bucket_build_tiled and (pf.has_wmma_64x64_gu_situ_f16 or has_k64_gu) and has_down_64;
        const has_fused_128 = pf.has_moe_bucket_build_tiled and (pf.has_wmma_128x64_gu_situ_f16 or has_w25_128) and (pf.has_wmma_128x64_dn or want_w25_dn_f16);
        const fused_env_off = if (env.fused_gu) |raw| std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "0") else false;
        const base_fused_tile_m = selectFusedMoeTileM(rows, env.fused_gu, env.moe_tile_m, has_fused_64, has_fused_128);
        const fused_tile_m: ?u32 = if (want_w25_dn_f16 and !fused_env_off and env.moe_tile_m == null and rows >= 3072)
            kprefill.WMMA_TILE_M128
        else
            base_fused_tile_m;
        const moe_tile_m = fused_tile_m orelse selectMoePrefillTileM(rows, env.moe_tile_m, has_32, has_64, has_128);
        const use_moe_128_k32 = (moe_tile_m == kprefill.WMMA_TILE_M128) and has_w25_128;
        const use_moe_wide = useMoe128K32(env.moe_wide, true);
        const use_gu_128x128_k32 = use_moe_128_k32 and use_moe_wide and pf.has_wmma_128x128_gu_k32_v4;
        const use_dn_128x128_f16 = (moe_tile_m == kprefill.WMMA_TILE_M128) and want_w25_dn_f16;
        const use_dn_128x256_f16 = use_dn_128x128_f16 and use_moe_wide and pf.has_wmma_128x256_dn_f16_k32_v4;
        const use_dn_64x128 = useMoeDown64x128(moe_tile_m, env.down_n64, has_any_dn_64x128);
        const use_atomic_dn_64x128 = pf.has_moe_bucket_build_tiled and use_dn_64x128 and has_atomic_dn_64x128;
        const use_dn_64x128_f16 = (moe_tile_m == kprefill.WMMA_TILE_M64) and use_dn_64x128 and !use_atomic_dn_64x128 and use_down_f16;
        const use_par_bucket = useParBucket(rows, env.par_bucket, pf.has_par_bucket, use_atomic_dn_64x128);
        const prof_env_on = if (env.profile) |v| (v.len > 0 and v[0] == '1') else false;
        const prof_on = prof_env_on and ((rows == 1 and (pos0 == 15 or pos0 == 513)) or (rows >= 2 and rows <= 8 and pos0 >= 25 and pos0 <= 36) or (rows >= 64 and pos0 == 0));

        return .{
            .use_wave_rms = use_wave_rms,
            .use_gemv_row2 = use_gemv_row2,
            .use_m8_burst = use_m8_burst,
            .use_dense_k64 = use_dense_k64,
            .use_dense_128x128 = use_dense_128x128,
            .use_moe_k64 = use_moe_k64,
            .use_lds_v4 = use_lds_v4,
            .use_m16_v4 = use_m16_v4,
            .use_qkv_blend = use_qkv_blend,
            .use_loop_y_f16 = use_loop_y_f16,
            .use_attn_prep_prefill = use_attn_prep_prefill,
            .use_attn_bn64 = use_attn_bn64,
            .use_attn_bm64 = use_attn_bm64,
            .use_kv_sk = use_kv_sk,
            .use_atomic_bgemv = use_atomic_bgemv,
            .use_bgemv_m4 = use_bgemv_m4,
            .use_bgemv_f16_act = use_bgemv_f16_act,
            .use_par_bucket = use_par_bucket,
            .use_down_f16 = use_down_f16,
            .use_indirect_moe = use_indirect_moe,
            .fused_tile_m = fused_tile_m,
            .moe_tile_m = moe_tile_m,
            .use_moe_128_k32 = use_moe_128_k32,
            .use_gu_128x128_k32 = use_gu_128x128_k32,
            .use_dn_128x128_f16 = use_dn_128x128_f16,
            .use_dn_128x256_f16 = use_dn_128x256_f16,
            .use_dn_64x128 = use_dn_64x128,
            .use_atomic_dn_64x128 = use_atomic_dn_64x128,
            .use_dn_64x128_f16 = use_dn_64x128_f16,
            .prof_on = prof_on,
        };
    }
};

pub fn visitSchedule(visit_idx: usize) VisitInfo {
    const layer: usize = if (visit_idx < LOOP_START)
        visit_idx
    else if (visit_idx < LOOP_START + LOOP_CORE_LAYERS * LOOP_COUNT)
        LOOP_START + ((visit_idx - LOOP_START) % LOOP_CORE_LAYERS)
    else
        LOOP_END + (visit_idx - (LOOP_START + LOOP_CORE_LAYERS * LOOP_COUNT));

    const pass: u8 = if (visit_idx < LOOP_START)
        0
    else if (visit_idx < LOOP_START + LOOP_CORE_LAYERS * LOOP_COUNT)
        @intCast(1 + (visit_idx - LOOP_START) / LOOP_CORE_LAYERS)
    else
        0;

    const boundary = (layer % 6) == 0;
    const blocks_in: u32 = @intCast((layer + 5) / 6);
    return .{
        .layer = layer,
        .pass = pass,
        .cache_slot = visit_idx,
        .gated = pass >= 2,
        .is_global = isGlobalLayer(layer),
        .boundary = boundary,
        .blocks_in = blocks_in,
        .mlp_sources_blocks = blocks_in + @intFromBool(boundary),
    };
}

// Strided row copy kernel: dst[row, d] = src[row * src_row_stride + src_elem_off + d].
pub fn buildCopyRowsF32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const dst_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const h_dim = b.loadSlotU32Hi(2);
    const src_row_stride = b.loadSlotU32Lo(3);
    const src_elem_off = b.loadSlotU32Hi(3);

    const d = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const src_col = b.uadd(src_elem_off, d);
    const val = b.loadF32(b.addr2D(src_base, row, src_row_stride, src_col, 2));
    b.storeF32(b.addr2D(dst_base, row, h_dim, d, 2), val);

    return try b.finish();
}

// Device-side zero fill kernel used by reset() on non-host-visible VRAM.
pub fn buildZeroU32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const dst_base = b.loadSlot(0);
    const count = b.loadSlotU32Lo(1);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    b.storeU32(b.addrU32(dst_base, gid), b.constU32(0));
    return try b.finish();
}

// Bucketed F32 SiTU activation for TFQ3 WMMA MoE prior to FWHT-128.
pub fn buildSituF32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, kink2.VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const gu_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const total_pairs = b.loadSlotU32Lo(2);
    const i_dim = b.loadSlotU32Hi(2);

    const gid = b.globalIdX();
    const total_elems = b.umul(total_pairs, i_dim);
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);

    const pair = b.udiv32(gid, i_dim);
    const col = b.umod32(gid, i_dim);
    const gu_stride = b.shl32(i_dim, b.constU32(1));
    const g = b.loadF32(b.addr2D(gu_base, pair, gu_stride, col, 2));
    const u = b.loadF32(b.addr2D(gu_base, pair, gu_stride, b.uadd(col, i_dim), 2));

    const g_tanh = b.tanh(b.fClamp(b.fmul(g, b.constF32(0.25)), b.constF32(-15.0), b.constF32(15.0)));
    const g_sig = b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(g))));
    const g_term = b.fmul(b.fmul(b.constF32(4.0), g_tanh), g_sig);
    const u_term = b.fmul(b.constF32(25.0), b.tanh(b.fClamp(b.fmul(u, b.constF32(0.04)), b.constF32(-15.0), b.constF32(15.0))));
    b.storeF32(b.addrF32(out_base, gid), b.fmul(g_term, u_term));

    return try b.finish();
}

pub const win = struct {
    pub const HANDLE = *anyopaque;
    pub const BOOL = i32;
    pub const DWORD = u32;
    pub const GENERIC_WRITE: DWORD = 0x40000000;
    pub const CREATE_NEW: DWORD = 1;
    pub const CREATE_ALWAYS: DWORD = 2;
    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    pub const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    pub const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    pub extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    pub extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, dwFlags: DWORD) callconv(.winapi) BOOL;
    pub extern "kernel32" fn DeleteFileA(lpFileName: [*:0]const u8) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) DWORD;
};

pub const posix = struct {
    pub const O_WRONLY: c_int = 1;
    pub const O_CREAT: c_int = if (builtin.os.tag == .macos) 0x0200 else 0o100;
    pub const O_TRUNC: c_int = if (builtin.os.tag == .macos) 0x0400 else 0o1000;

    pub extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    pub extern "c" fn close(fd: c_int) c_int;
    pub extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    pub extern "c" fn rename(old_path: [*:0]const u8, new_path: [*:0]const u8) c_int;
    pub extern "c" fn unlink(path: [*:0]const u8) c_int;
    pub extern "c" fn getpid() c_int;
};

pub fn currentPid() u32 {
    if (comptime is_windows) return win.GetCurrentProcessId();
    const pid = posix.getpid();
    return if (pid >= 0) @intCast(pid) else 0;
}

pub fn removeFilePath(a: std.mem.Allocator, path: []const u8) void {
    const zpath = a.dupeSentinel(u8, path, 0) catch return;
    defer a.free(zpath);
    if (comptime is_windows) {
        _ = win.DeleteFileA(zpath.ptr);
    } else {
        _ = posix.unlink(zpath.ptr);
    }
}

pub fn atomicRenamePath(a: std.mem.Allocator, src: []const u8, dst: []const u8) !void {
    const zsrc = try a.dupeSentinel(u8, src, 0);
    defer a.free(zsrc);
    const zdst = try a.dupeSentinel(u8, dst, 0);
    defer a.free(zdst);
    if (comptime is_windows) {
        if (win.MoveFileExA(zsrc.ptr, zdst.ptr, win.MOVEFILE_REPLACE_EXISTING) == 0) {
            _ = win.DeleteFileA(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    } else {
        if (posix.rename(zsrc.ptr, zdst.ptr) != 0) {
            _ = posix.unlink(zsrc.ptr);
            return error.CacheRenameFailed;
        }
    }
}

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn computeFingerprint(gguf_path: []const u8, file_size: u64, vocab_size: u32, unpadded_vocab: u32) u64 {
    return computeFingerprintFor(gguf_path, file_size, vocab_size, unpadded_vocab, false);
}

pub fn computeFingerprintFor(gguf_path: []const u8, file_size: u64, vocab_size: u32, unpadded_vocab: u32, use_tfq3: bool) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, if (use_tfq3) "inkling2_tfq3_v2" else "inkling2_qk4_v1");
    fnvUpdate(&h, gguf_path);
    fnvUpdate(&h, std.mem.asBytes(&file_size));
    const dims = [_]u32{
        NUM_LAYERS,
        HIDDEN_SIZE,
        NUM_EXPERTS,
        TOP_K,
        FFN_INTERMEDIATE,
        LOOP_START,
        LOOP_END,
        LOOP_COUNT,
        GATE_RANK,
        vocab_size,
        unpadded_vocab,
    };
    fnvUpdate(&h, std.mem.sliceAsBytes(&dims));
    return h;
}

pub fn cacheFilePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    return cacheFilePathFor(a, fingerprint, false);
}

pub fn cacheFilePathFor(a: std.mem.Allocator, fingerprint: u64, use_tfq3: bool) ![]u8 {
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

    var fname_buf: [48]u8 = undefined;
    const fname = if (use_tfq3)
        std.fmt.bufPrint(&fname_buf, "ink2_tfq3_{x:0>16}.vktf", .{fingerprint}) catch unreachable
    else
        std.fmt.bufPrint(&fname_buf, "ink2_{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}

pub const PackKind = enum {
    token_embd,
    output,
    layer_qgrs,
    layer_kv,
    layer_o,
    layer_gu_exps,
    layer_down_exps,
};

pub const PackSpec = struct {
    name_buf: [pack_cache.max_name_len]u8 = @splat(0),
    name_len: u8 = 0,
    kind: PackKind = .token_embd,
    layer: u8 = 0,
    n: u32 = 0,
    k: u32 = 0,
    format: u32 = pack_cache.FORMAT_QK4_256,
    byte_len: usize = 0,

    pub fn name(self: *const PackSpec) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn init(str: []const u8, kind: PackKind, layer: u8, n: u32, k: u32, format: u32, byte_len: usize) PackSpec {
        var out = PackSpec{
            .kind = kind,
            .layer = layer,
            .n = n,
            .k = k,
            .format = format,
            .byte_len = byte_len,
            .name_len = @intCast(str.len),
        };
        @memcpy(out.name_buf[0..str.len], str);
        return out;
    }
};

pub fn buildPackSpecs(vocab_size: u32, use_tfq3: bool) [PACKED_ENTRY_COUNT]PackSpec {
    var specs: [PACKED_ENTRY_COUNT]PackSpec = undefined;
    var idx: usize = 0;

    specs[idx] = PackSpec.init(
        "token_embd",
        .token_embd,
        0,
        vocab_size,
        HIDDEN_SIZE,
        pack_cache.FORMAT_QK4_256,
        gguf.qk4_256ByteSize(vocab_size, HIDDEN_SIZE),
    );
    idx += 1;

    const proj_fmt: u32 = if (use_tfq3) gguf.FORMAT_QK3_128 else pack_cache.FORMAT_QK4_256;
    const dn_fmt: u32 = if (use_tfq3) gguf.FORMAT_QK3_128 else gguf.FORMAT_QK4_128;

    specs[idx] = PackSpec.init(
        "output",
        .output,
        0,
        vocab_size,
        HIDDEN_SIZE,
        proj_fmt,
        if (use_tfq3) gguf.qk3_128ByteSize(vocab_size, HIDDEN_SIZE) else gguf.qk4_256ByteSize(vocab_size, HIDDEN_SIZE),
    );
    idx += 1;

    var name_tmp: [pack_cache.max_name_len]u8 = undefined;
    for (0..NUM_LAYERS) |li| {
        const l_u8: u8 = @intCast(li);

        const qgrs_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.qgrs", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            qgrs_name,
            .layer_qgrs,
            l_u8,
            QGRS_STRIDE,
            HIDDEN_SIZE,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(QGRS_STRIDE, HIDDEN_SIZE) else gguf.qk4_256ByteSize(QGRS_STRIDE, HIDDEN_SIZE),
        );
        idx += 1;

        const kv_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.kv", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            kv_name,
            .layer_kv,
            l_u8,
            KV_FUSED_ROWS,
            HIDDEN_SIZE,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(KV_FUSED_ROWS, HIDDEN_SIZE) else gguf.qk4_256ByteSize(KV_FUSED_ROWS, HIDDEN_SIZE),
        );
        idx += 1;

        const o_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.o", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            o_name,
            .layer_o,
            l_u8,
            HIDDEN_SIZE,
            Q_DIM,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(HIDDEN_SIZE, Q_DIM) else gguf.qk4_256ByteSize(HIDDEN_SIZE, Q_DIM),
        );
        idx += 1;

        const gu_rows: u32 = NUM_EXPERTS * (2 * FFN_INTERMEDIATE);
        const gu_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.gu_exps", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            gu_name,
            .layer_gu_exps,
            l_u8,
            gu_rows,
            HIDDEN_SIZE,
            proj_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(gu_rows, HIDDEN_SIZE) else gguf.qk4_256ByteSize(gu_rows, HIDDEN_SIZE),
        );
        idx += 1;

        const dn_rows: u32 = NUM_EXPERTS * HIDDEN_SIZE;
        const dn_name = std.fmt.bufPrint(&name_tmp, "blk.{d}.down_exps", .{li}) catch unreachable;
        specs[idx] = PackSpec.init(
            dn_name,
            .layer_down_exps,
            l_u8,
            dn_rows,
            FFN_INTERMEDIATE,
            dn_fmt,
            if (use_tfq3) gguf.qk3_128ByteSize(dn_rows, FFN_INTERMEDIATE) else gguf.qk4_128ByteSize(dn_rows, FFN_INTERMEDIATE),
        );
        idx += 1;
    }

    return specs;
}
