//! Part 5 of 9 of inkling2.zig: PrefixSnapshot to Inkling2Model.
const gpu = @import("gpu.zig");
const paged_kv = @import("paged_kv.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const gguf = @import("gguf.zig");
const pack_cache = @import("pack_cache.zig");
const kpack = @import("kernels_pack.zig");
const dspark = @import("dspark.zig");
const dflash2_ink2 = @import("dflash2_ink2.zig");
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const CacheStreamWriter = @import("inkling2_03.zig").CacheStreamWriter;
const DEFAULT_DSPARK_THRESH = @import("inkling2_01.zig").DEFAULT_DSPARK_THRESH;
const DEFAULT_UNPADDED_VOCAB = @import("inkling2_01.zig").DEFAULT_UNPADDED_VOCAB;
const DEFAULT_VOCAB = @import("inkling2_01.zig").DEFAULT_VOCAB;
const DispatchConfig = @import("inkling2_02.zig").DispatchConfig;
const Inkling2Weights = @import("inkling2_03.zig").Inkling2Weights;
const KV_SPLIT_BYTE_OFF_QK3 = @import("inkling2_01.zig").KV_SPLIT_BYTE_OFF_QK3;
const MAX_PREFILL_CHUNK = @import("inkling2_01.zig").MAX_PREFILL_CHUNK;
const NUM_LAYERS = @import("inkling2_01.zig").NUM_LAYERS;
const NUM_VISITS = @import("inkling2_01.zig").NUM_VISITS;
const PACKED_ENTRY_COUNT = @import("inkling2_01.zig").PACKED_ENTRY_COUNT;
const PackSpec = @import("inkling2_02.zig").PackSpec;
const Pipelines = @import("inkling2_04.zig").Pipelines;
const Stats = @import("inkling2_01.zig").Stats;
const buildCopyRowsF32 = @import("inkling2_02.zig").buildCopyRowsF32;
const buildPackSpecs = @import("inkling2_02.zig").buildPackSpecs;
const buildSituF32 = @import("inkling2_02.zig").buildSituF32;
const buildZeroU32 = @import("inkling2_02.zig").buildZeroU32;
const computeFingerprint = @import("inkling2_02.zig").computeFingerprint;
const computeFingerprintFor = @import("inkling2_02.zig").computeFingerprintFor;
const computePrunedDraftCount = @import("inkling2_01.zig").computePrunedDraftCount;
const parseDsparkThreshold = @import("inkling2_01.zig").parseDsparkThreshold;
const removeFilePath = @import("inkling2_02.zig").removeFilePath;
const std = @import("inkling2_01.zig").std;
const visitSchedule = @import("inkling2_02.zig").visitSchedule;

pub const PrefixSnapshot = struct {
    tokens: []u32 = &.{},
    pos: u32 = 0,
    local_win: u32 = 0,
    global_k_bufs: [8]Buffer = @splat(.{}),
    global_v_bufs: [8]Buffer = @splat(.{}),
    global_pages: ?paged_kv.Snapshot = null,
    local_kv_buf: Buffer = .{},
    conv_hist_buf: Buffer = .{},
    dspark_snap: ?dspark.DSparkDrafter.Snapshot = null,

    pub fn deinit(self: *PrefixSnapshot, a: std.mem.Allocator, ctx: *gpu.Context) void {
        if (self.tokens.len > 0) a.free(self.tokens);
        for (self.global_k_bufs) |b| ctx.freeBuffer(b);
        for (self.global_v_bufs) |b| ctx.freeBuffer(b);
        if (self.global_pages) |*pages| pages.deinit();
        ctx.freeBuffer(self.local_kv_buf);
        ctx.freeBuffer(self.conv_hist_buf);
        if (self.dspark_snap) |*ds| ds.deinit(ctx);
        self.* = .{};
    }

    fn pushBufs(dst: []Buffer, len: *usize, slice: []const Buffer) void {
        @memcpy(dst[len.*..][0..slice.len], slice);
        len.* += slice.len;
    }

    pub fn collectDmaOperands(self: *const PrefixSnapshot, m: *const Inkling2Model, out: *[192]Buffer) []const Buffer {
        var n: usize = 0;
        for ([_][]const Buffer{ &self.global_k_bufs, &self.global_v_bufs, &.{ self.local_kv_buf, self.conv_hist_buf, m.conv_hist_buf }, &m.visit_k_buf, &m.visit_v_buf }) |s| pushBufs(out, &n, s);
        if (self.dspark_snap) |ds| pushBufs(out, &n, &.{ ds.local_kv, ds.global_k, ds.global_v, ds.newest_f_buf });
        if (m.dspark_drafter) |*dr| switch (dr.*) {
            .dspark => |*d| {
                pushBufs(out, &n, &d.kv_cache_bufs);
                pushBufs(out, &n, &.{d.scratch_buf});
            },
            .dflash2 => |*d| pushBufs(out, &n, &d.kv_cache_bufs),
        };
        return out[0..n];
    }
};

pub const SharedPrefixHeader = extern struct {
    magic: [8]u8 = "VKTFKV01".*,
    compatibility: u64,
    tokens: u32,
    draft_tokens: u32,
    has_draft: u32,
    reserved: u32 = 0,
};

pub const shared_prefix_max_tokens = 65536;

pub const PrefixChecksum = std.crypto.hash.blake2.Blake2b128;

pub fn readSnapshotBuffer(ctx: *gpu.Context, body: []const u8, off: *usize, size: usize) !Buffer {
    if (size > body.len - off.*) return error.InvalidPrefixSnapshot;
    const buf = try ctx.allocDeviceBuffer(size);
    errdefer ctx.freeBuffer(buf);
    try ctx.upload(buf, 0, body[off.*..][0..size]);
    off.* += size;
    return buf;
}

pub fn writeSnapshotBuffer(ctx: *gpu.Context, writer: *CacheStreamWriter, hash: *PrefixChecksum, scratch: []u8, buf: Buffer) !void {
    try writeSnapshotRange(ctx, writer, hash, scratch, buf, 0, buf.len);
}

pub fn writeSnapshotRange(ctx: *gpu.Context, writer: *CacheStreamWriter, hash: *PrefixChecksum, scratch: []u8, buf: Buffer, offset: usize, len: usize) !void {
    var off: usize = 0;
    while (off < len) {
        const chunk = scratch[0..@min(scratch.len, len - off)];
        try ctx.download(buf, offset + off, chunk);
        hash.update(chunk);
        try writer.writeAll(chunk);
        off += chunk.len;
    }
}

pub const INITIAL_GLOBAL_RING: u32 = 32768;

pub const Inkling2Model = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    w: Inkling2Weights,
    p: Pipelines,
    max_context: u32,
    prefill_chunk_rows: u32 = MAX_PREFILL_CHUNK,
    local_ring: u32,
    global_ring: u32,
    global_pages: ?*paged_kv.Pool = null,
    use_wmma: bool,
    use_tfq3: bool,
    cur_cfg: DispatchConfig = .{},
    /// The VULKAN_TF_INK2_* dispatch switches, read once at init; each forward resolves from these, not 25 getenvs.
    dispatch_env: @import("inkling2_01.zig").DispatchEnv = .{},
    pos: u32 = 0,
    has_logits: bool = false,
    logits_softcapped: bool = false,

    scratch_bufs: std.ArrayList(Buffer) = .empty,
    tokens_buf: Buffer = .{},
    out_tok_buf: Buffer = .{},
    p_buf: Buffer = .{},
    partial_buf: Buffer = .{},
    prelude_buf: Buffer = .{},
    bank0_buf: Buffer = .{},
    bank1_buf: Buffer = .{},
    blocks_buf: Buffer = .{},
    msg_weights_buf: Buffer = .{},
    hm_norm_buf: Buffer = .{},
    zeta_buf: Buffer = .{},
    ar_buf: Buffer = .{},
    norm_buf: Buffer = .{},
    qgrs_buf: Buffer = .{},
    kv_raw_buf: Buffer = .{},
    k_conv_buf: Buffer = .{},
    v_conv_buf: Buffer = .{},
    k_dyn_proj_buf: Buffer = .{},
    v_dyn_proj_buf: Buffer = .{},
    q_f16_buf: Buffer = .{},
    r_f16_buf: Buffer = .{},
    attn_split_buf: Buffer = .{},
    attn_out_buf: Buffer = .{},
    attn_dense_buf: Buffer = .{},
    router_logits_buf: Buffer = .{},
    route_ids_buf: Buffer = .{},
    route_weights_buf: Buffer = .{},
    moe_act_buf: Buffer = .{},
    bucket_tok_buf: Buffer = .{},
    bucket_wt_buf: Buffer = .{},
    bucket_chunk_cnt_buf: Buffer = .{},
    bucket_chunk_off_buf: Buffer = .{},
    inv_pos_buf: Buffer = .{},
    tile_meta_buf: Buffer = .{},
    total_tiles_buf: Buffer = .{},
    gu_bucket_buf: Buffer = .{},
    act_bucket_f16_buf: Buffer = .{},
    x_f16_buf: Buffer = .{},
    x_f16_stride: usize = 0,
    splitk_buf: Buffer = .{},
    argmax_vals_buf: Buffer = .{},
    argmax_idxs_buf: Buffer = .{},
    logits_buf: Buffer = .{},
    host_logits: []f32 = &.{},

    conv_hist_buf: Buffer = .{},
    global_kv_bufs: std.ArrayList(Buffer) = .empty,
    visit_k_buf: [NUM_VISITS]Buffer = @splat(.{}),
    visit_k_off: [NUM_VISITS]usize = @splat(0),
    visit_v_buf: [NUM_VISITS]Buffer = @splat(.{}),
    visit_v_off: [NUM_VISITS]usize = @splat(0),
    visit_k_cache: [NUM_VISITS]BufferRef = @splat(.{}),
    visit_v_cache: [NUM_VISITS]BufferRef = @splat(.{}),

    gguf_path: []u8 = &.{},
    dspark_drafter: ?SpecDrafter = null,
    taps_buf: ?Buffer = null,
    conv_hist_backup: ?Buffer = null,
    conv_trace_buf: ?Buffer = null,
    verify_logits_buf: ?Buffer = null,
    capture_tap_pipe: ?Pipeline = null,
    conv_rollback_pipe: ?Pipeline = null,
    pending_dspark_commit: ?PendingDSparkCommit = null,
    dspark_prof_steps: u32 = 0,

    pub const SpecDrafter = union(enum) {
        dspark: dspark.DSparkDrafter,
        dflash2: dflash2_ink2.DFlash2Drafter,

        pub fn deinit(self: *SpecDrafter) void {
            switch (self.*) {
                .dspark => |*d| d.deinit(),
                .dflash2 => |*d| d.deinit(),
            }
        }

        pub fn isDflash2(self: *const SpecDrafter) bool {
            return self.* == .dflash2;
        }

        pub fn stats(self: *const SpecDrafter) dspark.Stats {
            return switch (self.*) {
                .dspark => |*d| d.stats(),
                .dflash2 => |*d| d.stats(),
            };
        }

        pub fn ensureCapacity(self: *SpecDrafter, need_pos: u32) !void {
            switch (self.*) {
                .dspark => |*d| try d.ensureCapacity(need_pos),
                .dflash2 => |*d| try d.ensureCapacity(need_pos),
            }
        }

        pub fn saveSnapshot(self: *const SpecDrafter, cb: gpu.CommandBuffer) !dspark.DSparkDrafter.Snapshot {
            return switch (self.*) {
                .dspark => |*d| try d.saveSnapshot(cb),
                .dflash2 => |*d| try d.saveSnapshot(cb),
            };
        }

        pub fn snapshotFingerprint(self: *const SpecDrafter) u64 {
            return switch (self.*) {
                .dspark => |*d| d.snapshotFingerprint(),
                .dflash2 => |*d| d.snapshotFingerprint(),
            };
        }

        pub fn snapshotBufferSizes(self: *const SpecDrafter, committed: u32) [4]usize {
            return switch (self.*) {
                .dspark => |*d| d.snapshotBufferSizes(committed),
                .dflash2 => |*d| d.snapshotBufferSizes(committed),
            };
        }

        pub fn prepareSnapshotRestore(self: *SpecDrafter, snap: *const dspark.DSparkDrafter.Snapshot) !void {
            switch (self.*) {
                .dspark => |*d| try d.prepareSnapshotRestore(snap),
                .dflash2 => |*d| try d.prepareSnapshotRestore(snap),
            }
        }

        pub fn retainRestoredPages(self: *SpecDrafter, snap: *dspark.DSparkDrafter.Snapshot) !void {
            switch (self.*) {
                .dspark => |*d| try d.retainRestoredPages(snap),
                .dflash2 => |*d| try d.retainRestoredPages(snap),
            }
        }

        pub fn restoreSnapshot(self: *SpecDrafter, cb: gpu.CommandBuffer, snap: *const dspark.DSparkDrafter.Snapshot) void {
            switch (self.*) {
                .dspark => |*d| d.restoreSnapshot(cb, snap),
                .dflash2 => |*d| d.restoreSnapshot(cb, snap),
            }
        }

        pub fn setCommitted(self: *SpecDrafter, c: u32) void {
            switch (self.*) {
                .dspark => |*d| d.committed = c,
                .dflash2 => |*d| d.committed = c,
            }
        }

        pub fn reset(self: *SpecDrafter) void {
            switch (self.*) {
                .dspark => |*d| d.reset(),
                .dflash2 => |*d| d.reset(),
            }
        }

        pub fn configureForPrompt(self: *SpecDrafter, tokens: []const u32) void {
            switch (self.*) {
                .dspark => |*d| d.configureForPrompt(tokens),
                .dflash2 => |*d| d.configureForPrompt(tokens),
            }
        }

        pub fn absorb(self: *SpecDrafter, enc: *gpu.Encoder, taps_ref: gpu.BufferRef, start_pos: u32, rows: u32, target: dspark.TargetRefs) void {
            switch (self.*) {
                .dspark => |*d| d.absorb(enc, taps_ref, start_pos, rows, target),
                .dflash2 => |*d| d.absorb(enc, taps_ref, start_pos, rows, target),
            }
        }

        pub fn prepareAnchor(self: *SpecDrafter, anchor_tok: u32) !void {
            switch (self.*) {
                .dspark => {},
                .dflash2 => |*d| try d.prepareAnchor(anchor_tok),
            }
        }

        pub fn encodeDraftBlockWithThresh(self: *SpecDrafter, enc: *gpu.Encoder, anchor_tok: u32, anchor_pos: u32, depth: u32, target: dspark.TargetRefs, reach_thresh: f32) void {
            switch (self.*) {
                .dspark => |*d| d.encodeDraftBlockWithThresh(enc, anchor_tok, anchor_pos, depth, target, reach_thresh),
                .dflash2 => |*d| d.encodeDraftBlock(enc, anchor_tok, anchor_pos, depth, target),
            }
        }

        pub fn encodeAbsorbAndDraftWithThresh(
            self: *SpecDrafter,
            enc: *gpu.Encoder,
            taps_ref: gpu.BufferRef,
            absorb_start_pos: u32,
            absorb_rows: u32,
            anchor_tok: u32,
            anchor_pos: u32,
            depth: u32,
            target: dspark.TargetRefs,
            reach_thresh: f32,
        ) void {
            switch (self.*) {
                .dspark => |*d| d.encodeAbsorbAndDraftWithThresh(enc, taps_ref, absorb_start_pos, absorb_rows, anchor_tok, anchor_pos, depth, target, reach_thresh),
                .dflash2 => |*d| d.encodeAbsorbAndDraft(enc, taps_ref, absorb_start_pos, absorb_rows, anchor_tok, anchor_pos, depth, target),
            }
        }

        pub fn readDraftedTokensWithProbs(self: *SpecDrafter, depth: u32, out_tokens: []u32, out_probs: []f32) !usize {
            return switch (self.*) {
                .dspark => |*d| try d.readDraftedTokensWithProbs(depth, out_tokens, out_probs),
                .dflash2 => |*d| try d.readDraftedGreedy(depth, out_tokens, out_probs),
            };
        }
    };

    pub const PendingDSparkCommit = struct {
        pos0: u32,
        count: u32,
        m: u32,
    };

    pub const init = @import("inkling2_model_01.zig").init;
    pub const initEx = @import("inkling2_model_01.zig").initEx;
    pub const deinit = @import("inkling2_model_01.zig").deinit;
    pub const freeDSpark = @import("inkling2_model_01.zig").freeDSpark;
    pub const hasDSpark = @import("inkling2_model_01.zig").hasDSpark;
    pub const hasDFlash2 = @import("inkling2_model_01.zig").hasDFlash2;
    pub const dsparkStats = @import("inkling2_model_01.zig").dsparkStats;
    pub const selectM16Pipe = @import("inkling2_model_01.zig").selectM16Pipe;
    pub const selectAttnPrefillPipe = @import("inkling2_model_01.zig").selectAttnPrefillPipe;
    pub const targetRefs = @import("inkling2_model_01.zig").targetRefs;
    pub const attachDSpark = @import("inkling2_model_01.zig").attachDSpark;
    pub const allocScratch = @import("inkling2_model_01.zig").allocScratch;
    pub const allocDevScratch = @import("inkling2_model_01.zig").allocDevScratch;
    pub const allocHostScratch = @import("inkling2_model_01.zig").allocHostScratch;
    pub const freeScratch = @import("inkling2_model_01.zig").freeScratch;
    pub const allocKvCaches = @import("inkling2_model_01.zig").allocKvCaches;
    pub const prepareGlobalKvCapacity = @import("inkling2_model_01.zig").prepareGlobalKvCapacity;
    pub const ensureGlobalKvCapacity = @import("inkling2_model_01.zig").ensureGlobalKvCapacity;
    pub const savePrefixSnapshot = @import("inkling2_model_02.zig").savePrefixSnapshot;
    pub const sharedPrefixFingerprint = @import("inkling2_model_02.zig").sharedPrefixFingerprint;
    pub const sharedPrefixDiskPath = @import("inkling2_model_02.zig").sharedPrefixDiskPath;
    pub const writeSharedPrefixSnapshot = @import("inkling2_model_02.zig").writeSharedPrefixSnapshot;
    pub const writeSharedPrefixBody = @import("inkling2_model_02.zig").writeSharedPrefixBody;
    pub const readSharedPrefixSnapshot = @import("inkling2_model_02.zig").readSharedPrefixSnapshot;
    pub const restorePrefixSnapshot = @import("inkling2_model_02.zig").restorePrefixSnapshot;
    pub const reset = @import("inkling2_model_02.zig").reset;
    pub const stats = @import("inkling2_model_02.zig").stats;
    pub const encodeConvRollback = @import("inkling2_model_02.zig").encodeConvRollback;
    pub const encodePendingDSparkCommit = @import("inkling2_model_02.zig").encodePendingDSparkCommit;
    pub const flushDSpark = @import("inkling2_model_02.zig").flushDSpark;
    pub const flushPendingDSparkCommit = @import("inkling2_model_02.zig").flushPendingDSparkCommit;
    pub const prefill = @import("inkling2_model_02.zig").prefill;
    pub const decodeStep = @import("inkling2_model_02.zig").decodeStep;
    pub const forwardSpeculativeStep = @import("inkling2_model_02.zig").forwardSpeculativeStep;
    pub const buildTargetDistForVerifyRow = @import("inkling2_model_03.zig").buildTargetDistForVerifyRow;
    pub const forwardSpeculativeStepSampled = @import("inkling2_model_03.zig").forwardSpeculativeStepSampled;
    pub const argmaxNext = @import("inkling2_model_03.zig").argmaxNext;
    pub const sampleNext = @import("inkling2_model_03.zig").sampleNext;
    pub const convHistRef = @import("inkling2_model_03.zig").convHistRef;
    pub const convTraceRef = @import("inkling2_model_03.zig").convTraceRef;
    pub const dispatchCaptureTap = @import("inkling2_model_03.zig").dispatchCaptureTap;
    pub const msgWeightsRef = @import("inkling2_model_03.zig").msgWeightsRef;
    pub const dispatchCopyRows = @import("inkling2_model_03.zig").dispatchCopyRows;
    pub const dispatchRmsNorm = @import("inkling2_model_03.zig").dispatchRmsNorm;
    pub const dispatchRmsNormF16 = @import("inkling2_model_03.zig").dispatchRmsNormF16;
    pub const dispatchRmsNormF16InOut = @import("inkling2_model_03.zig").dispatchRmsNormF16InOut;
    pub const dispatchAttnRes = @import("inkling2_model_03.zig").dispatchAttnRes;
    pub const dispatchLoopNormPair = @import("inkling2_model_03.zig").dispatchLoopNormPair;
    pub const dispatchLoopCtrlDown = @import("inkling2_model_03.zig").dispatchLoopCtrlDown;
    pub const dispatchLoopCtrlApply = @import("inkling2_model_03.zig").dispatchLoopCtrlApply;
    pub const dispatchAttn = @import("inkling2_model_03.zig").dispatchAttn;
    pub const dispatchLoopNormPairF16 = @import("inkling2_model_03.zig").dispatchLoopNormPairF16;
    pub const dispatchLoopNormPairQkvF16 = @import("inkling2_model_04.zig").dispatchLoopNormPairQkvF16;
    pub const dispatchLoopNormPairQkvF32 = @import("inkling2_model_04.zig").dispatchLoopNormPairQkvF32;
    pub const dispatchLoopBlendRmsNorm = @import("inkling2_model_04.zig").dispatchLoopBlendRmsNorm;
    pub const selectLoopCtrlUpPipe = @import("inkling2_model_04.zig").selectLoopCtrlUpPipe;
    pub const loopCtrlUpSupportsF16 = @import("inkling2_model_04.zig").loopCtrlUpSupportsF16;
    pub const dispatchLoopCtrlUpBlendWmma = @import("inkling2_model_04.zig").dispatchLoopCtrlUpBlendWmma;
    pub const dispatchLoopCtrlUpBlendQkvWmma = @import("inkling2_model_04.zig").dispatchLoopCtrlUpBlendQkvWmma;
    pub const selectDense128K64Pipe = @import("inkling2_model_04.zig").selectDense128K64Pipe;
    pub const selectF16NtK64Pipe = @import("inkling2_model_04.zig").selectF16NtK64Pipe;
    pub const dispatchF16Wmma = @import("inkling2_model_04.zig").dispatchF16Wmma;
    pub const dispatchSplitKReduce = @import("inkling2_model_04.zig").dispatchSplitKReduce;
    pub const dispatchSplitKReduceF16 = @import("inkling2_model_04.zig").dispatchSplitKReduceF16;
    pub const dispatchF16WmmaSplitK = @import("inkling2_model_04.zig").dispatchF16WmmaSplitK;
    pub const dispatchLoopControlQkv = @import("inkling2_model_04.zig").dispatchLoopControlQkv;
    pub const dispatchLoopControlSingle = @import("inkling2_model_04.zig").dispatchLoopControlSingle;
    pub const dispatchFwht128 = @import("inkling2_model_04.zig").dispatchFwht128;
    pub const dispatchShortConv = @import("inkling2_model_04.zig").dispatchShortConv;
    pub const dispatchShortConvHistUpdate = @import("inkling2_model_04.zig").dispatchShortConvHistUpdate;
    pub const dispatchF32ToF16Ref = @import("inkling2_model_04.zig").dispatchF32ToF16Ref;
    pub const dispatchF32ToF16 = @import("inkling2_model_04.zig").dispatchF32ToF16;
    pub const dispatchF16Proj = @import("inkling2_model_04.zig").dispatchF16Proj;
    pub const dispatchArgmax = @import("inkling2_model_04.zig").dispatchArgmax;
    pub const dispatchDenseSingleF16 = @import("inkling2_model_05.zig").dispatchDenseSingleF16;
    pub const dispatchDenseSingle = @import("inkling2_model_05.zig").dispatchDenseSingle;
    pub const dispatchAttnProjections = @import("inkling2_model_06.zig").dispatchAttnProjections;

    pub const ForwardOpts = struct {
        need_logits: bool = false,
        capture_taps: bool = false,
        absorb_taps: bool = false,
        trace_conv: bool = false,
        all_logits: bool = false,
        softcap_all_logits: bool = false,
    };

    pub const forwardChunk = @import("inkling2_model_06.zig").forwardChunk;
    pub const forwardChunkOpts = @import("inkling2_model_07.zig").forwardChunkOpts;
    pub const chunkMoeBucketGemv = @import("inkling2_model_08.zig").chunkMoeBucketGemv;
    pub const chunkMoeBucketedWmma = @import("inkling2_model_08.zig").chunkMoeBucketedWmma;
};

test "inkling2 helper spirv modules validate" {
    const a = std.testing.allocator;
    const k1 = try buildCopyRowsF32(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildZeroU32(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildSituF32(a);
    defer a.free(k3);
    try spv.validateModule(k3);
}

test "inkling2 48-visit schedule invariants" {
    var global_visits: usize = 0;
    var gated_visits: usize = 0;
    for (0..NUM_VISITS) |vi| {
        const v = visitSchedule(vi);
        try std.testing.expectEqual(vi, v.cache_slot);
        try std.testing.expect(v.layer < NUM_LAYERS);
        if (v.is_global) global_visits += 1;
        if (v.gated) gated_visits += 1;

        if (vi < 6) {
            try std.testing.expectEqual(vi, v.layer);
            try std.testing.expectEqual(@as(u8, 0), v.pass);
            try std.testing.expect(!v.gated);
        } else if (vi < 18) {
            try std.testing.expectEqual(vi, v.layer);
            try std.testing.expectEqual(@as(u8, 1), v.pass);
            try std.testing.expect(!v.gated);
        } else if (vi < 30) {
            try std.testing.expectEqual(6 + (vi - 18), v.layer);
            try std.testing.expectEqual(@as(u8, 2), v.pass);
            try std.testing.expect(v.gated);
        } else if (vi < 42) {
            try std.testing.expectEqual(6 + (vi - 30), v.layer);
            try std.testing.expectEqual(@as(u8, 3), v.pass);
            try std.testing.expect(v.gated);
        } else {
            try std.testing.expectEqual(18 + (vi - 42), v.layer);
            try std.testing.expectEqual(@as(u8, 0), v.pass);
            try std.testing.expect(!v.gated);
        }
    }

    try std.testing.expectEqual(@as(usize, 8), global_visits);
    try std.testing.expectEqual(@as(usize, 24), gated_visits);
    try std.testing.expectEqual(@as(u32, 0), visitSchedule(0).blocks_in);
    try std.testing.expectEqual(@as(u32, 1), visitSchedule(0).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 1), visitSchedule(6).blocks_in);
    try std.testing.expectEqual(@as(u32, 2), visitSchedule(6).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 2), visitSchedule(24).blocks_in);
    try std.testing.expectEqual(@as(u32, 3), visitSchedule(24).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 3), visitSchedule(42).blocks_in);
    try std.testing.expectEqual(@as(u32, 4), visitSchedule(42).mlp_sources_blocks);
    try std.testing.expectEqual(@as(u32, 4), visitSchedule(47).blocks_in);
    try std.testing.expectEqual(@as(u32, 4), visitSchedule(47).mlp_sources_blocks);
}

test "inkling2 pack specs and streaming vktf cache round-trip" {
    const a = std.testing.allocator;
    const specs = buildPackSpecs(DEFAULT_VOCAB, false);
    try std.testing.expectEqual(PACKED_ENTRY_COUNT, specs.len);
    try std.testing.expectEqualStrings("token_embd", specs[0].name());
    try std.testing.expectEqualStrings("output", specs[1].name());
    try std.testing.expectEqualStrings("blk.0.qgrs", specs[2].name());
    try std.testing.expectEqualStrings("blk.23.down_exps", specs[PACKED_ENTRY_COUNT - 1].name());
    try std.testing.expectEqual(gguf.FORMAT_QK4_128, specs[PACKED_ENTRY_COUNT - 1].format);

    const q3_specs = buildPackSpecs(DEFAULT_VOCAB, true);
    try std.testing.expectEqual(PACKED_ENTRY_COUNT, q3_specs.len);
    try std.testing.expectEqual(pack_cache.FORMAT_QK4_256, q3_specs[0].format);
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, q3_specs[1].format);
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, q3_specs[2].format);
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, q3_specs[PACKED_ENTRY_COUNT - 1].format);
    try std.testing.expectEqual(@as(usize, 1_032_192), KV_SPLIT_BYTE_OFF_QK3);

    const fp1 = computeFingerprint("model_a.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB);
    const fp2 = computeFingerprint("model_a.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB);
    const fp3 = computeFingerprint("model_b.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB);
    const fp_q3 = computeFingerprintFor("model_a.gguf", 17_480_000_000, DEFAULT_VOCAB, DEFAULT_UNPADDED_VOCAB, true);
    try std.testing.expectEqual(fp1, fp2);
    try std.testing.expect(fp1 != fp3);
    try std.testing.expect(fp1 != fp_q3);

    const mini_specs = [_]PackSpec{
        PackSpec.init("blk.0.qgrs", .layer_qgrs, 0, 2, 256, pack_cache.FORMAT_QK4_256, gguf.qk4_256ByteSize(2, 256)),
        PackSpec.init("blk.0.down_exps", .layer_down_exps, 0, 3, 128, gguf.FORMAT_QK4_128, gguf.qk4_128ByteSize(3, 128)),
        PackSpec.init("blk.0.o", .layer_o, 0, 2, 128, gguf.FORMAT_QK3_128, gguf.qk3_128ByteSize(2, 128)),
    };
    const path = "/tmp/vktf_inkling2_stream_test.vktf";
    defer removeFilePath(a, path);

    var d0: [2 * kpack.QK4_TILE_BYTES]u8 = undefined;
    for (&d0, 0..) |*b, i| b.* = @truncate(i * 11 + 7);
    var d1: [3 * gguf.QK4_128_TILE_BYTES]u8 = undefined;
    for (&d1, 0..) |*b, i| b.* = @truncate(i * 17 + 3);
    var d2: [2 * gguf.QK3_128_TILE_BYTES]u8 = undefined;
    for (&d2, 0..) |*b, i| b.* = @truncate(i * 23 + 5);

    var cw = try CacheStreamWriter.begin(a, path, fp1, &mini_specs);
    errdefer cw.abort();
    try cw.writeTensor(&d0);
    try cw.writeTensor(&d1);
    try cw.writeTensor(&d2);
    try cw.finish();

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);
    const parsed = try pack_cache.validateMapped(mapped, fp1);
    try std.testing.expectEqual(@as(u32, 3), parsed.hdr.num_entries);
    try std.testing.expectEqualStrings("blk.0.qgrs", parsed.entries[0].nameSlice());
    try std.testing.expectEqual(pack_cache.FORMAT_QK4_256, parsed.entries[0].format);
    try std.testing.expectEqualStrings("blk.0.down_exps", parsed.entries[1].nameSlice());
    try std.testing.expectEqual(gguf.FORMAT_QK4_128, parsed.entries[1].format);
    try std.testing.expectEqualStrings("blk.0.o", parsed.entries[2].nameSlice());
    try std.testing.expectEqual(gguf.FORMAT_QK3_128, parsed.entries[2].format);

    const base: usize = @intCast(parsed.hdr.data_offset);
    try std.testing.expectEqualSlices(u8, &d0, mapped[base + @as(usize, @intCast(parsed.entries[0].data_off)) ..][0..d0.len]);
    try std.testing.expectEqualSlices(u8, &d1, mapped[base + @as(usize, @intCast(parsed.entries[1].data_off)) ..][0..d1.len]);
    try std.testing.expectEqualSlices(u8, &d2, mapped[base + @as(usize, @intCast(parsed.entries[2].data_off)) ..][0..d2.len]);
}

test "inkling2 dspark adaptive pruning and threshold parsing" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), DEFAULT_DSPARK_THRESH, 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold(null), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold(""), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold("not_a_float"), 1e-6);
    try std.testing.expectApproxEqAbs(DEFAULT_DSPARK_THRESH, parseDsparkThreshold("nan"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), parseDsparkThreshold("0.0"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.22), parseDsparkThreshold(" 0.22\n"), 1e-6);

    const hi = [_]f32{ 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    try std.testing.expectEqual(@as(usize, 7), computePrunedDraftCount(&hi, DEFAULT_DSPARK_THRESH));

    const lo0 = [_]f32{ 0.50, 0.99, 0.99, 0.99 };
    try std.testing.expectEqual(@as(usize, 0), computePrunedDraftCount(&lo0, DEFAULT_DSPARK_THRESH));
    try std.testing.expectEqual(@as(usize, 4), computePrunedDraftCount(&lo0, 0.0));

    const mid = [_]f32{ 0.8, 0.7, 0.4, 0.95 };
    try std.testing.expectEqual(@as(usize, 2), computePrunedDraftCount(&mid, DEFAULT_DSPARK_THRESH));

    const empty: []const f32 = &.{};
    try std.testing.expectEqual(@as(usize, 0), computePrunedDraftCount(empty, DEFAULT_DSPARK_THRESH));

    const with_nan = [_]f32{ 0.9, std.math.nan(f32), 0.9 };
    try std.testing.expectEqual(@as(usize, 1), computePrunedDraftCount(&with_nan, DEFAULT_DSPARK_THRESH));
}
