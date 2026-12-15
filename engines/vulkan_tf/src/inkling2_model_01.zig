//! Inkling2Model's functions, part 1 of 8: init to ensureGlobalKvCapacity.
const gpu = @import("gpu.zig");
const paged_kv = @import("paged_kv.zig");
const os = @import("os.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const dflash2_ink2 = @import("dflash2_ink2.zig");
const allocation = @import("inkling2_alloc.zig");
const kv_growth = @import("inkling2_kv_growth.zig");
const Buffer = gpu.Buffer;
const Pipeline = gpu.Pipeline;
const ATTN_MAX_SPLITS = @import("inkling2.zig").ATTN_MAX_SPLITS;
const ATTN_SPLIT_MAX_ROWS = @import("inkling2.zig").ATTN_SPLIT_MAX_ROWS;
const CONV_VISIT_STRIDE = @import("inkling2.zig").CONV_VISIT_STRIDE;
const DYN_CONV_DIM = @import("inkling2.zig").DYN_CONV_DIM;
const DispatchConfig = @import("inkling2.zig").DispatchConfig;
const DispatchEnv = @import("inkling2.zig").DispatchEnv;
const FFN_INTERMEDIATE = @import("inkling2.zig").FFN_INTERMEDIATE;
const GATE_RANK = @import("inkling2.zig").GATE_RANK;
const HEAD_DIM = @import("inkling2.zig").HEAD_DIM;
const HIDDEN_SIZE = @import("inkling2.zig").HIDDEN_SIZE;
const INITIAL_GLOBAL_RING = @import("inkling2.zig").INITIAL_GLOBAL_RING;
const Inkling2Model = @import("inkling2.zig").Inkling2Model;
const Inkling2Weights = @import("inkling2.zig").Inkling2Weights;
const KV_DIM = @import("inkling2.zig").KV_DIM;
const NUM_EXPERTS = @import("inkling2.zig").NUM_EXPERTS;
const NUM_HEADS = @import("inkling2.zig").NUM_HEADS;
const NUM_KV_HEADS = @import("inkling2.zig").NUM_KV_HEADS;
const NUM_VISITS = @import("inkling2.zig").NUM_VISITS;
const Pipelines = @import("inkling2.zig").Pipelines;
const QGRS_STRIDE = @import("inkling2.zig").QGRS_STRIDE;
const Q_DIM = @import("inkling2.zig").Q_DIM;
const REL_DIM = @import("inkling2.zig").REL_DIM;
const SPLITK_BUF_BYTES = @import("inkling2.zig").SPLITK_BUF_BYTES;
const SWA_WINDOW = @import("inkling2.zig").SWA_WINDOW;
const Stats = @import("inkling2.zig").Stats;
const TOP_K = @import("inkling2.zig").TOP_K;
const TOTAL_TILES_BUF_BYTES = @import("inkling2.zig").TOTAL_TILES_BUF_BYTES;
const align256 = @import("inkling2.zig").align256;
const prefillChunkRows = @import("inkling2.zig").prefillChunkRows;
const std = @import("inkling2.zig").std;
const visitSchedule = @import("inkling2.zig").visitSchedule;
const reset = Inkling2Model.reset;
const stats = Inkling2Model.stats;

pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, max_context: u32, use_wmma: bool) !Inkling2Model {
    return initEx(a, ctx, gguf_path, max_context, use_wmma, false);
}

pub fn initEx(a: std.mem.Allocator, ctx: *gpu.Context, gguf_path: []const u8, max_context: u32, use_wmma: bool, use_tfq3: bool) !Inkling2Model {
    const chunk_rows = try prefillChunkRows(os.getEnv("VULKAN_TF_INK2_PREFILL_CHUNK"));
    const gguf_owned = try a.dupe(u8, gguf_path);
    errdefer a.free(gguf_owned);

    var cache_path_opt: ?[]u8 = null;
    defer if (cache_path_opt) |cp| a.free(cp);
    if (os.getCacheDir(a)) |cdir| {
        defer a.free(cdir);
        var fname_buf: [96]u8 = undefined;
        if (std.fmt.bufPrint(&fname_buf, "pipelines_{x:0>4}_{x:0>4}_{x}.vkcache", .{
            ctx.caps.vendor_id,
            ctx.caps.device_id,
            ctx.caps.driver_version,
        })) |fname| {
            if (std.fs.path.join(a, &.{ cdir, fname })) |cp| {
                cache_path_opt = cp;
                ctx.loadPipelineCacheFile(cp);
            } else |_| {}
        } else |_| {}
    } else |_| {}

    const do_profile = if (os.getEnv("VULKAN_TF_INK2_PROFILE")) |v| (v.len > 0 and v[0] == '1') else false;
    if (do_profile) ctx.capture_isa = true;
    var p = try Pipelines.compile(a, ctx, use_wmma, use_tfq3);
    errdefer p.deinit();
    if (do_profile) {
        const prof_pipes = [_]?Pipeline{
            p.attn_res,
            p.loop_messages,
            p.loop_norm_pair,
            p.loop_norm_pair_qkv_f32,
            p.loop_norm_pair_f16,
            p.loop_norm_pair_qkv_f16,
            p.loop_ctrl_down,
            p.loop_ctrl_apply,
            p.loop_blend_rms_norm,
            p.loop_ctrl_up_blend_wmma,
            p.loop_ctrl_up_blend_wmma_k64_v4,
            p.loop_ctrl_up_blend_qkv_k64_v4,
            p.short_conv,
            p.short_conv_prefill,
            p.short_conv_attn_partial,
            p.short_conv_attn_partial_prefill,
            p.short_conv_mlp_partial,
            p.short_conv_mlp_partial_prefill,
            p.short_conv_hist_update,
            p.attn_prep,
            p.attn_prep_prefill,
            p.attn,
            p.attn_decode,
            p.attn_decode_reduce,
            p.attn_prefill_wmma,
            p.attn_prefill_wmma_v4,
            p.attn_prefill_wmma_bn64,
            p.attn_prefill_wmma_bm64,
            p.router_logits,
            p.router_topk,
            p.fwht128,
            p.gemv_qk3,
            p.gemm_wmma_qk3,
            p.moe_gu_situ_qk3,
            p.moe_down_combine_qk3,
            p.moe_wmma_gu_qk3,
            p.moe_wmma_down_qk3,
            p.moe_gu_situ,
            p.moe_down_combine,
            p.moe_bucket_par_hist,
            p.moe_bucket_par_prefix,
            p.moe_bucket_par_scatter,
            p.moe_bucket_par_scatter_meta,
            p.moe_bucket_gemv_gu_situ,
            p.moe_bucket_gemv_gu_situ_m4,
            p.moe_bucket_gemv_gu_situ_f16_m4,
            p.moe_bucket_gemv_down,
            p.moe_bucket_gemv_down_f16_m4,
            p.moe_bucket_gemv_down_f16_in_m4,
            p.moe_bucket_gemv_down_atomic,
            p.gemv_qk4,
            p.gemv_qk4_row2,
            p.rms_norm_wave,
            p.rms_norm_f16_inout,
            p.gemm_qk4_m8_burst,
            p.gemm_wmma_qk4_m16,
            p.gemm_wmma_qk4_m16_v4,
            p.gemm_wmma_64x64_qk4_256,
            p.gemm_wmma_128x64_qk4_256,
            p.gemm_wmma_128x64_qk4_256_k64,
            p.gemm_wmma_128x64_qk4_256_k64_v4,
            p.gemm_wmma_128x128_qk4_256_k32_v4,
            p.gemm_wmma_64x64_qk4_128,
            p.gemm_wmma_64x64_f16_nt,
            p.gemm_wmma_64x64_f16_nt_k64,
            p.gemm_wmma_64x64_f16_nt_k64_v4,
            p.moe_wmma_gu,
            p.moe_wmma_32x64_gu,
            p.moe_wmma_64x64_gu,
            p.moe_wmma_64x64_gu_situ_f16,
            p.moe_wmma_64x64_gu_situ_f16_k64,
            p.moe_wmma_64x64_gu_situ_f16_k64_v4,
            p.moe_wmma_128x64_gu,
            p.moe_wmma_128x64_gu_situ_f16,
            p.moe_wmma_128x64_gu_situ_f16_k32_v4,
            p.moe_wmma_128x128_gu_situ_f16_k32_v4,
            p.moe_wmma_down,
            p.moe_wmma_32x64_down,
            p.moe_wmma_64x64_down,
            p.moe_wmma_64x128_down,
            p.moe_wmma_64x128_down_f16,
            p.moe_wmma_64x128_down_f16_k64,
            p.moe_wmma_64x128_down_f16_k64_v4,
            p.moe_wmma_64x128_down_atomic,
            p.moe_wmma_128x64_down,
            p.moe_wmma_128x128_down_f16_k32_v4,
            p.moe_wmma_128x256_down_f16_k32_v4,
            p.moe_unbucket_combine_f16,
        };
        for (prof_pipes) |pp_opt| {
            const pp = pp_opt orelse continue;
            if (ctx.dumpPipelineIsa(pp, a)) |txt| {
                defer a.free(txt);
                var lines_it = std.mem.splitScalar(u8, txt, '\n');
                var shown: usize = 0;
                while (lines_it.next()) |ln| {
                    if (std.mem.startsWith(u8, ln, "=== Pipeline") or
                        std.mem.indexOf(u8, ln, "numUsedVgprs") != null or
                        std.mem.indexOf(u8, ln, "ldsUsageSizeInBytes") != null or
                        std.mem.indexOf(u8, ln, "scratchMemUsageInBytes") != null)
                    {
                        os.writeStderr(ln);
                        os.writeStderr("\n");
                        shown += 1;
                        if (shown >= 4) break;
                    }
                }
            }
        }
    }
    if (cache_path_opt) |cp| {
        if (!do_profile) ctx.savePipelineCacheFile(cp);
    }

    const eff_ctx: u32 = if (max_context == 0) 8192 else max_context;
    const paged = if (os.getEnv("VULKAN_TF_INK2_PAGED_KV")) |setting| std.mem.eql(u8, setting, "1") else false;
    var w = try Inkling2Weights.load(a, ctx, gguf_path, use_tfq3, .{
        .context = eff_ctx,
        .chunk_rows = chunk_rows,
        .initial_global_ring = @min(eff_ctx, INITIAL_GLOBAL_RING),
        .buckets = p.moe_bucket_build != null or p.moe_bucket_build_tiled != null,
        .splitk = p.splitk_reduce != null,
        .paged = paged,
    });
    errdefer w.deinit();
    const local_ring: u32 = @min(eff_ctx, SWA_WINDOW + chunk_rows);
    const global_ring: u32 = @min(eff_ctx, INITIAL_GLOBAL_RING);
    const has_wmma = use_wmma and (p.gemm_wmma_qk4 != null or p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null or p.gemm_wmma_64x64_qk4_256 != null or p.gemm_wmma_128x64_qk4_256 != null or p.gemm_wmma_128x64_qk4_256_k64 != null or p.gemm_wmma_128x64_qk4_256_k64_v4 != null or p.gemm_wmma_qk3 != null or p.moe_bucket_build != null or p.gemm_wmma_f16_nt != null or p.attn_prefill_wmma != null or p.attn_prefill_wmma_v4 != null or p.attn_prefill_wmma_bn64 != null or p.attn_prefill_wmma_bm64 != null);

    const dispatch_env = DispatchEnv.capture();
    var m = Inkling2Model{
        .a = a,
        .ctx = ctx,
        .w = w,
        .p = p,
        .max_context = eff_ctx,
        .prefill_chunk_rows = chunk_rows,
        .local_ring = local_ring,
        .global_ring = global_ring,
        .use_wmma = has_wmma,
        .use_tfq3 = use_tfq3,
        .cur_cfg = DispatchConfig.resolve(dispatch_env, p.flags(), 1, 0),
        .dispatch_env = dispatch_env,
        .gguf_path = gguf_owned,
    };
    errdefer m.freeScratch();

    const plan = allocation.Scratch.init(chunk_rows, m.w.vocab_size, m.w.unpadded_vocab, m.p.moe_bucket_build != null or m.p.moe_bucket_build_tiled != null, m.p.splitk_reduce != null);
    m.x_f16_stride = plan.x_f16_stride;
    inline for (@typeInfo(allocation.Scratch).@"struct".field_names) |name| {
        if (comptime @FieldType(allocation.Scratch, name) == allocation.Entry) {
            const entry = @field(plan, name);
            if (comptime std.mem.eql(u8, name, "host_logits")) {
                m.host_logits = try a.alloc(f32, entry.bytes / 4);
            } else if (entry.bytes > 0) {
                @field(m, name) = switch (entry.kind) {
                    .host => try m.allocHostScratch(entry.bytes),
                    .device => try m.allocDevScratch(entry.bytes),
                    .automatic => try m.allocScratch(entry.bytes),
                    .cpu => unreachable,
                };
            }
        }
    }
    if (paged) {
        const pool = try paged_kv.Pool.create(a, ctx, 16, NUM_KV_HEADS, HEAD_DIM * 2, eff_ctx);
        m.global_pages = pool;
        m.global_ring = pool.ring();
    }
    try m.allocKvCaches();
    m.reset();
    return m;
}

pub fn deinit(self: *Inkling2Model) void {
    self.ctx.waitIdle() catch {};
    self.freeDSpark();
    self.freeScratch();
    self.p.deinit();
    self.w.deinit();
    if (self.gguf_path.len > 0) {
        self.a.free(self.gguf_path);
        self.gguf_path = &.{};
    }
}

pub fn freeDSpark(self: *Inkling2Model) void {
    self.pending_dspark_commit = null;
    self.dspark_prof_steps = 0;
    if (self.dspark_drafter) |*ds| {
        ds.deinit();
        self.dspark_drafter = null;
    }
    if (self.capture_tap_pipe) |x| {
        self.ctx.destroyPipeline(x);
        self.capture_tap_pipe = null;
    }
    if (self.conv_rollback_pipe) |x| {
        self.ctx.destroyPipeline(x);
        self.conv_rollback_pipe = null;
    }
    if (self.taps_buf) |b| {
        self.ctx.freeBuffer(b);
        self.taps_buf = null;
    }
    if (self.conv_hist_backup) |b| {
        self.ctx.freeBuffer(b);
        self.conv_hist_backup = null;
    }
    if (self.conv_trace_buf) |b| {
        self.ctx.freeBuffer(b);
        self.conv_trace_buf = null;
    }
    if (self.verify_logits_buf) |b| {
        self.ctx.freeBuffer(b);
        self.verify_logits_buf = null;
    }
}

pub fn hasDSpark(self: *const Inkling2Model) bool {
    return self.dspark_drafter != null;
}

pub fn hasDFlash2(self: *const Inkling2Model) bool {
    if (self.dspark_drafter) |*ds| return ds.isDflash2();
    return false;
}

pub fn dsparkStats(self: *const Inkling2Model) ?dspark.Stats {
    if (self.dspark_drafter) |*ds| return ds.stats();
    return null;
}

pub fn selectM16Pipe(self: *const Inkling2Model) ?Pipeline {
    if (self.cur_cfg.use_lds_v4 and self.p.gemm_wmma_qk4_m16_v4 != null)
        return self.p.gemm_wmma_qk4_m16_v4;
    return self.p.gemm_wmma_qk4_m16;
}

pub fn selectAttnPrefillPipe(self: *const Inkling2Model) ?Pipeline {
    if (self.cur_cfg.use_attn_bm64 and self.p.attn_prefill_wmma_bm64 != null)
        return self.p.attn_prefill_wmma_bm64;
    if (self.cur_cfg.use_attn_bn64 and self.p.attn_prefill_wmma_bn64 != null)
        return self.p.attn_prefill_wmma_bn64;
    if (self.cur_cfg.use_lds_v4 and self.p.attn_prefill_wmma_v4 != null)
        return self.p.attn_prefill_wmma_v4;
    return self.p.attn_prefill_wmma;
}

pub fn targetRefs(self: *const Inkling2Model) dspark.TargetRefs {
    return .{
        .token_embd = self.w.token_embd,
        .embed_norm = self.w.token_embd_norm,
        .lm_head_qk4 = self.w.output,
        .unpadded_vocab = self.w.unpadded_vocab,
        .use_wmma = self.use_wmma,
        .embed_norm_pipe = self.p.embed_norm,
        .f32_to_f16 = self.p.f32_to_f16,
        .gemv_qk4 = self.p.gemv_qk4.?,
        .gemm_qk4_m8_burst = self.p.gemm_qk4_m8_burst,
        .gemm_wmma_qk4_m16 = self.selectM16Pipe(),
        .gemm_wmma_qk4 = self.p.gemm_wmma_64x64_qk4_256 orelse self.p.gemm_wmma_qk4,
        .split_k_reduce = self.p.splitk_reduce,
    };
}

pub fn attachDSpark(self: *Inkling2Model, mtp_path: []const u8) !void {
    if (self.use_tfq3) return error.UnsupportedFormat;
    if (self.dspark_drafter != null) self.freeDSpark();
    errdefer self.freeDSpark();

    self.capture_tap_pipe = try Pipelines.create(self.a, self.ctx, try kdsp.buildDsparkCaptureTap(self.a), "dspark_capture_tap", false);
    self.conv_rollback_pipe = try Pipelines.create(self.a, self.ctx, try kdsp.buildDsparkConvRollback(self.a), "dspark_conv_rollback", false);
    self.taps_buf = try self.ctx.allocDeviceBuffer(@as(usize, self.prefill_chunk_rows) * 4 * @as(usize, HIDDEN_SIZE) * 4);
    self.conv_hist_backup = try self.ctx.allocDeviceBuffer(NUM_VISITS * CONV_VISIT_STRIDE);
    self.conv_trace_buf = try self.ctx.allocDeviceBuffer(NUM_VISITS * @as(usize, kdsp.BLOCK_ROWS) * @as(usize, kdsp.CONV_VISIT_SITE_COLS) * 4);
    self.verify_logits_buf = try self.ctx.allocBuffer(@as(usize, kdsp.BLOCK_ROWS) * @as(usize, self.w.vocab_size) * 4);
    if (dflash2_ink2.isDflash2Path(self.a, mtp_path)) {
        self.dspark_drafter = .{ .dflash2 = try dflash2_ink2.DFlash2Drafter.init(self.a, self.ctx, mtp_path, self.w.output, self.max_context, self.use_wmma) };
    } else {
        self.dspark_drafter = .{ .dspark = try dspark.DSparkDrafter.init(self.a, self.ctx, mtp_path, self.gguf_path, self.max_context, self.use_wmma) };
    }
}

pub fn allocScratch(self: *Inkling2Model, len: usize) !Buffer {
    const b = try self.ctx.allocBuffer(@max(len, 64));
    errdefer self.ctx.freeBuffer(b);
    try self.scratch_bufs.append(self.a, b);
    return b;
}

pub fn allocDevScratch(self: *Inkling2Model, len: usize) !Buffer {
    const b = try self.ctx.allocDeviceBuffer(@max(len, 64));
    errdefer self.ctx.freeBuffer(b);
    try self.scratch_bufs.append(self.a, b);
    return b;
}

pub fn allocHostScratch(self: *Inkling2Model, len: usize) !Buffer {
    const b = try self.ctx.allocHostBuffer(@max(len, 64));
    errdefer self.ctx.freeBuffer(b);
    try self.scratch_bufs.append(self.a, b);
    return b;
}

pub fn freeScratch(self: *Inkling2Model) void {
    if (self.host_logits.len > 0) {
        self.a.free(self.host_logits);
        self.host_logits = &.{};
    }
    for (self.global_kv_bufs.items) |b| self.ctx.freeBuffer(b);
    self.global_kv_bufs.deinit(self.a);
    if (self.global_pages) |pool| pool.destroy();
    for (self.scratch_bufs.items) |b| self.ctx.freeBuffer(b);
    self.scratch_bufs.deinit(self.a);
}

pub fn allocKvCaches(self: *Inkling2Model) !void {
    const max_alloc: usize = if (self.ctx.caps.max_alloc_bytes > 0)
        @intCast(@min(self.ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
    else
        1024 * 1024 * 1024;
    const max_slab = @max(@as(usize, 64 * 1024 * 1024), max_alloc & ~@as(usize, 4095));

    const local_kv_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * @as(usize, self.local_ring) * @as(usize, HEAD_DIM) * 2);
    const global_kv_bytes: usize = align256(@as(usize, NUM_KV_HEADS) * @as(usize, self.global_ring) * @as(usize, HEAD_DIM) * 2);

    var local_ids: [NUM_VISITS]usize = undefined;
    var n_local: usize = 0;
    var n_global: usize = 0;
    for (0..NUM_VISITS) |vi| {
        const v = visitSchedule(vi);
        if (v.is_global) {
            const kv = if (self.global_pages) |pool|
                pool.buffers[n_global * 2 ..][0..2].*
            else blk: {
                try self.global_kv_bufs.ensureUnusedCapacity(self.a, 2);
                const k = try self.ctx.allocDeviceBuffer(global_kv_bytes);
                errdefer self.ctx.freeBuffer(k);
                const v_buf = try self.ctx.allocDeviceBuffer(global_kv_bytes);
                self.global_kv_bufs.appendAssumeCapacity(k);
                self.global_kv_bufs.appendAssumeCapacity(v_buf);
                break :blk [2]Buffer{ k, v_buf };
            };
            const k_buf, const v_buf = kv;
            self.visit_k_buf[vi] = k_buf;
            self.visit_k_off[vi] = 0;
            self.visit_v_buf[vi] = v_buf;
            self.visit_v_off[vi] = 0;
            self.visit_k_cache[vi] = k_buf.view(0);
            self.visit_v_cache[vi] = v_buf.view(0);
            n_global += 1;
        } else {
            local_ids[n_local] = vi;
            n_local += 1;
        }
    }

    var idx: usize = 0;
    while (idx < n_local) {
        var slab_len: usize = 0;
        var end_idx = idx;
        while (end_idx < n_local) : (end_idx += 1) {
            const pair_bytes = local_kv_bytes * 2;
            if (end_idx > idx and slab_len + pair_bytes > max_slab) break;
            slab_len += pair_bytes;
        }
        const slab = try self.allocDevScratch(slab_len);
        var off: usize = 0;
        for (idx..end_idx) |li| {
            const vi = local_ids[li];
            self.visit_k_buf[vi] = slab;
            self.visit_k_off[vi] = off;
            self.visit_k_cache[vi] = slab.view(off);
            off += local_kv_bytes;
            self.visit_v_buf[vi] = slab;
            self.visit_v_off[vi] = off;
            self.visit_v_cache[vi] = slab.view(off);
            off += local_kv_bytes;
        }
        idx = end_idx;
    }
}

pub fn prepareGlobalKvCapacity(self: *Inkling2Model, need_pos: u32) !void {
    try self.flushPendingDSparkCommit();
    try self.ensureGlobalKvCapacity(need_pos);
}

pub fn ensureGlobalKvCapacity(self: *Inkling2Model, need_pos: u32) !void {
    if (need_pos > self.max_context) return error.ContextLengthExceeded;
    if (self.dspark_drafter) |*ds| {
        try ds.ensureCapacity(need_pos);
    }
    if (self.global_pages) |pool| return pool.prepareWrite(self.pos, need_pos);
    if (need_pos <= self.global_ring) return;

    return kv_growth.grow(self, need_pos, @import("inkling2.zig"));
}
