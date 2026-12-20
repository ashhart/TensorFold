//! Qwen4 Flash Next startup accounting from the loaded engine and its selected pool layout.
const std = @import("std");
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const shape = @import("cuda_shape.zig").qwen4_moe;
const sizes = @import("cuda_seq_bytes.zig").NS(shape);
const wt = @import("cuda_prompt_wt.zig").NS(shape);
const Q4 = wt.Q4;
const Mode = @import("cuda_config.zig").NS(shape).Mode;

pub const Scratch = struct {
    device: usize = 0,
    pinned: usize = 0,

    pub fn measure(engine: anytype) !Scratch {
        const s = if (engine.batch_s) |*scratch| scratch else return .{};
        var bytes: usize = 0;
        for (s.bufs.items) |b| bytes = try std.math.add(usize, bytes, b.len);
        return .{ .device = bytes, .pinned = if (s.host) |host| host.bytes.len else 0 };
    }
};

const PoolState = struct {
    pieces: u32 = 0,
    target: u64 = 0,
    payload: u64 = 0,
    reservation: u64 = 0,
    padding: u64 = 0,

    fn of(layout: ?kv.Layout) PoolState {
        const l = layout orelse return .{};
        if (l.statePages() == 0) return .{};
        const payload = if (l.pieces) |pieces| pieces.bytes else l.run_bytes;
        const reservation = l.statePages() * l.pageBytes();
        return .{
            .pieces = if (l.pieces) |pieces| pieces.n else 0,
            .target = sizes.fixedTargetStatePageRunBytes(.full),
            .payload = payload,
            .reservation = reservation,
            .padding = reservation - payload,
        };
    }
};

/// The loader groups TFQ3, TFQ4 and TFQ5 under one mode. Report only which routed-expert tables loaded.
fn loadedExpertTables(mode: Mode, layers: anytype) []const u8 {
    var native_layers: usize = 0;
    var int4_layers: usize = 0;
    var mask: u8 = 0;
    for (layers) |*layer| if (layer.native_experts) |*ne| {
        native_layers += 1;
        if (ne.int4 != null) int4_layers += 1;
        if (ne.tfq3_tables != null) mask |= 1;
        if (ne.tfq4_tables != null) mask |= 2;
        if (ne.tfq5 != null) mask |= 4;
    };
    if (int4_layers > 0) return if (int4_layers == native_layers and mask == 0) "gptq_int4" else "gptq_int4_mixed";
    if (mode != .tfq3) return @tagName(mode);
    return switch (mask) {
        0 => "tfq",
        1 => "tfq3",
        2 => "tfq4",
        4 => "tfq5",
        else => "tfq_mixed",
    };
}

const ProjectionCounts = struct {
    qmmf_fp4: usize = 0,
    split_nvfp4_projections: usize = 0,
    split_nvfp4_parts: usize = 0,
    qmmf_fp8: usize = 0,
    qmmf_mxfp8: usize = 0,
    qmmf_fp8g: usize = 0,
    qmmf_bf16: usize = 0,
    affine8_g32: usize = 0,
    unclassified: usize = 0,

    fn add(self: *ProjectionCounts, projection: Q4) void {
        if (projection.n == 0) return;
        if (projection.isSplitParts()) {
            self.split_nvfp4_projections += 1;
            self.split_nvfp4_parts += projection.parts_len;
        } else if (projection.native) |w| {
            switch (w.mode) {
                .fp4 => self.qmmf_fp4 += 1,
                .fp8 => self.qmmf_fp8 += 1,
                .mxfp8 => self.qmmf_mxfp8 += 1,
                .fp8g => self.qmmf_fp8g += 1,
                .bf16 => self.qmmf_bf16 += 1,
            }
        } else if (projection.affine8 != null) {
            self.affine8_g32 += 1;
        } else {
            self.unclassified += 1;
        }
    }

    fn addHc(self: *ProjectionCounts, h: anytype) void {
        self.add(h.down);
        self.add(h.up);
    }

    fn addLayer(self: *ProjectionCounts, layer: anytype) void {
        self.addHc(layer.attn_hc);
        self.addHc(layer.mlp_hc);
        self.add(layer.proj);
        self.add(layer.out);
        self.add(layer.key);
        self.add(layer.val);
        if (layer.native_experts) |*native| for (&native.shared) |projection| self.add(projection);
    }
};

fn projections(own: anytype) ProjectionCounts {
    var result: ProjectionCounts = .{};
    result.addHc(own.engine.mixer);
    result.add(own.engine.head_q);
    for (own.engine.layers[0..own.engine.n_layers]) |layer| result.addLayer(layer);
    if (own.head) |head| {
        result.add(head.fc_e);
        result.add(head.fc_h);
        result.addLayer(head.layer);
        result.addHc(head.mixer);
        result.add(head.draft);
    }
    return result;
}

fn bufferBytes(scratch: anytype, ptr: u64) usize {
    if (ptr == 0) return 0;
    for (scratch.bufs.items) |buffer| if (buffer.ptr == ptr) return buffer.len;
    return 0;
}

fn sumBufferBytes(scratch: anytype, ptrs: []const u64) usize {
    var bytes: usize = 0;
    for (ptrs) |ptr| bytes += bufferBytes(scratch, ptr);
    return bytes;
}

const ScratchComponents = struct {
    gdn_projection_bytes: usize = 0,
    gdn_input_bytes: usize = 0,
    gdn_update_intermediate_bytes: usize = 0,
    activation_bytes: usize = 0,

    fn measure(engine: anytype) ScratchComponents {
        const s = if (engine.batch_s) |*scratch| scratch else return .{};
        return .{
            .gdn_projection_bytes = bufferBytes(s, s.proj),
            .gdn_input_bytes = bufferBytes(s, s.dn),
            .gdn_update_intermediate_bytes = sumBufferBytes(s, &.{ s.gout, s.gxs, s.ys, s.gq, s.gk, s.gv, s.ggb }),
            .activation_bytes = sumBufferBytes(s, &.{ s.act, s.xs_act }),
        };
    }
};

fn attentionComponent(sequence_bytes: usize, fixed_state_bytes: usize, cap: usize, heads: anytype, extra_slots: usize) usize {
    const base = sequence_bytes - fixed_state_bytes;
    return base + extra_slots * sizes.attentionSlotBytes(cap, heads);
}

/// Report actual backing after attachment; state and kept-page figures are breakdowns inside the arena bytes.
pub fn reportPool(state: anytype, telemetry: anytype, phase: []const u8) void {
    const c = telemetry.snapshot();
    std.log.info("flashnext: Qwen4 direct_snapshots phase={s} live_device_bytes={d} peak_live_device_bytes={d} allocations={d} drops={d} scope=owned_single_rank_snapshot_buffers dflash_rings_included=true", .{
        phase, c.direct_snapshot_live_bytes, c.direct_snapshot_peak_bytes, c.direct_snapshot_allocations, c.direct_snapshot_drops,
    });
    const p = state.pool orelse return;
    const page_bytes: usize = @intCast(p.layout.pageBytes());
    const census = p.pool.census();
    const arena = p.arena.memory();
    var tables: usize = 0;
    var separate_states: usize = 0;
    const plan = PoolState.of(p.layout);
    var active_lanes: usize = 0;
    for (p.lanes) |lane| {
        if (lane.seq.paged) |paged| tables += paged.table.len;
        if (lane.states) |buffer| separate_states += buffer.len;
        if (lane.used and lane.states == null and plan.reservation != 0) active_lanes += 1;
    }
    const kept_snapshot_pages = if (state.share) census.kept else 0;
    std.log.info("flashnext: Qwen4 actual_pool phase={s} lazy_vmm={} virtual_reserved_bytes={d} mapped_ready_physical_bytes={d} page_bytes={d} total_pages={d} logical_pool_bytes={d} table_device_bytes={d} separate_lane_state_bytes={d} free_pages={d} promised_pages={d} leased_pages={d} kept_pages={d} pending_pages={d} census_fields_may_overlap=true", .{
        phase,  arena.lazy_vmm,  arena.virtual_reserved_bytes, arena.mapped_physical_bytes, page_bytes,    census.total, census.total * page_bytes,
        tables, separate_states, census.free,                  census.promised,             census.leased, census.kept,  census.pending,
    });
    std.log.info("flashnext: Qwen4 actual_pool_states phase={s} pieces_per_lane={d} configured_state_payload_per_lane_bytes={d} configured_state_reserved_per_lane_bytes={d} state_page_padding_per_lane_bytes={d} active_state_lanes={d} active_state_payload_bytes={d} active_state_reserved_bytes={d} shared_snapshot_kept_page_bytes={d} shared_snapshot_bytes_are_inside_mapped_physical_bytes=true", .{
        phase, plan.pieces, plan.payload, plan.reservation, plan.padding, active_lanes, active_lanes * plan.payload, active_lanes * plan.reservation, kept_snapshot_pages * page_bytes,
    });
}

/// Per-request receipt, sampled after prompt completion; state views may alias the pool backing.
pub fn reportRequestMemory(own: anytype, request: anytype, prompt_rows: usize, active_rows: usize) void {
    const engine = own.engine;
    var state_view: usize = 0;
    var owned_state_view: usize = 0;
    var borrowed_state_view: usize = 0;
    var verifier_saved_window: usize = 0;
    var verifier_spare_state: usize = 0;
    var verifier_rollback_log: usize = 0;
    var verifier_stream_rows: usize = 0;
    var dflash_rings: usize = 0;
    var dflash_taps: usize = 0;
    var lanes = own.lanes.valueIterator();
    while (lanes.next()) |lane| {
        for (lane.seq.conv) |b| {
            state_view += b.len;
            if (b.borrowed) borrowed_state_view += b.len else owned_state_view += b.len;
        }
        for (lane.seq.state) |b| {
            state_view += b.len;
            if (b.borrowed) borrowed_state_view += b.len else owned_state_view += b.len;
        }
        state_view += lane.seq.tail.len;
        if (lane.seq.tail.borrowed) borrowed_state_view += lane.seq.tail.len else owned_state_view += lane.seq.tail.len;
        if (lane.draft) |draft| {
            verifier_saved_window += draft.saved.len;
            verifier_rollback_log += if (draft.log) |b| b.len else 0;
            verifier_stream_rows += draft.streams.len;
            if (draft.spare) |spare| {
                for (spare) |b| verifier_spare_state += b.len;
            }
            if (draft.loop) |extra| {
                verifier_saved_window += extra.block.len;
                verifier_rollback_log += if (extra.log) |b| b.len else 0;
                if (extra.spare) |spare| {
                    for (spare) |b| verifier_spare_state += b.len;
                }
            }
        }
        if (lane.dflash) |draft| {
            dflash_taps += draft.taps.len;
            for (draft.k, draft.v) |k, v| dflash_rings += k.len + v.len;
        }
    }
    reportPool(&own.kv, &engine.prefill_memory, "prompt_complete");
    const profile = engine.prefill_memory.snapshot();
    const scratch = ScratchComponents.measure(engine);
    const ahead_host_bytes = engine.ahead.emb.len * @sizeOf(u16) + engine.ahead.xs.len * @sizeOf(f32) + engine.ahead.ids.capacity * @sizeOf(u32);
    std.log.info("flashnext: Qwen4 prefill_request_memory key_hash={x} prompt_rows={d} cached_prefix_rows={d} final_pass_rows={d} resident_scratch_capacity_rows={d} live_streams={d} recurrent_state_view_bytes={d} recurrent_state_owned_view_bytes={d} recurrent_state_borrowed_view_bytes={d} verifier_saved_window_bytes={d} verifier_spare_state_bytes={d} verifier_rollback_log_bytes={d} verifier_stream_rows_bytes={d} dflash2_ring_bytes={d} dflash2_tap_bytes={d} qsa_score_bytes={d} shared_projection_scratch_bytes={d} gdn_input_scratch_bytes={d} gdn_update_intermediate_bytes={d} activation_scratch_bytes={d} ple_lookahead_retained_host_bytes={d} direct_snapshot_live_bytes={d} direct_snapshot_peak_bytes={d} measurement_scope=live_engine_components_at_request_prompt_completion state_views_are_not_additive_to_pool_backing=true", .{
        std.hash.Wyhash.hash(0, request.id),   prompt_rows,              request.cached,      active_rows,                         engine.admittedRows(),              own.lanes.count(),
        state_view,                            owned_state_view,         borrowed_state_view, verifier_saved_window,               verifier_spare_state,               verifier_rollback_log,
        verifier_stream_rows,                  dflash_rings,             dflash_taps,         if (engine.scores) |b| b.len else 0, scratch.gdn_projection_bytes,       scratch.gdn_input_bytes,
        scratch.gdn_update_intermediate_bytes, scratch.activation_bytes, ahead_host_bytes,    profile.direct_snapshot_live_bytes,  profile.direct_snapshot_peak_bytes,
    });
}

/// End-of-session allocation receipt. CUDA allocator peaks are process-wide, not request-local.
pub fn reportHighwater(engine: anytype) void {
    const c = engine.prefill_memory.snapshot();
    const memory = cuda.usage(false);
    std.log.info("flashnext: Qwen4 prefill highwater successful_allocation_max_pass_scratch_rows={d} successful_allocation_max_pass_scratch_device_bytes={d} successful_allocation_max_qsa_score_device_bytes={d} successful_allocation_max_pinned_staging_bytes={d} scratch_attempts={d} scratch_successes={d} scratch_failures={d} scratch_replacement_attempts={d} scratch_replacement_successes={d} scratch_replacement_failures={d} score_attempts={d} score_successes={d} score_failures={d} score_replacement_attempts={d} score_replacement_successes={d} score_replacement_failures={d}", .{
        c.max_pass_scratch_rows,         c.max_pass_scratch_device_bytes, c.max_qsa_score_device_bytes,  c.max_pinned_staging_bytes,
        c.scratch_allocation_attempts,   c.scratch_allocation_successes,  c.scratch_allocation_failures, c.scratch_replacement_attempts,
        c.scratch_replacement_successes, c.scratch_replacement_failures,  c.score_allocation_attempts,   c.score_allocation_successes,
        c.score_allocation_failures,     c.score_replacement_attempts,    c.score_replacement_successes, c.score_replacement_failures,
    });
    std.log.info("flashnext: Qwen4 process_tracked_memory device_live_bytes={d} device_peak_bytes={d} pinned_live_bytes={d} pinned_peak_bytes={d}", .{
        memory.device, memory.peak, memory.host, memory.host_peak,
    });
    const origin_count = @typeInfo(@import("cuda_prefill_telemetry.zig").Origin).@"enum".field_names.len;
    for (0..origin_count) |index| {
        const origin: @import("cuda_prefill_telemetry.zig").Origin = @fromBackingInt(@intCast(@as(u8, @intCast(index))));
        if (c.scratch_allocation_attempts_by_origin[index] != 0 or c.scratch_allocation_failures_by_origin[index] != 0 or c.score_allocation_attempts_by_origin[index] != 0) {
            std.log.info("flashnext: Qwen4 prefill allocation_origin={s} scratch_attempts={d} scratch_successes={d} scratch_failures={d} scratch_replacement_attempts={d} scratch_replacement_successes={d} scratch_replacement_failures={d} scratch_successful_max_device_bytes={d} score_attempts={d} score_successes={d} score_failures={d} score_replacement_attempts={d} score_replacement_successes={d} score_replacement_failures={d} score_successful_max_device_bytes={d}", .{
                @tagName(origin),                                c.scratch_allocation_attempts_by_origin[index],   c.scratch_allocation_successes_by_origin[index], c.scratch_allocation_failures_by_origin[index],
                c.scratch_replacement_attempts_by_origin[index], c.scratch_replacement_successes_by_origin[index], c.scratch_replacement_failures_by_origin[index], c.scratch_max_bytes_by_origin[index],
                c.score_allocation_attempts_by_origin[index],    c.score_allocation_successes_by_origin[index],    c.score_allocation_failures_by_origin[index],    c.score_replacement_attempts_by_origin[index],
                c.score_replacement_successes_by_origin[index],  c.score_replacement_failures_by_origin[index],    c.score_max_bytes_by_origin[index],
            });
        }
    }
}

pub fn log(own: anytype, mode: Mode, opts: anytype) !void {
    const e = own.engine;
    const scratch = try Scratch.measure(e);
    const scores = if (e.scores) |b| b.len else 0;
    const run = PoolState.of(own.kv.layout);
    const loop_slots = @import("cuda_loop_state.zig").slotsOf(e.loop);
    const extra = loop_slots[0];
    const draft: []const u8 = if (own.dflash != null) "dflash2" else if (own.head != null) "mtp" else "off";
    const expert_tables = loadedExpertTables(mode, e.layers[0..e.n_layers]);
    own.prefill_profile.loaded_expert_tables = expert_tables;
    std.log.info("flashnext: Qwen4 backend=flashnext_cuda shape=qwen4_moe kernel_source=repository_glue checkpoint_admission_mode={s} loaded_expert_tables={s} drafter_mode={s} prefill_profile_enabled={}", .{
        @tagName(mode), expert_tables, draft, own.prefill_profile.enabled,
    });
    std.log.info("flashnext: Qwen4 context_tokens={d} page_tokens={d} shared_pages={} rank={d} world={d} heads nk/nv/q/kv={d}/{d}/{d}/{d}", .{
        opts.context, if (own.kv.layout) |l| l.page_tokens else 0, own.kv.share, opts.rank, opts.tp, e.heads.nk, e.heads.nv, e.heads.q, e.heads.kv,
    });
    std.log.info("flashnext: Qwen4 prefill solo_chunk_rows={d} busy_chunk_rows={d} resident_scratch_capacity_rows={d} smaller_passes_reuse_larger_reservation=true", .{
        e.chunk, e.busy_chunk, e.admittedRows(),
    });
    std.log.info("flashnext: Qwen4 startup scratch pass_device_bytes={d} qsa_score_device_bytes={d} base_prefill_device_subtotal_bytes={d} pass_pinned_host_bytes={d}", .{
        scratch.device, scores, try std.math.add(usize, scratch.device, scores), scratch.pinned,
    });
    const forms = e.batch_k.forms;
    const count = projections(own);
    const mtp_lean = @import("cuda_mtp.zig").NS(shape).prefillLean();
    const shared_side = @import("cuda_batch_side.zig").NS(shape).on();
    const shared_side_ready = if (e.batch_s) |s| s.side != null else false;
    std.log.info("flashnext: Qwen4 execution_config tfq3_mma_setting={} tfq3_mma_kernel_loaded={} tfq5_mma_setting={} tfq5_grouped_loaded={} mtp_prefill_lean={} shared_expert_side_setting={} shared_expert_side_stream_ready={} native_lane_clusters={} native_lane_fuse_split_n={d}", .{
        forms.tfq3_mma,                 e.batch_k.tfq3_mma != null,         forms.tfq5_mma, e.batch_k.tfq5_grouped != null, mtp_lean, shared_side, shared_side_ready,
        e.batch_k.native_lane.clusters, e.batch_k.native_lane.fuse_split_n,
    });
    std.log.info("flashnext: Qwen4 loaded_projection_selections qmmf_fp4={d} split_nvfp4_projections={d} split_nvfp4_parts={d} qmmf_fp8={d} qmmf_mxfp8={d} qmmf_fp8g={d} qmmf_bf16={d} affine8_g32={d} gptq_int4_head={} unclassified={d}", .{
        count.qmmf_fp4, count.split_nvfp4_projections, count.split_nvfp4_parts, count.qmmf_fp8, count.qmmf_mxfp8, count.qmmf_fp8g, count.qmmf_bf16, count.affine8_g32, e.head_int4 != null, count.unclassified,
    });
    const mtp = @import("cuda_mtp.zig").NS(shape);
    const window = @min(opts.context + mtp.bufferRows(), @import("cuda_prompt.zig").NS(shape).max_tokens);
    const snap = @import("cuda_snap.zig").NS(shape);
    const snapshot = snap.bytesOf(window, own.head != null, e.heads, loop_slots) + if (own.dflash != null) @import("cuda_dflash2_state.zig").NS(shape).ringBytes() else 0;
    const page_tokens = try @import("cuda_pages.zig").NS(shape).pageTest();
    const sequence = try @import("cuda_prompt.zig").NS(shape).seqBytesPaged(window, page_tokens, e.heads);
    const fixed_state = if (page_tokens == 0) sizes.fixedTargetStateBytes(e.heads, 0) else sizes.fixedTargetStatePageRunBytes(e.heads);
    const attention = attentionComponent(sequence, fixed_state, window, e.heads, if (page_tokens == 0) loop_slots[1] else 0);
    const qsa = @import("cuda_scratch_sizes.zig").NS(shape).scoreBytes(window, @min(opts.context, e.chunk));
    const activation_scratch = if (e.batch_s) |s| bufferBytes(s, s.act) else 0;
    std.log.info("flashnext: Qwen4 memory_components context_tokens={d} active_chunk_rows={d} loop_extra_linear_slots={d} loop_extra_attention_slots={d} fixed_recurrent_state_bytes={d} conv_history_bytes={d} ple_tail_bytes={d} activation_scratch_bytes={d} attention_kv_or_pages_bytes={d} qsa_score_bytes={d} prefix_snapshot_bytes={d} max_prefix_snapshots={d} accounting_scope=analytical_components_plus_live_activation_buffer", .{
        opts.context,                                   e.chunk, loop_slots[0], loop_slots[1], sizes.gdnStateBytes(e.heads, extra), sizes.gdnConvBytes(e.heads, extra), sizes.pleTailBytes(), activation_scratch, attention, qsa, snapshot,
        @import("cuda_snap.zig").NS(shape).ladder.most,
    });
    if (own.head) |head| {
        std.log.info("flashnext: Qwen4 mtp_stream_drafter_bytes={d} draft_vocabulary={d} prefill_lean={}", .{
            mtp.Draft.bytes(window, head.ids.len, e.chunk, e.heads) + @import("cuda_loop_draft.zig").NS(shape).Extra.bytes(e.loop, mtp.Draft.Layout.of(e.heads), mtp.Draft.late()), head.ids.len, mtp_lean,
        });
    } else if (own.dflash) |df| {
        const dflash = @import("cuda_dflash2_state.zig").NS(shape);
        const absorption_kv: u64 = df.scratch.ck.len + df.scratch.cv.len;
        const absorption: u64 = absorption_kv + df.scratch.fcx.len + df.scratch.hctx.len + df.scratch.taps_in.len + df.scratch.absorb_rows_dev.len + df.scratch.absorb_rings_dev.len;
        const taps = dflash.tapRows(e.chunk) * dflash.tap_row_bytes;
        std.log.info("flashnext: Qwen4 dflash2 fixed_non_absorption_scratch_bytes={d} absorption_scratch_bytes={d} absorption_kv_projection_bytes={d} absorption_gathered_taps_bytes={d} qmm_reduction_bytes={d} stream_ring_bytes={d} stream_tap_bytes={d} tap_rows={d}", .{
            dflash.scratchBytes() - absorption, absorption, absorption_kv, df.scratch.taps_in.len, df.scratch.qmm_part.len, dflash.ringBytes(), taps, dflash.tapRows(e.chunk),
        });
    }
    std.log.info("flashnext: Qwen4 planned state per pool lane pieces={d} target_bytes={d} payload_bytes={d} reservation_bytes={d} page_padding_bytes={d}", .{
        run.pieces, run.target, run.payload, run.reservation, run.padding,
    });
}

// Explicit Qwen4 instances belong only in the geometry-specific host suite.
pub const Tests = struct {
    test "Qwen4 recurrent page run accounts only for states inside the selected pool layout" {
        const pool = @import("cuda_kv_lanes.zig").NS(shape);
        const l = pool.layout(40960, 256, null, 0);
        try std.testing.expectEqual(PoolState{}, PoolState.of(null));
        try std.testing.expectEqual(PoolState{}, PoolState.of(pool.ownStates(l)));
        try std.testing.expectEqual(@as(u64, 6_062_080), l.pageBytes());
        try std.testing.expectEqual(@as(usize, 11), l.runPages());
        try std.testing.expectEqual(PoolState{
            .target = 64_536_576,
            .payload = 64_536_576,
            .reservation = 66_682_880,
            .padding = 2_146_304,
        }, PoolState.of(l));
        const pieced = try pool.piecedLayout(40960, 256, null, 0);
        const state = PoolState.of(pieced);
        try std.testing.expect(state.pieces > 1);
        try std.testing.expectEqual(l.run_bytes, state.target);
        try std.testing.expectEqual(pieced.pieces.?.bytes, state.payload);
        try std.testing.expectEqual(pieced.statePages() * pieced.pageBytes(), state.reservation);
        try std.testing.expectEqual(pieced.pieces.?.pad(pieced.pageBytes()), state.padding);
        const mtp = pool.layout(40960, 256, .{ .draft_n = 128, .rows = 512 }, 0);
        const run = PoolState.of(mtp);
        try std.testing.expectEqual(l.run_bytes, run.target);
        try std.testing.expect(run.payload > run.target);
        try std.testing.expectEqual(mtp.runPages() * mtp.pageBytes(), run.reservation);
        try std.testing.expectEqual(run.reservation - run.payload, run.padding);
        try std.testing.expectEqual(PoolState{}, PoolState.of(pool.ownStates(mtp)));
    }

    test "Qwen4 prefill format identifies loaded TFQ tables" {
        const Experts = struct { tfq3_tables: ?u8 = null, tfq4_tables: ?u8 = null, tfq5: ?u8 = null, int4: ?u8 = null };
        const Layer = struct { native_experts: ?Experts };
        const layers = [_]Layer{ .{ .native_experts = .{ .tfq3_tables = 1 } }, .{ .native_experts = .{ .tfq4_tables = 1 } }, .{ .native_experts = .{ .tfq5 = 1 } } };
        try std.testing.expectEqualStrings("tfq3", loadedExpertTables(.tfq3, layers[0..1]));
        try std.testing.expectEqualStrings("tfq4", loadedExpertTables(.tfq3, layers[1..2]));
        try std.testing.expectEqualStrings("tfq5", loadedExpertTables(.tfq3, layers[2..3]));
        try std.testing.expectEqualStrings("tfq_mixed", loadedExpertTables(.tfq3, &layers));
        const int4_layers = [_]Layer{ .{ .native_experts = .{ .int4 = 1 } }, .{ .native_experts = .{} } };
        try std.testing.expectEqualStrings("gptq_int4", loadedExpertTables(.affine, int4_layers[0..1]));
        try std.testing.expectEqualStrings("gptq_int4_mixed", loadedExpertTables(.affine, &int4_layers));
    }

    test "loop-adapter attention slots are included in attention and prefix snapshot bytes" {
        const cap = 4096;
        const heads = @import("cuda_heads.zig").NS(shape).Heads.full;
        const loop_mod = @import("cuda_loop.zig").NS(shape);
        const snap = @import("cuda_snap.zig").NS(shape);
        var loop: loop_mod.Loop = undefined;
        loop.slots = .{ .linear = 1, .attn = 2 };
        const slots = @import("cuda_loop_state.zig").slotsOf(&loop);
        const sequence = sizes.seqBytes(cap, heads);
        const extra_attention = slots[1] * sizes.attentionSlotBytes(cap, heads);
        const loop_bytes = loop_mod.streamBytes(&loop, cap, heads);
        try std.testing.expectEqual(extra_attention, loop_bytes - sizes.gdnLinearSlotBytes(heads, slots[0]));
        try std.testing.expectEqual(
            sequence - sizes.fixedTargetStateBytes(heads, 0) + extra_attention,
            attentionComponent(sequence, sizes.fixedTargetStateBytes(heads, 0), cap, heads, slots[1]),
        );
        try std.testing.expectEqual(
            snap.bytesOf(cap, false, heads, snap.no_extra) + loop_bytes,
            snap.bytesOf(cap, false, heads, slots),
        );

        const page_tokens = 64;
        const page_layout = try @import("cuda_pages.zig").NS(shape).checkedLayout(cap, page_tokens);
        const paged_sequence = try sizes.seqBytesPaged(cap, page_tokens, heads);
        try std.testing.expectEqual(
            page_layout.total,
            attentionComponent(paged_sequence, sizes.fixedTargetStatePageRunBytes(heads), cap, heads, 0),
        );
    }
};
