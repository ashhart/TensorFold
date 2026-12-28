//! The CUDA split-frame path stays opt-in until checkpoint exactness receipts are available.
const std = @import("std");
const cfg = @import("config.zig");
const environment = @import("sys").environment;

pub const Policy = enum { environment, disabled, enabled };

comptime {
    environment.registered("TF_QWEN4_GDN_FRAME_ROTATION");
    environment.registered("TF_QWEN4_GDN_FRAME_ROTATION_METRICS");
}

pub fn parse(raw: ?[]const u8, problem: *cfg.Problem) !bool {
    return environment.value(bool, "TF_QWEN4_GDN_FRAME_ROTATION", raw, false) catch
        problem.reject("TF_QWEN4_GDN_FRAME_ROTATION must be 0 or 1");
}

pub fn resolve(policy: Policy, raw: ?[]const u8, problem: *cfg.Problem) !bool {
    return switch (policy) {
        .environment => try parse(raw, problem),
        .disabled => false,
        .enabled => true,
    };
}

pub fn resolveMetrics(comptime G: type, policy: Policy, explicit: bool, problem: *cfg.Problem) !bool {
    if (explicit) return true;
    if (comptime G.kind == .cuda and @hasDecl(G, "supportsGdnFrameRotation")) {
        if (policy == .environment) return environment.read(bool, "TF_QWEN4_GDN_FRAME_ROTATION_METRICS", false) catch
            problem.reject("TF_QWEN4_GDN_FRAME_ROTATION_METRICS must be 0 or 1");
    }
    return false;
}

pub fn rejectPagedKv(enabled: bool, raw: ?[]const u8, problem: *cfg.Problem) !void {
    if (!enabled) return;
    const text = raw orelse return;
    if (text.len == 0) return;
    const page_rows = std.fmt.parseInt(u64, text, 10) catch
        return problem.reject("TF_QWEN4_KV_PAGES must be unset or zero while TF_QWEN4_GDN_FRAME_ROTATION is enabled");
    if (page_rows != 0) return problem.reject("TF_QWEN4_GDN_FRAME_ROTATION is not integrated with TF_QWEN4_KV_PAGES");
}

pub fn rejectLoopSchedule(enabled: bool, passes: usize, problem: *cfg.Problem) !void {
    if (enabled and passes > 1) return problem.reject("TF_QWEN4_GDN_FRAME_ROTATION is unsupported with loop4hc schedules");
}

pub fn rejectHcCascade(enabled: bool, cascade_present: bool, problem: *cfg.Problem) !void {
    if (enabled and cascade_present) return problem.reject("TF_QWEN4_GDN_FRAME_ROTATION is unsupported with HC Cascade");
}

pub fn resolveEngine(comptime G: type, policy: Policy, problem: *cfg.Problem) !bool {
    if (comptime G.kind == .cuda and @hasDecl(G, "supportsGdnFrameRotation")) {
        const process = environment.Process{};
        const enabled = try resolve(policy, process.get("TF_QWEN4_GDN_FRAME_ROTATION"), problem);
        try rejectPagedKv(enabled, process.get("TF_QWEN4_KV_PAGES"), problem);
        if (enabled) std.log.info("qwen4: experimental GDN frame rotation enabled; CUDA checkpoint parity and performance are not yet qualified", .{});
        return enabled;
    }
    return false;
}

pub fn rejectUnsupported(enabled: bool, passes: usize, cascade_present: bool, problem: *cfg.Problem) !void {
    try rejectLoopSchedule(enabled, passes, problem);
    try rejectHcCascade(enabled, cascade_present, problem);
}

pub fn layoutFor(
    config: *const cfg.Config,
    capacity: usize,
    enabled: bool,
    window: usize,
    loop_layout: ?@import("state_layout.zig").Layout,
) !@import("state_layout.zig").Layout {
    return loop_layout orelse @import("state_layout.zig").Layout.ofModeWindow(config, capacity, enabled, if (enabled) window else 0);
}

pub fn prepareCandidate(comptime G: type, gpu: anytype, model: anytype, state: anytype, count: usize, scratch: anytype) !void {
    if (!state.hasFrameRotation()) return;
    if (comptime @hasDecl(G, "prepareRecurrent")) {
        try scratch.rewind(0);
        try gpu.prepareRecurrent(model, state, count, scratch);
    } else return error.Qwen4FrameRotationBackendUnsupported;
}

pub fn pendingDeviceReservation(slots: anytype) !u64 {
    var pending: u64 = 0;
    for (slots) |slot| pending = try std.math.add(u64, pending, slot.state.pendingDeviceReservation());
    return pending;
}

pub fn metrics(comptime Metrics: type, slots: anytype) Metrics {
    var aggregate: Metrics = .{};
    for (slots) |slot| aggregate.merge(slot.state.rotationMetrics());
    return aggregate;
}

pub fn reportMetrics(comptime Metrics: type, slots: anytype, enabled: bool) void {
    if (!enabled) return;
    var aggregate: Metrics = .{};
    for (slots, 0..) |slot, stream| {
        const m = slot.state.rotationMetrics();
        aggregate.merge(m);
        const layout = if (slot.state.hasFrameRotation()) "split" else "resident";
        std.log.info("qwen4 GDN traffic stream={d} layout={s} recurrent_d2d_submitted_payload_bytes={d} recurrent_copy_begin={d} recurrent_copy_commit={d} recurrent_copy_abort={d} recurrent_copy_snapshot_capture={d} recurrent_copy_snapshot_restore={d} recurrent_kernel_store_payload_bytes={d} snapshot_d2d_submitted_payload_bytes={d} snapshot_capture={d} snapshot_restore={d} rollback_projection_copy_payload_bytes={d} rollback_projection_reserved_bytes={d} rollback_projection_allocated_bytes={d} rollback_projection_peak_allocated_bytes={d}", .{ stream, layout, m.recurrent_d2d_copy_bytes, m.recurrent_copy_begin_bytes, m.recurrent_copy_commit_bytes, m.recurrent_copy_abort_bytes, m.recurrent_copy_snapshot_capture_bytes, m.recurrent_copy_snapshot_restore_bytes, m.recurrent_kernel_store_bytes, m.snapshot_copy_bytes, m.snapshot_capture_bytes, m.snapshot_restore_bytes, m.rollback_projection_copy_bytes, m.rollback_reserved_projection_bytes, m.rollback_resident_projection_bytes, m.peak_rollback_projection_allocated_bytes });
        std.log.info("qwen4 GDN memory stream={d} layout={s} baseline_recurrent_frame_logical_bytes={d} split_candidate_allocated_bytes={d} nonrecurrent_rollback_frame_logical_bytes={d} device_allocated_bytes={d} device_reserved_bytes={d} diagnostic_allocated_bytes={d} diagnostic_host_allocated_bytes={d} diagnostic_budget_bytes={d} allocated_high_water_by_window={any} reserved_high_water_by_window={any} diagnostic_high_water_by_window={any}", .{ stream, layout, m.baseline_recurrent_frame_bytes, m.split_candidate_storage_bytes, m.nonrecurrent_rollback_frame_bytes, m.device_allocated_bytes, m.device_reserved_bytes, m.diagnostic_allocated_bytes, m.diagnostic_host_allocated_bytes, m.diagnostic_budget_bytes, m.allocated_high_water_by_window, m.reserved_high_water_by_window, m.diagnostic_high_water_by_window });
        std.log.info("qwen4 GDN replay stream={d} layout={s} replayed_gdn_layer_rows={d} replay_launches={d} accepted_full={d} accepted_partial={d} accepted_zero={d} verification_rounds_by_width={any} physical_dram_bytes=unmeasured", .{ stream, layout, m.replay_rows, m.replay_launches, m.full_accepts, m.partial_accepts, m.zero_accepts, m.verification_rounds_by_width });
        const metric_window_limit = m.verification_rounds_by_width.len - 1;
        for (1..metric_window_limit + 1) |width| for (0..width + 1) |accepted| {
            const accepted_count = m.accepted_by_window_and_rows[width][accepted];
            const replayed_rows = m.replay_rows_by_window_and_accept[width][accepted];
            if (accepted_count == 0 and replayed_rows == 0) continue;
            std.log.info("qwen4 GDN acceptance stream={d} verification_width={d} accepted_rows={d} accepts={d} replayed_layer_rows={d}", .{ stream, width, accepted, accepted_count, replayed_rows });
        };
    }
    const m = aggregate;
    std.log.info("qwen4 GDN metrics aggregate recurrent_d2d_submitted_payload_bytes={d} recurrent_kernel_store_payload_bytes={d} snapshot_d2d_submitted_payload_bytes={d} rollback_projection_copy_payload_bytes={d} sum_stream_rollback_projection_reserved_bytes={d} sum_stream_rollback_projection_allocated_bytes={d} sum_stream_rollback_projection_peak_allocated_bytes={d} sum_stream_baseline_recurrent_frame_logical_bytes={d} sum_stream_split_candidate_allocated_bytes={d} sum_stream_nonrecurrent_rollback_frame_logical_bytes={d} sum_stream_device_allocated_bytes={d} sum_stream_device_reserved_bytes={d} sum_stream_diagnostic_allocated_bytes={d} sum_stream_diagnostic_host_allocated_bytes={d} replayed_gdn_layer_rows={d} replay_launches={d} accepted_full={d} accepted_partial={d} accepted_zero={d} physical_dram_bytes=unmeasured", .{ m.recurrent_d2d_copy_bytes, m.recurrent_kernel_store_bytes, m.snapshot_copy_bytes, m.rollback_projection_copy_bytes, m.rollback_reserved_projection_bytes, m.rollback_resident_projection_bytes, m.peak_rollback_projection_allocated_bytes, m.baseline_recurrent_frame_bytes, m.split_candidate_storage_bytes, m.nonrecurrent_rollback_frame_bytes, m.device_allocated_bytes, m.device_reserved_bytes, m.diagnostic_allocated_bytes, m.diagnostic_host_allocated_bytes, m.replay_rows, m.replay_launches, m.full_accepts, m.partial_accepts, m.zero_accepts });
}

pub fn keep(comptime G: type, engine: anytype, slot: anytype, count: usize) !void {
    if (!engine.healthy()) return error.Qwen4EngineFailed;
    _ = try engine.slotOf(&slot.state);
    try slot.state.canKeep(count);
    const all = count == slot.state.rows;
    if (slot.state.hasFrameRotation()) {
        prepareCandidate(G, &engine.gpu, &engine.model, &slot.state, count, &engine.scratch) catch |err| {
            engine.fail();
            slot.state.poison();
            return err;
        };
    }
    slot.state.keep(count) catch |err| {
        engine.fail();
        slot.state.poison();
        return err;
    };
    if (!all) slot.has_logits = false;
    slot.phase.commit(count);
}

pub fn openSlots(e: anytype, layout: @import("state_layout.zig").Layout, split_gdn: bool) !void {
    const E = @TypeOf(e.*);
    const State = E.State;
    const Slot = E.Slot;
    const a = e.a;
    const b = e.backend;
    const planned_state = if (split_gdn)
        try layout.rotatedDeviceBytes(&e.c, e.o.window, e.o.window)
    else
        try layout.deviceBytes(e.o.window);
    if (planned_state != e.plan.state) return error.Qwen4StatePlanMismatch;
    e.slots = try a.alloc(Slot, e.o.streams);
    e.stage = .slots;
    for (e.slots) |*slot| {
        var state = if (split_gdn)
            try State.openWithRotation(a, b, &e.c, layout, e.o.window, e.o.window, e.plan.state, e.o.frame_rotation_metrics)
        else
            try State.openWithLayout(a, b, &e.c, layout, e.o.window, e.plan.state, e.o.frame_rotation_metrics);
        const last = b.allocate(e.plan.last_logits) catch |err| {
            state.deinitDrained();
            return err;
        };
        slot.* = .{ .state = state, .last = last };
        e.created += 1;
    }
}

pub fn rejectTrace(comptime G: type, e: anytype, items: anytype) !void {
    if (comptime G.kind == .cuda) {
        const tracing = e.trace != null or (if (comptime @hasField(G, "trace")) e.gpu.trace != null else false);
        if (!tracing) return;
        for (items) |item| if (item.state.hasFrameRotation()) return error.Qwen4FrameRotationTraceUnsupported;
    }
}
