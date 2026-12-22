//! Engine-thread execution of custom Metal 4 hot-injections and <1ms zero-recompile journal rollbacks.
const std = @import("std");
const mtl = @import("metal");
const bench = @import("bench.zig");
const pol = @import("policy.zig");
const st = @import("state.zig");
const sb = @import("sandbox.zig");
const open = @import("open_kernels.zig");
const rt = @import("runtime.zig");
const tx = @import("tx.zig");

pub fn executeInstall(m: *rt.Myelin, p: *tx.PendingInstall, residency: ?mtl.ResidencySet.Follow) sb.InstallResult {
    return if (p.kind == .open_kernel) executeOpenInstall(m, p) else executeMatmulInstall(m, p, residency);
}

fn executeMatmulInstall(m: *rt.Myelin, p: *tx.PendingInstall, residency: ?mtl.ResidencySet.Follow) sb.InstallResult {
    var res: sb.InstallResult = .{ .target_kind = .matmul, .target_id = p.target_id };
    res.setLabel(p.label());
    const compiled = p.matmul orelse {
        res.outcome = .validation_error;
        return res;
    };
    res.code_sha256 = compiled.code_sha256;
    res.compile_ms = compiled.compile_ms;
    const idx = p.target_id - 1;
    const sl = m.slotByShapeIdx(idx) orelse {
        res.outcome = .not_found;
        res.setLog("shape slot not active");
        return res;
    };
    const wts = m.weights.lookup(sl.key);
    if (!sl.has_baseline or wts.len == 0) {
        res.outcome = .not_found;
        res.setLog("shape weights unavailable");
        return res;
    }
    const rows = pol.computeRows(sl.key, sl.last_rows, sl.baseline.max_rows);
    const elem_bytes: usize = if (sl.key.output_f32) 4 else 2;
    const stride = m.scratch.ensure(m.device, sl.key.k, sl.key.n, elem_bytes, @max(rows.test_rows, rows.bench_rows)) catch {
        res.outcome = .gpu_error;
        res.setLog("scratch allocation failed");
        return res;
    };
    const xs_opt: ?@import("../lane_projection.zig").Sums = if (sl.key.external_sums) .{ .ref = .{ .buf = m.scratch.xs.?, .off = 0 }, .stride = stride } else null;
    const incumbent = @import("widen.zig").statusQuo(sl, rows, compiled.projection.max_rows);
    const g_check = compiled.genome;

    const out = bench.verifyAndBench(m.queue, sl.key, sl.baseline, incumbent, g_check, compiled.projection, compiled.compile_ms, wts, m.scratch.x.?, xs_opt, m.scratch.y_ref.?, m.scratch.y_cand.?, rows.test_rows, rows.bench_rows, null) catch {
        res.outcome = .gpu_error;
        res.total_ms = tx.elapsedMs(m.io, p.t0_ns);
        res.setLog("GPU command buffer faulted on scratch verification (live state untouched)");
        return res;
    };
    res.passed_exact = out.passed_exact;
    res.bit_exact = out.bit_exact;
    res.max_abs_err = out.max_abs_err;
    res.baseline_us = out.baseline_us;
    res.candidate_us = out.candidate_us;
    res.gain_pct = out.gain_pct;
    res.base_tgem = out.base_tgem_bytes;
    res.cand_tgem = out.cand_tgem_bytes;
    res.base_occ = out.base_max_threads;
    res.cand_occ = out.cand_max_threads;
    res.total_ms = tx.elapsedMs(m.io, p.t0_ns);
    const role_name = pol.inferRole(sl.key);
    res.setTarget(role_name);

    const should_swap = out.passed_exact and (out.gain_pct >= 0.5 or p.spec_force);
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    const rec = if (idx < m.state.shape_count) &m.state.shapes[idx] else return res;
    m.state.total_compiled += 1;
    m.state.total_exact_checks += 1;
    if (out.passed_exact) m.state.total_exact_passes += 1;

    if (!out.passed_exact) {
        m.state.total_rejected += 1;
        res.ok = false;
        res.outcome = .exactness_failed;
        res.setLog("0-ULP GPU memcmp failed; live pipeline untouched");
        res.tx_id = m.state.ledger.append(m.gpa, m.io, .{
            .ts_ms = st.nowMs(m.io),
            .action = .reject,
            .target_kind = .matmul,
            .target_id = p.target_id,
            .target_name = role_name,
            .origin = "custom",
            .dna = p.label(),
            .code_sha256 = compiled.code_sha256,
            .compile_ms = compiled.compile_ms,
            .bit_exact = false,
            .max_abs_err = out.max_abs_err,
            .note = "Rejected custom Metal 4 shader: exactness gate failed",
        });
        return res;
    }

    if (!should_swap) {
        res.ok = true;
        res.installed = false;
        res.outcome = .slower_than_incumbent;
        res.journal_depth = @intCast(sl.journal.len);
        res.tx_id = m.state.ledger.append(m.gpa, m.io, .{
            .ts_ms = st.nowMs(m.io),
            .action = .reject,
            .target_kind = .matmul,
            .target_id = p.target_id,
            .target_name = role_name,
            .origin = "custom",
            .dna = p.label(),
            .code_sha256 = compiled.code_sha256,
            .compile_ms = compiled.compile_ms,
            .baseline_us = out.baseline_us,
            .candidate_us = out.candidate_us,
            .gain_pct = out.gain_pct,
            .bit_exact = out.bit_exact,
            .tgem_bytes = out.cand_tgem_bytes,
            .occ = out.cand_max_threads,
            .note = "0-ULP exact but did not beat incumbent; kept active pipeline",
        });
        return res;
    }

    var prev_dna: [48]u8 = @splat(0);
    var prev_dna_len: u8 = 0;
    var dbuf: [48]u8 = undefined;
    pol.copyTrunc(&prev_dna, &prev_dna_len, if (rec.custom and rec.custom_label_len > 0) rec.customLabel() else rec.active_genome.formatDna(&dbuf));
    sl.journal.push(m.gpa, residency, .{
        .projection = sl.evolved,
        .genome = rec.active_genome,
        .source = rec.active_source,
        .code_sha256 = rec.code_sha256,
        .tx_id = rec.tx_id,
        .us = rec.active_us,
        .gain_pct = rec.gain_pct,
        .tgem_bytes = rec.active_tgem_bytes,
        .max_threads = rec.active_max_threads,
        .bit_exact = rec.bit_exact,
        .custom = rec.custom,
        .dna_buf = prev_dna,
        .dna_len = prev_dna_len,
    });
    var new_proj = compiled.projection;
    new_proj.max_rows = @min(new_proj.max_rows, out.served_rows); // main's kernel past the rows it was checked at
    if (residency) |r| mtl.resident.fields.apply(&new_proj, r, true);
    const fast: u8 = @import("widen.zig").installMask(rows.bench_rows, out.served_rows, p.spec_force);
    @import("widen.zig").install(sl, new_proj, compiled.projection.max_rows, fast);
    rec.checked_rows = new_proj.max_rows;
    rec.served_blocks = fast;
    sl.witness_calls.store(0, .monotonic);
    const src_owned = compiled.source_owned;
    p.matmul = null;

    sb.persistCustomKernel(m.gpa, m.io, m.state.cache_path, compiled.code_sha256, src_owned);
    rec.active_source = src_owned;
    rec.active_genome = g_check;
    rec.code_sha256 = compiled.code_sha256;
    rec.custom = true;
    pol.copyTrunc(&rec.custom_label_buf, &rec.custom_label_len, p.label());
    if (rec.baseline_us == 0) rec.baseline_us = out.baseline_us;
    if (rec.base_max_threads == 0) {
        rec.base_max_threads = out.base_max_threads;
        rec.base_tgem_bytes = out.base_tgem_bytes;
    }
    rec.active_us = out.candidate_us;
    rec.gain_pct = if (rec.baseline_us > 0) (rec.baseline_us - out.candidate_us) / rec.baseline_us * 100.0 else out.gain_pct;
    rec.active_max_threads = out.cand_max_threads;
    rec.active_tgem_bytes = out.cand_tgem_bytes;
    rec.bit_exact = out.bit_exact;
    rec.promotions += 1;
    rec.generation += 1;
    if (rec.generation > m.state.max_generation) m.state.max_generation = rec.generation;
    rec.state = .evolved;
    rec.journal_depth = @intCast(sl.journal.len);
    rec.witness_calls = 0;
    rec.recordLineage(.{ .gen = rec.generation, .origin = .custom, .genome = g_check, .us = rec.active_us, .gain_pct = rec.gain_pct, .donor_id = 0 });
    m.state.total_promoted += 1;

    var mbuf: [160]u8 = undefined;
    const msg = std.fmt.bufPrint(&mbuf, "Hot-injected custom Metal 4 '{s}' on {s} ({d:.1} -> {d:.1} us, {d:.1}%, 0-ULP)", .{ p.label(), role_name, out.baseline_us, out.candidate_us, out.gain_pct }) catch "Hot-injected custom kernel";
    const tx_id = m.state.ledger.append(m.gpa, m.io, .{
        .ts_ms = st.nowMs(m.io),
        .action = .install,
        .target_kind = .matmul,
        .target_id = p.target_id,
        .target_name = role_name,
        .origin = "custom",
        .dna = p.label(),
        .code_sha256 = compiled.code_sha256,
        .compile_ms = compiled.compile_ms,
        .baseline_us = out.baseline_us,
        .candidate_us = out.candidate_us,
        .gain_pct = out.gain_pct,
        .bit_exact = out.bit_exact,
        .tgem_bytes = out.cand_tgem_bytes,
        .occ = out.cand_max_threads,
        .note = msg,
    });
    rec.tx_id = tx_id;
    m.state.setActivityLocked(msg);
    var lbuf: [64]u8 = undefined;
    m.state.pushEventLocked(.promoted, p.target_id, sl.key.formatLabel(&lbuf), p.label(), compiled.compile_ms, out.baseline_us, out.candidate_us, out.gain_pct, out.bit_exact, msg);

    res.ok = true;
    res.installed = true;
    res.outcome = .installed;
    res.tx_id = tx_id;
    res.journal_depth = @intCast(sl.journal.len);
    return res;
}

fn executeOpenInstall(m: *rt.Myelin, p: *tx.PendingInstall) sb.InstallResult {
    var res: sb.InstallResult = .{ .target_kind = .open, .target_id = p.target_id };
    res.setLabel(p.label());
    const compiled = p.open_res orelse {
        res.outcome = .validation_error;
        return res;
    };
    res.code_sha256 = compiled.code_sha256;
    res.compile_ms = compiled.compile_ms;

    m.tx.open_mutex.lockUncancelable(m.io);
    defer m.tx.open_mutex.unlock(m.io);
    if (p.target_id == 0 or p.target_id > m.tx.open_count) {
        res.outcome = .not_found;
        return res;
    }
    const ot = &m.tx.open_targets[p.target_id - 1];
    const tname = ot.key.kind.name();
    res.setTarget(tname);
    const incumbent = ot.active_pipe orelse ot.baseline_pipe;

    const out = open.verifyAndBenchOpen(m.device, m.queue, ot.key, ot.baseline_pipe, incumbent, ot.active_launch, compiled.pipe, compiled.launch) catch {
        res.outcome = .gpu_error;
        res.total_ms = tx.elapsedMs(m.io, p.t0_ns);
        res.setLog("Open-kernel GPU verification faulted on scratch buffers (live state untouched)");
        return res;
    };
    res.passed_exact = out.passed_exact;
    res.bit_exact = out.bit_exact;
    res.max_abs_err = out.max_abs_err;
    res.baseline_us = out.baseline_us;
    res.candidate_us = out.candidate_us;
    res.gain_pct = out.gain_pct;
    res.base_tgem = out.base_tgem;
    res.cand_tgem = out.cand_tgem;
    res.base_occ = out.base_occ;
    res.cand_occ = out.cand_occ;
    res.total_ms = tx.elapsedMs(m.io, p.t0_ns);

    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    m.state.total_compiled += 1;
    m.state.total_exact_checks += 1;
    if (out.passed_exact) m.state.total_exact_passes += 1;

    if (!out.passed_exact) {
        m.state.total_rejected += 1;
        res.ok = false;
        res.outcome = .exactness_failed;
        res.setLog("0-ULP multi-buffer GPU memcmp failed; live open kernel untouched");
        res.tx_id = m.state.ledger.append(m.gpa, m.io, .{
            .ts_ms = st.nowMs(m.io),
            .action = .reject,
            .target_kind = .open,
            .target_id = p.target_id,
            .target_name = tname,
            .origin = "custom",
            .dna = p.label(),
            .code_sha256 = compiled.code_sha256,
            .compile_ms = compiled.compile_ms,
            .bit_exact = false,
            .max_abs_err = out.max_abs_err,
            .note = "Rejected open-kernel shader: 0-ULP exactness gate failed",
        });
        return res;
    }

    if (out.gain_pct < 0.5 and !p.spec_force) {
        m.state.total_rejected += 1;
        res.ok = true;
        res.installed = false;
        res.outcome = .slower_than_incumbent;
        res.journal_depth = @intCast(ot.journal_len);
        res.tx_id = m.state.ledger.append(m.gpa, m.io, .{
            .ts_ms = st.nowMs(m.io),
            .action = .reject,
            .target_kind = .open,
            .target_id = p.target_id,
            .target_name = tname,
            .origin = "custom",
            .dna = p.label(),
            .code_sha256 = compiled.code_sha256,
            .compile_ms = compiled.compile_ms,
            .baseline_us = out.baseline_us,
            .candidate_us = out.candidate_us,
            .gain_pct = out.gain_pct,
            .bit_exact = true,
            .tgem_bytes = out.cand_tgem,
            .occ = out.cand_occ,
            .note = "0-ULP exact open kernel did not beat incumbent",
        });
        return res;
    }

    ot.pushJournal(m.gpa, .{
        .pipe = ot.active_pipe,
        .source = ot.active_source,
        .launch = ot.active_launch,
        .verified_rows = ot.active_verified_rows,
        .code_sha256 = ot.active_sha256,
        .tx_id = ot.tx_id,
        .us = ot.active_us,
        .gain_pct = ot.gain_pct,
        .tgem = ot.active_tgem,
        .occ = ot.active_occ,
        .custom = ot.custom,
        .label_buf = ot.label_buf,
        .label_len = ot.label_len,
    });
    ot.active_pipe = compiled.pipe;
    ot.active_launch = compiled.launch;
    ot.active_verified_rows = out.verified_rows;
    ot.active_source = compiled.source_owned;
    ot.active_sha256 = compiled.code_sha256;
    ot.witness_calls.store(0, .monotonic);
    p.open_res = null;

    sb.persistCustomKernel(m.gpa, m.io, m.state.cache_path, compiled.code_sha256, ot.active_source.?);
    if (ot.baseline_us == 0) ot.baseline_us = out.baseline_us;
    ot.active_us = out.candidate_us;
    ot.gain_pct = if (ot.baseline_us > 0) (ot.baseline_us - out.candidate_us) / ot.baseline_us * 100.0 else out.gain_pct;
    ot.active_tgem = out.cand_tgem;
    ot.active_occ = out.cand_occ;
    ot.bit_exact = true;
    ot.custom = true;
    pol.copyTrunc(&ot.label_buf, &ot.label_len, p.label());

    var mbuf: [160]u8 = undefined;
    const msg = std.fmt.bufPrint(&mbuf, "Hot-injected Open Kernel {s} '{s}' ({d:.1} -> {d:.1} us, {d:.1}%, 0-ULP)", .{ tname, p.label(), out.baseline_us, out.candidate_us, out.gain_pct }) catch "Hot-injected open kernel";
    const tx_id = m.state.ledger.append(m.gpa, m.io, .{
        .ts_ms = st.nowMs(m.io),
        .action = .open_install,
        .target_kind = .open,
        .target_id = p.target_id,
        .target_name = tname,
        .origin = "custom",
        .dna = p.label(),
        .code_sha256 = compiled.code_sha256,
        .compile_ms = compiled.compile_ms,
        .baseline_us = out.baseline_us,
        .candidate_us = out.candidate_us,
        .gain_pct = out.gain_pct,
        .bit_exact = true,
        .tgem_bytes = out.cand_tgem,
        .occ = out.cand_occ,
        .note = msg,
    });
    ot.tx_id = tx_id;
    m.state.total_promoted += 1;
    m.state.setActivityLocked(msg);
    m.state.pushEventLocked(.promoted, 0, tname, p.label(), compiled.compile_ms, out.baseline_us, out.candidate_us, out.gain_pct, true, msg);

    res.ok = true;
    res.installed = true;
    res.outcome = .installed;
    res.tx_id = tx_id;
    res.journal_depth = @intCast(ot.journal_len);
    return res;
}

pub fn executeUninstall(m: *rt.Myelin, u: tx.PendingUninstall, residency: ?mtl.ResidencySet.Follow) sb.UninstallResult {
    var res: sb.UninstallResult = .{ .target_id = u.target_id, .target_kind = if (u.kind == .open_kernel) .open else .matmul };
    if (u.kind == .open_kernel) {
        m.tx.open_mutex.lockUncancelable(m.io);
        defer m.tx.open_mutex.unlock(m.io);
        if (u.target_id == 0 or u.target_id > m.tx.open_count) {
            pol.copyTrunc(&res.msg_buf, &res.msg_len, "open_id not found");
            return res;
        }
        const ot = &m.tx.open_targets[u.target_id - 1];
        const prev = ot.popJournal() orelse {
            pol.copyTrunc(&res.msg_buf, &res.msg_len, "Journal stack empty; already at baseline");
            return res;
        };
        if (ot.active_pipe) |p| p.deinit();
        if (ot.active_source) |s| m.gpa.free(s);
        ot.active_pipe = prev.pipe;
        ot.active_launch = prev.launch;
        ot.active_verified_rows = if (prev.pipe != null) prev.verified_rows else .{};
        ot.active_source = prev.source;
        ot.active_sha256 = if (prev.pipe != null) prev.code_sha256 else ot.base_sha256;
        ot.tx_id = prev.tx_id;
        ot.active_us = if (prev.us > 0) prev.us else ot.baseline_us;
        ot.gain_pct = prev.gain_pct;
        ot.active_tgem = if (prev.tgem > 0) prev.tgem else ot.base_tgem;
        ot.active_occ = if (prev.occ > 0) prev.occ else ot.base_occ;
        ot.custom = prev.custom;
        ot.label_buf = prev.label_buf;
        ot.label_len = prev.label_len;
        ot.witness_calls.store(0, .monotonic);

        res.ok = true;
        res.restored_tx_id = prev.tx_id;
        res.restored_sha256 = ot.active_sha256;
        pol.copyTrunc(&res.restored_dna_buf, &res.restored_dna_len, ot.label());
        res.journal_depth = @intCast(ot.journal_len);
        res.undo_ms = tx.elapsedMs(m.io, u.t0_ns);
        const msg = std.fmt.bufPrint(&res.msg_buf, "Instant <1ms journal undo on {s} -> {s} ({d:.2} ms)", .{ ot.key.kind.name(), ot.label(), res.undo_ms }) catch "Undid open kernel";
        res.msg_len = @intCast(msg.len);
        m.state.mutex.lockUncancelable(m.io);
        res.tx_id = m.state.ledger.append(m.gpa, m.io, .{
            .ts_ms = st.nowMs(m.io),
            .action = .open_undo,
            .target_kind = .open,
            .target_id = u.target_id,
            .target_name = ot.key.kind.name(),
            .origin = "journal",
            .dna = ot.label(),
            .code_sha256 = ot.active_sha256,
            .note = msg,
        });
        m.state.setActivityLocked(msg);
        m.state.pushEventLocked(.reset, 0, ot.key.kind.name(), ot.label(), 0, ot.baseline_us, ot.active_us, ot.gain_pct, true, msg);
        m.state.mutex.unlock(m.io);
        return res;
    }

    if (u.target_id == 0) {
        pol.copyTrunc(&res.msg_buf, &res.msg_len, "Invalid shape_id");
        return res;
    }
    const idx = u.target_id - 1;
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    const sl = m.slotByShapeIdx(idx) orelse {
        pol.copyTrunc(&res.msg_buf, &res.msg_len, "shape_id not found");
        return res;
    };
    const prev = sl.journal.pop() orelse {
        pol.copyTrunc(&res.msg_buf, &res.msg_len, "Journal stack empty; already at baseline");
        return res;
    };
    if (sl.evolved) |*cur| {
        if (residency) |r| mtl.resident.fields.apply(cur, r, false);
        cur.deinit();
    }
    sl.evolved = prev.projection;
    @import("widen.zig").restored(sl);
    sl.witness_calls.store(0, .monotonic);

    if (idx < m.state.shape_count) {
        const rec = &m.state.shapes[idx];
        if (rec.active_source) |old_src| m.gpa.free(old_src);
        rec.active_source = prev.source;
        rec.active_genome = prev.genome;
        rec.code_sha256 = prev.code_sha256;
        rec.tx_id = prev.tx_id;
        rec.active_us = if (prev.us > 0) prev.us else rec.baseline_us;
        rec.gain_pct = prev.gain_pct;
        rec.active_tgem_bytes = if (prev.tgem_bytes > 0) prev.tgem_bytes else rec.base_tgem_bytes;
        rec.active_max_threads = if (prev.max_threads > 0) prev.max_threads else rec.base_max_threads;
        rec.bit_exact = prev.bit_exact;
        rec.custom = prev.custom;
        rec.custom_label_buf = prev.dna_buf;
        rec.custom_label_len = prev.dna_len;
        rec.journal_depth = @intCast(sl.journal.len);
        rec.witness_calls = 0;
        @import("widen.zig").publishLocked(rec, sl);
        if (sl.evolved == null) {
            rec.promotions = 0;
            rec.state = .optimal;
        }
        res.ok = true;
        res.restored_tx_id = prev.tx_id;
        res.restored_sha256 = rec.code_sha256;
        const rdna = if (prev.dna_len > 0) prev.dna() else "BASELINE";
        pol.copyTrunc(&res.restored_dna_buf, &res.restored_dna_len, rdna);
        res.journal_depth = @intCast(sl.journal.len);
        res.undo_ms = tx.elapsedMs(m.io, u.t0_ns);
        const msg = std.fmt.bufPrint(&res.msg_buf, "Instant journal undo on {s} -> {s} ({d:.2} ms, zero recompile)", .{ rec.role(), rdna, res.undo_ms }) catch "Undid pathway";
        res.msg_len = @intCast(msg.len);
        res.tx_id = m.state.ledger.append(m.gpa, m.io, .{
            .ts_ms = st.nowMs(m.io),
            .action = .uninstall,
            .target_kind = .matmul,
            .target_id = u.target_id,
            .target_name = rec.role(),
            .origin = "journal",
            .dna = rdna,
            .code_sha256 = rec.code_sha256,
            .baseline_us = rec.baseline_us,
            .candidate_us = rec.active_us,
            .gain_pct = rec.gain_pct,
            .tgem_bytes = rec.active_tgem_bytes,
            .occ = rec.active_max_threads,
            .note = msg,
        });
        m.state.setActivityLocked(msg);
        m.state.pushEventLocked(.reset, u.target_id, rec.role(), rdna, 0, rec.baseline_us, rec.active_us, rec.gain_pct, rec.bit_exact, msg);
        m.state.saveCacheLocked();
    }
    return res;
}
