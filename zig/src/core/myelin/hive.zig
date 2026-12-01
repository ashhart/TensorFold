//! Proof-Carrying Kernel Genome (PCKG v1) exporter for the Global Myelin Hive.
const std = @import("std");
const bench = @import("bench.zig");
const codegen = @import("codegen.zig");
const pol = @import("policy.zig");
const st = @import("state.zig");
const rc = @import("receipts.zig");
const bg = @import("block_graph.zig");
const fus = @import("fusion.zig");
const rt = @import("runtime.zig");
const Allocator = std.mem.Allocator;

/// Renders the auto-constructed Day-0 Declarative Block Graph + live GPU profile + fusion plans.
pub fn graphJson(m: *rt.Myelin, a: Allocator) ![]u8 {
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    return bg.renderGraphJson(&m.state.block_graph, &m.state.model_profile, a);
}

/// Auto-constructs a Day-0 Declarative Block Graph for ANY local Hugging Face checkpoint directory on disk.
pub fn inspectGraphDirJson(m: *rt.Myelin, a: Allocator, dir: []const u8) ![]u8 {
    if (dir.len > 0) return a.dupe(u8, "{\"valid\":false,\"error\":\"graph/inspect reads the served model only\"}");
    const graph = bg.buildFromCheckpoint(a, m.io, m.state.block_graph.sourceDir()) catch |err| {
        return std.fmt.allocPrint(a, "{{\"valid\":false,\"error\":\"{s}\"}}", .{@errorName(err)});
    };
    const empty_prof: @import("open_kernels.zig").ModelProfile = .{};
    return bg.renderGraphJson(&graph, &empty_prof, a);
}

/// Runs a real Metal 4 Fusion Megakernel vs Day-0 Block Oracle 0-ULP GPU verification and logs a hash-chained receipt.
pub fn runFusionJson(m: *rt.Myelin, a: Allocator, pass_name: []const u8, width_override: u32) ![]u8 {
    const pass = fus.FusionPass.fromName(pass_name) orelse {
        return a.dupe(u8, "{\"ok\":false,\"error\":\"unknown fusion pass (expected fuse_add_norm_xs or fuse_silu_mul_xs)\"}");
    };
    m.state.mutex.lockUncancelable(m.io);
    const default_w: u32 = switch (pass) {
        .fuse_add_norm_xs => if (m.state.block_graph.hidden > 0) m.state.block_graph.hidden else 5120,
        .fuse_silu_mul_xs => if (m.state.block_graph.intermediate > 0) m.state.block_graph.intermediate else 17408,
    };
    m.state.mutex.unlock(m.io);
    const width = if (width_override >= 64 and width_override % 64 == 0) width_override else default_w;

    const q = m.device.queue() catch |err| {
        return std.fmt.allocPrint(a, "{{\"ok\":false,\"error\":\"queue init failed: {s}\"}}", .{@errorName(err)});
    };
    defer q.deinit();
    var proof = fus.runFusionProof(m.gpa, m.io, m.device, q, pass, width) catch |err| {
        return std.fmt.allocPrint(a, "{{\"ok\":false,\"error\":\"fusion proof failed: {s}\"}}", .{@errorName(err)});
    };
    defer proof.deinit(m.gpa);

    m.state.mutex.lockUncancelable(m.io);
    m.state.block_graph.markFusionVerified(proof.pass_id, proof.oracle_us, proof.fused_us, proof.gain_pct, proof.bit_exact);
    proof.tx_id = m.state.ledger.append(m.gpa, m.io, .{
        .ts_ms = st.nowMs(m.io),
        .action = if (proof.ok and proof.bit_exact) .open_install else .reject,
        .target_kind = .open,
        .target_id = @backingInt(pass) + 1,
        .target_name = proof.pass_id,
        .origin = "fusion",
        .dna = if (proof.bit_exact) "fused-equal" else "fused-differs",
        .code_sha256 = proof.code_sha256,
        .compile_ms = proof.compile_ms,
        .baseline_us = proof.oracle_us,
        .candidate_us = proof.fused_us,
        .gain_pct = proof.gain_pct,
        .bit_exact = proof.bit_exact,
        .tgem_bytes = proof.fused_tgem,
        .occ = proof.fused_occ,
        .note = proof.note_buf[0..proof.note_len],
    });
    m.state.setActivityLocked(proof.note_buf[0..proof.note_len]);
    m.state.pushEventLocked(.promoted, 0, proof.pass_id, "fused-equal", proof.compile_ms, proof.oracle_us, proof.fused_us, proof.gain_pct, proof.bit_exact, proof.note_buf[0..proof.note_len]);
    m.state.mutex.unlock(m.io);
    return fus.renderProofJson(a, &proof);
}

/// Normalizes a hardware chip name into a canonical Hive partition key (e.g., "apple-m5-max").
pub fn normalizeChip(buf: []u8, raw: []const u8) []const u8 {
    var len: usize = 0;
    var prev_dash = true;
    for (raw) |c| {
        if (len >= buf.len) break;
        if (std.ascii.isAlphanumeric(c)) {
            buf[len] = std.ascii.toLower(c);
            len += 1;
            prev_dash = false;
        } else if (!prev_dash) {
            buf[len] = '-';
            len += 1;
            prev_dash = true;
        }
    }
    while (len > 0 and buf[len - 1] == '-') len -= 1;
    return if (len > 0) buf[0..len] else "unknown-chip";
}

/// Exports a locally proven evolved matmul or open kernel as a cryptographically bound PCKG v1 JSON bundle.
pub fn exportPckgJson(m: *rt.Myelin, a: Allocator, shape_id: u32, open_id: u32) !?[]u8 {
    var chip_norm_buf: [64]u8 = undefined;
    m.state.mutex.lockUncancelable(m.io);
    const chip = m.state.policy.chip();
    const chip_gbs = m.state.policy.chip_gbs;
    const chip_tflops = m.state.policy.chip_tflops;
    const arch_str = if (m.state.block_graph.valid) m.state.block_graph.modelType() else "unknown"; // never the local folder's name
    const head_hash = m.state.ledger.head_hash;
    var chip_copy: [64]u8 = @splat(0);
    var chip_len: u8 = 0;
    pol.copyTrunc(&chip_copy, &chip_len, chip);
    var arch_copy: [64]u8 = @splat(0);
    var arch_len: u8 = 0;
    pol.copyTrunc(&arch_copy, &arch_len, arch_str);
    m.state.mutex.unlock(m.io);

    const chip_s = chip_copy[0..chip_len];
    const arch_s = arch_copy[0..arch_len];
    const chip_norm = normalizeChip(&chip_norm_buf, chip_s);

    if (open_id > 0) {
        return exportOpenPckg(m, a, open_id, chip_s, chip_norm, chip_gbs, chip_tflops, arch_s, head_hash);
    }
    return exportMatmulPckg(m, a, shape_id, chip_s, chip_norm, chip_gbs, chip_tflops, arch_s, head_hash);
}

fn exportMatmulPckg(
    m: *rt.Myelin,
    a: Allocator,
    shape_id: u32,
    chip_s: []const u8,
    chip_norm: []const u8,
    chip_gbs: f64,
    chip_tflops: f64,
    arch_s: []const u8,
    head_hash: [64]u8,
) !?[]u8 {
    m.state.mutex.lockUncancelable(m.io);
    defer m.state.mutex.unlock(m.io);
    var found_idx: ?usize = null;
    for (m.state.shapes[0..m.state.shape_count], 0..) |s, i| if (s.id == shape_id) {
        found_idx = i;
        break;
    };
    const idx = found_idx orelse return null;
    const s = &m.state.shapes[idx];
    var src_owned: ?[]u8 = null;
    defer if (src_owned) |so| a.free(so);
    const src = s.active_source orelse blk: {
        var ranges: [2][2]usize = undefined;
        const layout = bench.layoutFor(s.key, s.active_genome, &ranges);
        src_owned = try codegen.emitRegKernel(a, layout, s.active_genome);
        break :blk src_owned.?;
    };
    const code_sha = rc.sha256Hex(src);
    var dbuf: [48]u8 = undefined;
    const dna = if (s.custom and s.custom_label_len > 0) s.customLabel() else s.active_genome.formatDna(&dbuf);

    var sig_buf: [160]u8 = undefined;
    const sig = std.fmt.bufPrint(&sig_buf, "{s}|{s}|matmul|{s}|{s}|{d}x{d}|q{d}g{d}|sk{d}|{s}", .{
        chip_norm, arch_s, s.role(), @tagName(s.key.phase), s.key.n, s.key.k, s.key.bits, s.key.group, s.key.sk, code_sha,
    }) catch code_sha[0..];
    const gid_full = rc.sha256Hex(sig);
    const receipt_hash = findReceiptHash(&m.state.ledger, s.tx_id) orelse head_hash;
    const bundle_sha = computeBundleSha(chip_norm, arch_s, "matmul", s.role(), dna, code_sha, receipt_hash, s.gain_pct, s.bit_exact);

    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"schema\":\"myelin.pckg.v1\",\"genome_id\":\"{s}\",\"published_at\":{d},\"hardware\":{{\"chip\":", .{
        gid_full[0..24], st.nowMs(m.io),
    });
    try pol.writeJsonString(o, chip_s);
    try o.print(",\"chip_norm\":\"{s}\",\"backend\":\"metal4\",\"bandwidth_gbs\":{d:.1},\"tflops\":{d:.1}}},\"target\":{{\"kind\":\"matmul\",\"shape_id\":{d},\"arch\":", .{
        chip_norm, chip_gbs, chip_tflops, s.id,
    });
    try pol.writeJsonString(o, arch_s);
    try o.writeAll(",\"role\":");
    try pol.writeJsonString(o, s.role());
    try o.print(",\"phase\":\"{s}\",\"n\":{d},\"k\":{d},\"bits\":{d},\"group\":{d},\"sk\":{d},\"external_sums\":{},\"entry\":\"tf_lane_reg\"}},\"payload\":{{\"dna\":", .{
        @tagName(s.key.phase), s.key.n, s.key.k, s.key.bits, s.key.group, s.active_genome.effectiveSk(s.key), s.key.external_sums,
    });
    try pol.writeJsonString(o, dna);
    try o.print(",\"row_mult\":{d},\"tile_mult\":{d},\"sg_m\":{d},\"compact_m1\":{},\"inline_sums\":{},\"code_sha256\":\"{s}\",\"source\":", .{
        s.active_genome.rowBlocks(), s.active_genome.tn, s.active_genome.sg_m, s.active_genome.compact_m1, s.active_genome.inline_sums, code_sha,
    });
    try pol.writeJsonString(o, src);
    try o.print("}},\"proof\":{{\"bit_exact\":{},\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"base_tgem\":{d},\"active_tgem\":{d},\"base_occ\":{d},\"active_occ\":{d},\"witness_calls\":{d},\"receipt_tx_id\":{d},\"receipt_hash\":\"{s}\",\"bundle_sha256\":\"{s}\"}}}}", .{
        s.bit_exact,        s.baseline_us,        s.active_us,     s.gain_pct, s.base_tgem_bytes, s.active_tgem_bytes,
        s.base_max_threads, s.active_max_threads, s.witness_calls, s.tx_id,    receipt_hash,      bundle_sha,
    });
    return try w.toOwnedSlice();
}

fn exportOpenPckg(
    m: *rt.Myelin,
    a: Allocator,
    open_id: u32,
    chip_s: []const u8,
    chip_norm: []const u8,
    chip_gbs: f64,
    chip_tflops: f64,
    arch_s: []const u8,
    head_hash: [64]u8,
) !?[]u8 {
    m.tx.open_mutex.lockUncancelable(m.io);
    defer m.tx.open_mutex.unlock(m.io);
    if (open_id == 0 or open_id > m.tx.open_count) return null;
    const ot = &m.tx.open_targets[open_id - 1];
    const src = ot.active_source orelse ot.baseline_source orelse return null;
    const code_sha = rc.sha256Hex(src);
    var sig_buf: [160]u8 = undefined;
    const sig = std.fmt.bufPrint(&sig_buf, "{s}|{s}|open|{s}|{d}x{d}|{s}", .{
        chip_norm, arch_s, ot.key.kind.name(), ot.key.k, ot.key.n, code_sha,
    }) catch code_sha[0..];
    const gid_full = rc.sha256Hex(sig);
    const bundle_sha = computeBundleSha(chip_norm, arch_s, "open", ot.key.kind.name(), ot.label(), code_sha, head_hash, ot.gain_pct, ot.bit_exact);

    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"schema\":\"myelin.pckg.v1\",\"genome_id\":\"{s}\",\"published_at\":{d},\"hardware\":{{\"chip\":", .{
        gid_full[0..24], st.nowMs(m.io),
    });
    try pol.writeJsonString(o, chip_s);
    try o.print(",\"chip_norm\":\"{s}\",\"backend\":\"metal4\",\"bandwidth_gbs\":{d:.1},\"tflops\":{d:.1}}},\"target\":{{\"kind\":\"open\",\"open_id\":{d},\"arch\":", .{
        chip_norm, chip_gbs, chip_tflops, ot.id,
    });
    try pol.writeJsonString(o, arch_s);
    try o.print(",\"role\":\"{s}\",\"k\":{d},\"n\":{d},\"xs\":{},\"entry\":\"{s}\"}},\"payload\":{{\"dna\":", .{
        ot.key.kind.name(), ot.key.k, ot.key.n, ot.key.xs, ot.key.kind.entryName(),
    });
    try pol.writeJsonString(o, ot.label());
    try o.print(",\"code_sha256\":\"{s}\",\"source\":", .{code_sha});
    try pol.writeJsonString(o, src);
    try o.print("}},\"proof\":{{\"bit_exact\":{},\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"gain_pct\":{d:.2},\"base_tgem\":{d},\"active_tgem\":{d},\"base_occ\":{d},\"active_occ\":{d},\"witness_calls\":{d},\"receipt_tx_id\":{d},\"receipt_hash\":\"{s}\",\"bundle_sha256\":\"{s}\"}}}}", .{
        ot.bit_exact, ot.baseline_us, ot.active_us,                      ot.gain_pct, ot.base_tgem, ot.active_tgem,
        ot.base_occ,  ot.active_occ,  ot.witness_calls.load(.monotonic), ot.tx_id,    head_hash,    bundle_sha,
    });
    return try w.toOwnedSlice();
}

fn findReceiptHash(l: *const rc.Ledger, tx_id: u64) ?[64]u8 {
    if (tx_id == 0) return null;
    for (l.items[0..l.count]) |rec| if (rec.tx_id == tx_id) return rec.hash;
    return null;
}

pub fn computeBundleSha(
    chip_norm: []const u8,
    arch_s: []const u8,
    kind: []const u8,
    role: []const u8,
    dna: []const u8,
    code_sha: [64]u8,
    receipt_hash: [64]u8,
    gain_pct: f64,
    bit_exact: bool,
) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("myelin.pckg.v1|");
    h.update(chip_norm);
    h.update("|");
    h.update(arch_s);
    h.update("|");
    h.update(kind);
    h.update("|");
    h.update(role);
    h.update("|");
    h.update(dna);
    h.update("|");
    h.update(&code_sha);
    h.update("|");
    h.update(&receipt_hash);
    var tb: [64]u8 = undefined;
    const tail = std.fmt.bufPrint(&tb, "|{d:.2}|{}", .{ gain_pct, bit_exact }) catch "";
    h.update(tail);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

test "normalizeChip produces canonical Myelin Hive partition keys" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("apple-m5-max", normalizeChip(&buf, "Apple M5 Max"));
    try std.testing.expectEqualStrings("nvidia-rtx-5090", normalizeChip(&buf, "NVIDIA RTX 5090"));
}
