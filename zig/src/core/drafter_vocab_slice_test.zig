//! Comprehensive host tests for drafter-only sliced vocabulary validation, projection parity, and exact verify.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const vs = @import("drafter_vocab_slice.zig");
const vp = @import("drafter_vocab_plan.zig");

fn buildRawSidecar(full_vocab: u32, flags: u32, ids: []const u32) ![]u8 {
    const out = try a.alloc(u8, vs.header_bytes + ids.len * 4);
    @memcpy(out[0..8], &vs.magic);
    std.mem.writeInt(u32, out[8..12], vs.format_version, .little);
    std.mem.writeInt(u32, out[12..16], flags, .little);
    std.mem.writeInt(u32, out[16..20], full_vocab, .little);
    std.mem.writeInt(u32, out[20..24], @intCast(ids.len), .little);
    for (ids, 0..) |id, i| std.mem.writeInt(u32, out[vs.header_bytes + i * 4 ..][0..4], id, .little);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(out[vs.header_bytes..], &digest, .{});
    @memcpy(out[24..56], &digest);
    return out;
}

fn mix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn keyedGumbel(seed: u64, pos: u64, tok: u32) f64 {
    const h = mix64(mix64(seed +% 0x9E3779B97F4A7C15) ^ (pos *% 0xD1B54A32D192ED03));
    const bits = mix64(h ^ @as(u64, tok));
    const u = @min((@as(f64, @floatFromInt(bits >> 11)) + 0.5) * 0x1p-53, 1.0 - 0x1p-53);
    return -@log(-@log(u));
}

fn syntheticRow(out: []u16, tag: u64) void {
    for (out, 0..) |*slot, i| {
        const b = mix64(tag ^ @as(u64, @intCast(i)));
        const raw: i32 = @as(i32, @intCast(b & 0xFF)) - 128;
        slot.* = vp.f32ToBf16(@as(f32, @floatFromInt(raw)) * 0.03125);
    }
}

test "drafter vocab slice: valid sorted and frequency-ranked sidecars roundtrip with exact bijection" {
    const sorted_ids = [_]u32{ 0, 3, 7, 15, 31, 63 };
    const s_bytes = try vs.encodeSidecar(a, 64, &sorted_ids, true);
    defer a.free(s_bytes);
    var s_slice = try vs.loadFromBytes(a, s_bytes, 64);
    defer s_slice.deinit();
    try t.expect(s_slice.isSorted());
    try t.expectEqual(@as(u32, 6), s_slice.len());
    try t.expectEqual(@as(u32, 32), try s_slice.paddedLen(32));
    for (sorted_ids, 0..) |full_id, idx| {
        try t.expectEqual(full_id, try s_slice.sliceToFull(@intCast(idx)));
        try t.expectEqual(@as(?u32, @intCast(idx)), s_slice.fullToSlice(full_id));
        try t.expect(s_slice.contains(full_id));
    }
    try t.expectEqual(@as(?u32, null), s_slice.fullToSlice(1));
    try t.expectEqual(@as(?u32, null), s_slice.fullToSlice(64));
    try t.expectError(error.InvalidSliceIndex, s_slice.sliceToFull(6));

    const freq_ids = [_]u32{ 42, 7, 63, 0, 19, 5 };
    const f_bytes = try vs.encodeSidecar(a, 64, &freq_ids, false);
    defer a.free(f_bytes);
    var f_slice = try vs.loadFromBytes(a, f_bytes, 64);
    defer f_slice.deinit();
    try t.expect(!f_slice.isSorted());
    for (freq_ids, 0..) |full_id, idx| {
        try t.expectEqual(full_id, try f_slice.sliceToFull(@intCast(idx)));
        try t.expectEqual(@as(?u32, @intCast(idx)), f_slice.fullToSlice(full_id));
    }
    try t.expect(!f_slice.contains(11));
}

test "drafter vocab slice: strict refusals on duplicate, out-of-range, empty, mismatch, and corrupt sidecars" {
    try t.expectError(error.EmptyVocabSlice, vs.fromIds(a, 64, &.{}));
    try t.expectError(error.DuplicateTokenId, vs.fromIds(a, 64, &.{ 5, 12, 5 }));
    try t.expectError(error.TokenOutOfRange, vs.fromIds(a, 64, &.{ 0, 64 }));
    try t.expectError(error.VocabSizeMismatch, vs.fromIds(a, 0, &.{0}));

    const dup_raw = try buildRawSidecar(64, 0, &.{ 10, 2, 10 });
    defer a.free(dup_raw);
    try t.expectError(error.DuplicateTokenId, vs.loadFromBytes(a, dup_raw, 64));

    const oor_raw = try buildRawSidecar(64, 0, &.{ 1, 64 });
    defer a.free(oor_raw);
    try t.expectError(error.TokenOutOfRange, vs.loadFromBytes(a, oor_raw, 64));

    const empty_raw = try buildRawSidecar(64, 0, &.{});
    defer a.free(empty_raw);
    try t.expectError(error.EmptyVocabSlice, vs.loadFromBytes(a, empty_raw, 64));

    const unsorted_flagged = try buildRawSidecar(64, vs.flag_sorted, &.{ 9, 3 });
    defer a.free(unsorted_flagged);
    try t.expectError(error.UnsortedSliceIds, vs.loadFromBytes(a, unsorted_flagged, 64));

    const valid = try vs.encodeSidecar(a, 64, &.{ 2, 4, 6 }, true);
    defer a.free(valid);
    try t.expectError(error.VocabSizeMismatch, vs.loadFromBytes(a, valid, 128));
    try t.expectError(error.VocabSizeMismatch, vs.loadFromBytes(a, valid, 0));
    try t.expectError(error.InvalidSliceHeader, vs.loadFromBytes(a, valid[0 .. valid.len - 1], 64));

    const bad_sha = try a.dupe(u8, valid);
    defer a.free(bad_sha);
    bad_sha[vs.header_bytes] ^= 0x01;
    try t.expectError(error.SliceChecksumMismatch, vs.loadFromBytes(a, bad_sha, 64));

    const bad_magic = try a.dupe(u8, valid);
    defer a.free(bad_magic);
    bad_magic[0] = 'X';
    try t.expectError(error.InvalidSliceHeader, vs.loadFromBytes(a, bad_magic, 64));

    const bad_ver = try a.dupe(u8, valid);
    defer a.free(bad_ver);
    std.mem.writeInt(u32, bad_ver[8..12], 99, .little);
    try t.expectError(error.InvalidSliceHeader, vs.loadFromBytes(a, bad_ver, 64));

    const bad_flags = try a.dupe(u8, valid);
    defer a.free(bad_flags);
    std.mem.writeInt(u32, bad_flags[12..16], 0x4, .little);
    try t.expectError(error.InvalidSliceHeader, vs.loadFromBytes(a, bad_flags, 64));

    const exceed = try buildRawSidecar(2, 0, &.{ 0, 1, 2 });
    defer a.free(exceed);
    try t.expectError(error.SliceExceedsVocab, vs.loadFromBytes(a, exceed, 2));
}

test "drafter vocab slice: Metal and CUDA head planner and sliced projection bit-equality vs full vocab" {
    const full_vocab: u32 = 96;
    const hidden: u32 = 32;
    const freq_ids = [_]u32{ 81, 14, 0, 55, 95, 23, 7, 62, 31, 44, 18, 90 };
    var slice = try vs.fromIds(a, full_vocab, &freq_ids);
    defer slice.deinit();

    const metal_plan = try vp.HeadPlan.plan(.metal, &slice, hidden, @as(usize, hidden) * 2, 32);
    const cuda_plan = try vp.HeadPlan.plan(.cuda, &slice, hidden, @as(usize, hidden) * 2, 16);
    try t.expectEqual(@as(u32, 32), metal_plan.padded_rows);
    try t.expectEqual(@as(u32, 16), cuda_plan.padded_rows);
    try t.expectEqual(@as(f64, 3.0), metal_plan.reductionRatio());
    try t.expectEqual(@as(f64, 6.0), cuda_plan.reductionRatio());

    const full_w = try a.alloc(u16, @as(usize, full_vocab) * hidden);
    defer a.free(full_w);
    syntheticRow(full_w, 0x10203040);
    const sliced_w = try a.alloc(u16, @as(usize, metal_plan.padded_rows) * hidden);
    defer a.free(sliced_w);
    try vp.gatherBf16Rows(full_w, full_vocab, hidden, &slice, sliced_w, metal_plan.padded_rows);

    var h_vec: [hidden]u16 = undefined;
    syntheticRow(&h_vec, 0x55667788);
    const full_logits = try a.alloc(f32, full_vocab);
    defer a.free(full_logits);
    const sliced_logits = try a.alloc(f32, metal_plan.padded_rows);
    defer a.free(sliced_logits);
    vp.projectBf16F32(&h_vec, full_w, full_vocab, hidden, full_logits);
    vp.projectBf16F32(&h_vec, sliced_w, metal_plan.padded_rows, hidden, sliced_logits);

    for (freq_ids, 0..) |full_id, r| {
        try t.expectEqual(@as(u32, @bitCast(full_logits[full_id])), @as(u32, @bitCast(sliced_logits[r])));
    }
    for (slice.len()..metal_plan.padded_rows) |pad_r| {
        try t.expectEqual(@as(f32, 0.0), sliced_logits[pad_r]);
    }

    // All real logits negative while padded tail is 0.0: argmax and top-k must ignore padded rows.
    var neg_logits: [32]f32 = @splat(0.0);
    for (0..slice.len()) |r| neg_logits[r] = -10.0 + @as(f32, @floatFromInt(r)) * 0.25;
    const best_full = try vp.remapArgmaxF32(&slice, &neg_logits);
    try t.expectEqual(freq_ids[freq_ids.len - 1], best_full);
    var top_ids: [4]u32 = undefined;
    var top_vals: [4]f32 = undefined;
    const taken = try vp.remapTopKF32(&slice, &neg_logits, 4, &top_ids, &top_vals);
    try t.expectEqual(@as(usize, 4), taken);
    try t.expectEqual(freq_ids[11], top_ids[0]);
    try t.expectEqual(freq_ids[10], top_ids[1]);
    try t.expectEqual(freq_ids[9], top_ids[2]);
    try t.expectEqual(freq_ids[8], top_ids[3]);

    neg_logits[3] = std.math.nan(f32);
    try t.expectError(error.NonFiniteDraftLogit, vp.remapArgmaxF32(&slice, &neg_logits));
}

test "drafter vocab slice: greedy and coupled-sampled full-vocab verify stay bit-exact with out-of-slice tokens" {
    const full_vocab: u32 = 64;
    const hidden: u32 = 16;
    const slice_ids = [_]u32{ 2, 5, 9, 14, 18, 22, 27, 33, 38, 41, 47, 52 };
    var slice = try vs.fromIds(a, full_vocab, &slice_ids);
    defer slice.deinit();

    const full_w = try a.alloc(u16, @as(usize, full_vocab) * hidden);
    defer a.free(full_w);
    syntheticRow(full_w, 0xA1B2C3D4);
    const sliced_w = try a.alloc(u16, @as(usize, slice.len()) * hidden);
    defer a.free(sliced_w);
    try vp.gatherBf16Rows(full_w, full_vocab, hidden, &slice, sliced_w, slice.len());

    // Run both greedy (temp == 0) and coupled sampled (temp == 0.8) multi-round verification.
    for ([_]f64{ 0.0, 0.8 }) |temp| {
        const total_steps: usize = 14;
        var plain_tokens: [total_steps]u32 = undefined;
        var full_logits: [full_vocab]f32 = undefined;
        var saw_out_of_slice = false;
        for (0..total_steps) |step| {
            var h_vec: [hidden]u16 = undefined;
            syntheticRow(&h_vec, 0x7000 + step);
            vp.projectBf16F32(&h_vec, full_w, full_vocab, hidden, &full_logits);
            // Force out-of-slice winners on steps 2, 6, and 11 (covering reject-middle and bonus positions).
            if (step == 2 or step == 6 or step == 11) full_logits[61] = 12.0;
            if (step == 0 or step == 1 or step == 4 or step == 5) full_logits[slice_ids[3]] = 12.0;
            var best_id: u32 = 0;
            var best_score: f64 = -std.math.inf(f64);
            for (full_logits, 0..) |l, i| {
                const score: f64 = if (temp == 0.0) @as(f64, l) else @as(f64, l) / temp + keyedGumbel(909, step + 1, @intCast(i));
                if (score > best_score) {
                    best_score = score;
                    best_id = @intCast(i);
                }
            }
            plain_tokens[step] = best_id;
            if (!slice.contains(best_id)) saw_out_of_slice = true;
        }
        try t.expect(saw_out_of_slice);

        var spec_tokens: [total_steps]u32 = undefined;
        var emitted: usize = 0;
        var any_oos_emitted = false;
        while (emitted < total_steps) {
            const rem = total_steps - emitted;
            const d_count = @min(@as(usize, 3), rem - 1);
            var draft_ids: [3]u32 = undefined;
            var sliced_logits: [slice_ids.len]f32 = undefined;
            for (0..d_count) |k| {
                var h_vec: [hidden]u16 = undefined;
                syntheticRow(&h_vec, 0x7000 + emitted + k);
                vp.projectBf16F32(&h_vec, sliced_w, slice.len(), hidden, &sliced_logits);
                if (emitted + k == 0 or emitted + k == 1 or emitted + k == 4 or emitted + k == 5) sliced_logits[3] = 12.0;
                if (temp == 0.0) {
                    draft_ids[k] = try vp.remapArgmaxF32(&slice, &sliced_logits);
                } else {
                    var best_full: u32 = slice.ids[0];
                    var best_s: f64 = -std.math.inf(f64);
                    for (sliced_logits, 0..) |l, si| {
                        const fid = slice.ids[si];
                        const sc = @as(f64, l) / temp + keyedGumbel(909, emitted + k + 1, fid);
                        if (sc > best_s) {
                            best_s = sc;
                            best_full = fid;
                        }
                    }
                    draft_ids[k] = best_full;
                }
            }
            var committed: [4]u32 = undefined;
            const res = try vp.verifyExactSequence(plain_tokens[emitted .. emitted + d_count + 1], draft_ids[0..d_count], &slice, &committed);
            if (res.out_of_slice_emitted) any_oos_emitted = true;
            for (0..res.committed) |k| {
                spec_tokens[emitted] = committed[k];
                emitted += 1;
            }
        }
        try t.expect(any_oos_emitted);
        try t.expectEqualSlices(u32, &plain_tokens, &spec_tokens);
    }
}

test "drafter vocab slice: exact speculative rejection preserves full target distribution with q=0 out of slice" {
    const full_vocab: u32 = 8;
    const slice_ids = [_]u32{ 1, 3, 6 };
    var slice = try vs.fromIds(a, full_vocab, &slice_ids);
    defer slice.deinit();

    const p = [_]f64{ 0.12, 0.25, 0.08, 0.15, 0.05, 0.10, 0.20, 0.05 };
    const q = [_]f64{ 0.50, 0.30, 0.20 };
    var marginal: [full_vocab]f64 = undefined;
    try vp.exactMarginalDistribution(&p, &slice, &q, &marginal);
    for (p, marginal) |want, got| {
        try t.expectApproxEqAbs(want, got, 1e-15);
    }

    const acc = try vp.verifyRejectionStep(&p, &slice, &q, 6, 0.5, 0.5);
    try t.expect(acc.accepted);
    try t.expectEqual(@as(u32, 6), acc.token);
    try t.expect(!acc.out_of_slice);

    const rej_oos = try vp.verifyRejectionStep(&p, &slice, &q, 1, 0.99, 0.10);
    try t.expect(!rej_oos.accepted);
    try t.expectEqual(@as(u32, 0), rej_oos.token);
    try t.expect(rej_oos.out_of_slice);
}

test "drafter vocab slice: default-off switch stays null when unset" {
    try t.expectEqual(@as(?[]const u8, null), try vs.readConfiguredPath());
}

test "drafter vocab slice: unset, blank and exactly 0 disable the reader, so 0 opens no sidecar and allocates nothing" {
    for ([_]?[]const u8{ null, "", " ", "\t", "0" }) |raw| try t.expectEqual(@as(?[]const u8, null), try vs.configuredPath(raw));
    for ([_][]const u8{ "00", "0.tfdvsl", "slices/0", "slices/top32k.tfdvsl" }) |raw| try t.expectEqualStrings(raw, (try vs.configuredPath(raw)).?);
    try t.expectError(error.InvalidEnvironment, vs.configuredPath("bad\npath"));
    const env = @import("sys").env;
    defer _ = env.unsetenv(vs.switch_name);
    _ = env.setenv(vs.switch_name, "0", 1);
    try t.expectEqual(@as(?[]const u8, null), try vs.readConfiguredPath());
    var nothing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expect(try vs.openConfigured(nothing.allocator(), t.io, 8) == null);
    try t.expectEqual(@as(usize, 0), nothing.allocations);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const sidecar = try vs.encodeSidecar(t.allocator, 8, &.{ 1, 3, 5 }, true);
    defer t.allocator.free(sidecar);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "slice.tfdvsl", .data = sidecar });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const file = try std.fs.path.joinZ(t.allocator, &.{ dir, "slice.tfdvsl" });
    defer t.allocator.free(file);
    _ = env.setenv(vs.switch_name, file, 1);
    var slice = (try vs.openConfigured(t.allocator, t.io, 8)).?;
    defer slice.deinit();
    try t.expectEqual(@as(u32, 3), slice.len());
}
