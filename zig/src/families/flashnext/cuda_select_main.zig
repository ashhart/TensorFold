//! Compare TensorFold's QSA FP8 scorer/selector against fixtures from the pinned vLLM Qwen4 selector.

const std = @import("std");
const cuda = @import("cuda");
const selector = @import("flashnext").qsa_select;

const fixture = @import("cuda_qsa_fixture.zig");
const Case = fixture.Case;
const ReferenceManifest = fixture.ReferenceManifest;
const validateReferenceManifest = fixture.validateReferenceManifest;
const writeFixtureFile = fixture.writeFixtureFile;
const denseLogicalIds = fixture.denseLogicalIds;
const runTensorFoldAttention = fixture.runTensorFoldAttention;
const verifyReferenceFixtures = fixture.verifyReferenceFixtures;
const readAll = fixture.readAll;

fn int(bytes: []const u8, i: usize) i32 {
    return std.mem.readInt(i32, bytes[4 * i ..][0..4], .little);
}

fn float(bytes: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

fn lessThan(_: void, a: i32, b: i32) bool {
    return a < b;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or args.len > 3 or
        (args.len == 3 and !std.mem.eql(u8, args[2], "--replay-vllm-selector")))
    {
        std.debug.print("usage: flashnext-select <fixtures-dir> [--replay-vllm-selector]\n", .{});
        return 2;
    }
    const dir = args[1];
    const replay_vllm_selector = args.len == 3;
    const manifest_path = try std.fmt.allocPrint(gpa, "{s}/manifest.json", .{dir});
    defer gpa.free(manifest_path);
    const manifest_text: ?[]u8 = std.Io.Dir.cwd().readFileAlloc(
        io,
        manifest_path,
        gpa,
        .limited(1 << 20),
    ) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (manifest_text) |bytes| gpa.free(bytes);

    var parsed_manifest: ?std.json.Parsed(ReferenceManifest) = null;
    defer if (parsed_manifest) |*parsed| parsed.deinit();
    var parsed_cases: ?std.json.Parsed([]Case) = null;
    defer if (parsed_cases) |*parsed| parsed.deinit();
    var cases: []Case = undefined;
    if (manifest_text) |text| {
        parsed_manifest = try std.json.parseFromSlice(ReferenceManifest, gpa, text, .{ .ignore_unknown_fields = true });
        try validateReferenceManifest(parsed_manifest.?.value);
        try verifyReferenceFixtures(gpa, io, dir, parsed_manifest.?.value);
        cases = parsed_manifest.?.value.cases;
    } else {
        const index = try std.fmt.allocPrint(gpa, "{s}/cases.json", .{dir});
        defer gpa.free(index);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, index, gpa, .limited(1 << 20));
        defer gpa.free(text);
        parsed_cases = try std.json.parseFromSlice([]Case, gpa, text, .{ .ignore_unknown_fields = true });
        cases = parsed_cases.?.value;
        // Keep the older synthetic selector fixtures usable, but never treat an unpinned QSA case as vLLM evidence.
        for (cases) |c| if (c.qsa) return error.MissingReferenceManifest;
    }

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var module = try cuda.Module.load(&driver, cuda.kernels.flashnext_batch);
    defer module.unload();
    const select = try module.function("fn_qsa_select");
    var attn_module: ?cuda.Module = null;
    defer if (attn_module) |*m| m.unload();
    var score_fn: ?cuda.Function = null;
    var attention_fn: ?cuda.Function = null;

    var failed = false;
    var has_qsa = false;
    for (cases) |c| has_qsa = has_qsa or c.qsa;
    if (has_qsa) {
        attn_module = try cuda.Module.load(&driver, cuda.kernels.flashnext_attn);
        const convert = try attn_module.?.function("fn_qsa_fp8_convert_test");
        attention_fn = try attn_module.?.function("fn_attn_fused_paged");
        const bf16_hash = if (parsed_manifest) |parsed| parsed.value.bf16_exhaustive_sha256 else null;
        const fp8_hash = if (parsed_manifest) |parsed| parsed.value.fp8_exhaustive_sha256 else null;
        const bf16 = try readAll(gpa, io, dir, "bf16_exhaustive", "bin", 65_536 * 2, bf16_hash);
        defer gpa.free(bf16);
        const expected = try readAll(gpa, io, dir, "fp8_exhaustive", "bin", 65_536, fp8_hash);
        defer gpa.free(expected);
        var input_b = try cuda.DeviceBuffer.fromHost(&driver, bf16);
        defer input_b.free();
        var output_b = try cuda.DeviceBuffer.alloc(&driver, expected.len);
        defer output_b.free();
        var convert_args: cuda.Args = .{};
        convert_args.add(input_b.ptr);
        convert_args.add(output_b.ptr);
        convert_args.add(@as(c_int, 65_536));
        try cuda.launch.launch(convert, .{ .grid = .{ .x = 256 }, .block = .{ .x = 256 } }, stream, &convert_args);
        try stream.synchronize();
        const got = try gpa.alloc(u8, expected.len);
        defer gpa.free(got);
        try output_b.download(0, got);
        const mismatches = if (std.mem.eql(u8, got, expected)) 0 else blk: {
            var n: usize = 0;
            for (got, expected) |a, b| if (a != b) {
                n += 1;
            };
            break :blk n;
        };
        std.debug.print("BF16->E4M3FN exhaustive conversion: {d}/65536 mismatches\n", .{mismatches});
        if (mismatches != 0) failed = true;
    }
    for (cases) |c| {
        const hashes = c.fixture_sha256;
        const scores_hash = if (hashes) |h| h.scores else null;
        const ids_hash = if (hashes) |h| h.ids else null;
        const nk_hash = if (hashes) |h| h.nk else null;
        const sparse_hash = if (hashes) |h| h.sparse else null;
        const scores = try readAll(gpa, io, dir, c.name, "scores", c.rows * c.nb * 4, scores_hash);
        defer gpa.free(scores);
        const want_ids = try readAll(gpa, io, dir, c.name, "ids", c.rows * c.idw * 4, ids_hash);
        defer gpa.free(want_ids);
        const want_nk = try readAll(gpa, io, dir, c.name, "nk", c.rows * 4, nk_hash);
        defer gpa.free(want_nk);
        const want_sp = try readAll(gpa, io, dir, c.name, "sparse", c.rows * 4, sparse_hash);
        defer gpa.free(want_sp);

        var sc_b: ?cuda.DeviceBuffer = null;
        defer if (sc_b) |*b| b.free();
        var pos_b = try cuda.DeviceBuffer.fromHost(&driver, std.mem.asBytes(&c.pos0));
        defer pos_b.free();

        var q_b: ?cuda.DeviceBuffer = null;
        defer if (q_b) |*b| b.free();
        var pooled_b: ?cuda.DeviceBuffer = null;
        defer if (pooled_b) |*b| b.free();
        var tf_scores_b: ?cuda.DeviceBuffer = null;
        defer if (tf_scores_b) |*b| b.free();
        var got_scores: ?[]u8 = null;
        defer if (got_scores) |b| gpa.free(b);
        var select_scores: u64 = 0;
        var score_bad: usize = 0;
        var score_max_abs: f64 = 0;
        var score_max_rel: f64 = 0;
        if (c.qsa) {
            if (c.valid_candidates == 0 or c.valid_candidates > c.nb) return error.BadFixture;
            const query = try readAll(gpa, io, dir, c.name, "query", c.rows * 4 * 128, hashes.?.query);
            defer gpa.free(query);
            const pooled = try readAll(gpa, io, dir, c.name, "pooled", c.valid_candidates * 128, hashes.?.pooled);
            defer gpa.free(pooled);
            q_b = try cuda.DeviceBuffer.fromHost(&driver, query);
            pooled_b = try cuda.DeviceBuffer.fromHost(&driver, pooled);
            tf_scores_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * c.nb * 4);
            try tf_scores_b.?.fill8(0xff, stream.handle);
            if (score_fn == null) score_fn = try attn_module.?.function("fn_qsa_scores_tile_fp8");
            var score_args: cuda.Args = .{};
            score_args.add(q_b.?.ptr);
            score_args.add(pooled_b.?.ptr);
            score_args.add(pos_b.ptr);
            score_args.add(tf_scores_b.?.ptr);
            score_args.add(@as(c_int, @intCast(c.nb)));
            score_args.add(@as(c_int, 4));
            // TOP=0 exposes dense scores for the four comparisons.
            score_args.add(@as(c_int, if (c.valid_candidates <= 512) 0 else 512));
            score_args.add(@as(c_int, @intCast(c.rows)));
            try cuda.launch.launch(score_fn.?, .{ .grid = .{ .x = @intCast((c.rows + 7) / 8), .y = @intCast((c.valid_candidates + 255) / 256) }, .block = .{ .x = 256 } }, stream, &score_args);
            try stream.synchronize();

            got_scores = try gpa.alloc(u8, c.rows * c.nb * 4);
            try tf_scores_b.?.download(0, got_scores.?);
            for (0..c.rows) |r| for (0..c.valid_candidates) |b| {
                const i = r * c.nb + b;
                const expected = float(scores, i);
                const actual = float(got_scores.?, i);
                if (!std.math.isFinite(expected) or !std.math.isFinite(actual)) {
                    const same_nonfinite = (std.math.isNan(expected) and std.math.isNan(actual)) or expected == actual;
                    if (!same_nonfinite) score_bad += 1;
                    continue;
                }
                const abs_error = @abs(@as(f64, actual) - @as(f64, expected));
                const rel_error = abs_error / @max(1.0, @abs(@as(f64, expected)));
                score_max_abs = @max(score_max_abs, abs_error);
                score_max_rel = @max(score_max_rel, rel_error);
                if (abs_error > 1e-3 * @max(1.0, @abs(@as(f64, expected)))) score_bad += 1;
            };
            select_scores = tf_scores_b.?.ptr;
        } else {
            sc_b = try cuda.DeviceBuffer.fromHost(&driver, scores);
            select_scores = sc_b.?.ptr;
        }

        var ids_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * c.idw * 4);
        defer ids_b.free();
        try ids_b.fill8(0xFF, stream.handle);
        var nk_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * 4);
        defer nk_b.free();
        var sp_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * 4);
        defer sp_b.free();
        var a: cuda.Args = .{};
        a.add(select_scores);
        a.add(pos_b.ptr);
        a.add(ids_b.ptr);
        a.add(nk_b.ptr);
        a.add(sp_b.ptr);
        a.add(@as(c_int, @intCast(c.nb)));
        a.add(@as(c_int, @intCast(c.idw)));
        a.add(@as(c_int, 512));
        a.add(@as(c_int, 4));
        const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
        var cluster_fn: ?cuda.Function = null;
        if (c.qsa) {
            cluster_fn = if (try driver.currentCapability() >= 90) try module.function("fn_qsa_select_cl") else null;
            const pass = .{
                .seq = .{ .scores = select_scores },
                .k = .{ .select = select, .select_cl = cluster_fn, .pdl = false },
                .stream = stream,
            };
            try selector.run(pass, c.rows, c.context_tokens, pos_b.ptr, ids_b.ptr, nk_b.ptr, sp_b.ptr, c.nb);
        } else try cuda.launch.launch(select, .{ .grid = .{ .x = @intCast(c.rows) }, .block = .{ .x = 1024 } }, stream, &a);
        try stream.synchronize();
        const us = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e3;
        const got_ids = try gpa.alloc(u8, c.rows * c.idw * 4);
        defer gpa.free(got_ids);
        const got_nk = try gpa.alloc(u8, c.rows * 4);
        defer gpa.free(got_nk);
        const got_sp = try gpa.alloc(u8, c.rows * 4);
        defer gpa.free(got_sp);
        try ids_b.download(0, got_ids);
        try nk_b.download(0, got_nk);
        try sp_b.download(0, got_sp);

        const dense = c.qsa and c.valid_candidates <= 512;
        var dense_ids: ?[]u8 = null;
        defer if (dense_ids) |bytes| gpa.free(bytes);
        const selector_ids = if (dense) blk: {
            dense_ids = try denseLogicalIds(gpa, c.idw, c.context_tokens);
            break :blk dense_ids.?;
        } else got_ids;

        var ref_score_selector_ids: ?[]u8 = null;
        defer if (ref_score_selector_ids) |b| gpa.free(b);
        var ref_score_selector_nk: ?[]u8 = null;
        defer if (ref_score_selector_nk) |b| gpa.free(b);
        var ref_score_selector_sp: ?[]u8 = null;
        defer if (ref_score_selector_sp) |b| gpa.free(b);
        if (c.qsa) {
            var ref_score_b = try cuda.DeviceBuffer.fromHost(&driver, scores);
            defer ref_score_b.free();
            var cross_ids_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * c.idw * 4);
            defer cross_ids_b.free();
            try cross_ids_b.fill8(0xFF, stream.handle);
            var cross_nk_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * 4);
            defer cross_nk_b.free();
            var cross_sp_b = try cuda.DeviceBuffer.alloc(&driver, c.rows * 4);
            defer cross_sp_b.free();
            const cross_pass = .{
                .seq = .{ .scores = ref_score_b.ptr },
                .k = .{ .select = select, .select_cl = cluster_fn, .pdl = false },
                .stream = stream,
            };
            try selector.run(cross_pass, c.rows, c.context_tokens, pos_b.ptr, cross_ids_b.ptr, cross_nk_b.ptr, cross_sp_b.ptr, c.nb);
            try stream.synchronize();
            ref_score_selector_ids = try gpa.alloc(u8, c.rows * c.idw * 4);
            ref_score_selector_nk = try gpa.alloc(u8, c.rows * 4);
            ref_score_selector_sp = try gpa.alloc(u8, c.rows * 4);
            try cross_ids_b.download(0, ref_score_selector_ids.?);
            try cross_nk_b.download(0, ref_score_selector_nk.?);
            try cross_sp_b.download(0, ref_score_selector_sp.?);
            if (dense) {
                gpa.free(ref_score_selector_ids.?);
                ref_score_selector_ids = try denseLogicalIds(gpa, c.idw, c.context_tokens);
            }
        }
        var bad: usize = score_bad;
        var sparse_rows: usize = 0;
        var membership_diffs: usize = 0;
        var exact_tie_diffs: usize = 0;
        var ordering_diffs: usize = 0;
        var expanded_diffs: usize = 0;
        var tail_diffs: usize = 0;
        var cutoff_score_diffs: usize = 0;
        var cutoff_tie_diffs: usize = 0;
        var nonfinite_diffs: usize = 0;
        var actual_cutoff_score: ?f32 = null;
        var actual_finite_cutoff: ?f32 = null;
        var actual_cutoff_ties: usize = 0;
        var actual_selected_cutoff_ties: usize = 0;
        var actual_nonfinite_candidates: usize = 0;
        var cutoff_stats: ?[]u8 = null;
        defer if (cutoff_stats) |b| gpa.free(b);
        if (c.qsa) {
            if (c.rows != 1 or c.idw < 512 * 4 or c.valid_candidates == 0) return error.BadFixture;
            const expected_nk = @as(i32, @intCast(512 * 4 + c.context_tokens % 4));
            const expected_sparse: i32 = if (c.valid_candidates > 512) 1 else 0;
            if (int(want_nk, 0) != expected_nk or int(want_sp, 0) != expected_sparse)
                return error.BadFixture;
            const expanded = try readAll(gpa, io, dir, c.name, "expanded", 2051 * 4, hashes.?.expanded);
            defer gpa.free(expanded);
            if (!std.mem.eql(u8, expanded, want_ids[0..expanded.len])) return error.BadExpansion;
            if (!dense) {
                cutoff_stats = try readAll(gpa, io, dir, c.name, "blocks", c.rows * 512 * 4, hashes.?.blocks);
            } else {
                var seen: [512]bool = @splat(false);
                for (0..c.valid_candidates) |i| {
                    const first = int(want_ids, i * 4);
                    const block = @divTrunc(first, 4);
                    if (block < 0 or block >= c.valid_candidates) return error.BadDenseFixture;
                    for (0..4) |j| if (int(want_ids, i * 4 + j) != block * 4 + @as(i32, @intCast(j)))
                        return error.BadExpansion;
                    const at: usize = @intCast(block);
                    if (seen[at]) return error.DuplicateDenseBlock;
                    seen[at] = true;
                }
                for (seen[0..c.valid_candidates]) |found| if (!found) return error.MissingDenseBlock;
            }
        }
        for (0..c.rows) |r| {
            const nk = int(want_nk, r);
            if (int(got_nk, r) != nk or int(got_sp, r) != int(want_sp, r)) {
                bad += 1;
                continue;
            }
            if (c.qsa and int(want_sp, r) == 0) {
                // Dense rows consume tokens in order and leave sparse IDs unwritten.
                var row_order_diffs: usize = 0;
                for (0..@as(usize, @intCast(nk))) |i| {
                    if (int(selector_ids, i) != int(want_ids, i)) {
                        ordering_diffs += 1;
                        expanded_diffs += 1;
                        row_order_diffs += 1;
                    }
                }
                if (row_order_diffs != 0) bad += 1;
                continue;
            }
            if (int(want_sp, r) == 0) continue;
            sparse_rows += 1;
            if (c.qsa) {
                var expected_blocks: [512]i32 = undefined;
                var actual_blocks: [512]i32 = undefined;
                var row_order_diffs: usize = 0;
                for (0..512) |i| {
                    expected_blocks[i] = int(cutoff_stats.?, r * 512 + i);
                    if (expected_blocks[i] < 0 or expected_blocks[i] >= c.valid_candidates) return error.BadFixture;
                    for (0..4) |j| if (int(want_ids, i * 4 + j) != expected_blocks[i] * 4 + @as(i32, @intCast(j)))
                        return error.BadExpansion;
                    const first = int(got_ids, r * c.idw + i * 4);
                    actual_blocks[i] = @divTrunc(first, 4);
                    if (actual_blocks[i] < 0 or actual_blocks[i] >= c.valid_candidates) return error.BadSelection;
                    for (0..4) |j| if (int(got_ids, r * c.idw + i * 4 + j) != actual_blocks[i] * 4 + @as(i32, @intCast(j))) {
                        bad += 1;
                        break;
                    };
                    if (actual_blocks[i] != expected_blocks[i]) {
                        ordering_diffs += 1;
                        row_order_diffs += 1;
                    }
                }
                // Token order must match even for identical sets.
                if (row_order_diffs != 0) bad += 1;
                for (0..(512 * 4)) |i| if (int(got_ids, r * c.idw + i) != int(want_ids, r * c.idw + i)) {
                    expanded_diffs += 1;
                };

                var selected_nan = false;
                var actual_cutoff: f32 = std.math.inf(f32);
                var finite_cutoff_value: f32 = std.math.inf(f32);
                for (actual_blocks) |block| {
                    const value = float(got_scores.?, r * c.nb + @as(usize, @intCast(block)));
                    if (std.math.isNan(value)) {
                        selected_nan = true;
                    } else {
                        actual_cutoff = @min(actual_cutoff, value);
                        if (std.math.isFinite(value)) finite_cutoff_value = @min(finite_cutoff_value, value);
                    }
                }
                if (selected_nan) actual_cutoff = std.math.nan(f32);
                actual_cutoff_score = actual_cutoff;
                actual_finite_cutoff = if (finite_cutoff_value == std.math.inf(f32)) null else finite_cutoff_value;

                var row_cutoff_ties: usize = 0;
                var row_selected_ties: usize = 0;
                var row_nonfinite_candidates: usize = 0;
                for (0..c.valid_candidates) |block| {
                    const value = float(got_scores.?, r * c.nb + block);
                    if (!std.math.isFinite(value)) {
                        row_nonfinite_candidates += 1;
                        if ((selected_nan and std.math.isNan(value)) or (!selected_nan and value == actual_cutoff)) row_cutoff_ties += 1;
                    } else if (!selected_nan and value == actual_cutoff) row_cutoff_ties += 1;
                }
                for (actual_blocks) |block| {
                    const value = float(got_scores.?, r * c.nb + @as(usize, @intCast(block)));
                    if (selected_nan) {
                        if (std.math.isNan(value)) row_selected_ties += 1;
                    } else if (value == actual_cutoff) row_selected_ties += 1;
                }
                actual_cutoff_ties += row_cutoff_ties;
                actual_selected_cutoff_ties += row_selected_ties;
                actual_nonfinite_candidates += row_nonfinite_candidates;
                if (c.cutoff_ties != row_cutoff_ties or c.selected_cutoff_ties != row_selected_ties) cutoff_tie_diffs += 1;
                if (c.nonfinite_candidate_count != row_nonfinite_candidates) nonfinite_diffs += 1;
                if (c.cutoff_is_nan) {
                    if (!std.math.isNan(actual_cutoff)) cutoff_score_diffs += 1;
                } else if (c.cutoff_score) |expected_cutoff| {
                    if (!std.math.isFinite(actual_cutoff) or @abs(@as(f64, actual_cutoff) - @as(f64, expected_cutoff)) > 1e-3 * @max(1.0, @abs(@as(f64, expected_cutoff)))) cutoff_score_diffs += 1;
                } else if (std.math.isFinite(actual_cutoff)) cutoff_score_diffs += 1;
                if (c.finite_cutoff_score) |expected_finite_cutoff| {
                    if (actual_finite_cutoff == null or @abs(@as(f64, actual_finite_cutoff.?) - @as(f64, expected_finite_cutoff)) > 1e-3 * @max(1.0, @abs(@as(f64, expected_finite_cutoff)))) cutoff_score_diffs += 1;
                }

                var expected_sorted = expected_blocks;
                var actual_sorted = actual_blocks;
                std.mem.sort(i32, &expected_sorted, {}, lessThan);
                std.mem.sort(i32, &actual_sorted, {}, lessThan);
                for (1..512) |i| {
                    if (expected_sorted[i - 1] == expected_sorted[i]) return error.BadFixture;
                    if (actual_sorted[i - 1] == actual_sorted[i]) return error.DuplicateSelection;
                }
                if (!std.mem.eql(i32, &expected_sorted, &actual_sorted)) {
                    membership_diffs += 1;
                    // Separate genuine cutoff ties from ranking errors without waiving the ticket's ID gate.
                    if (c.cutoff_score) |cutoff| {
                        var tied = true;
                        for ([_][512]i32{ expected_blocks, actual_blocks }, 0..) |blocks, side| {
                            const other = if (side == 0) &actual_blocks else &expected_blocks;
                            for (blocks) |block| {
                                if (std.mem.indexOfScalar(i32, other, block) != null) continue;
                                const b: usize = @intCast(block);
                                if (float(scores, b) != cutoff or float(got_scores.?, b) != actual_cutoff) tied = false;
                            }
                        }
                        if (tied) exact_tie_diffs += 1;
                    }
                    bad += 1;
                }
                const tail_count: usize = @intCast(nk - 512 * 4);
                for (0..tail_count) |j| {
                    const at = r * c.idw + 512 * 4 + j;
                    if (int(got_ids, at) != int(want_ids, at)) {
                        tail_diffs += 1;
                        bad += 1;
                    }
                }
            } else for (0..@intCast(nk)) |i| {
                if (int(got_ids, r * c.idw + i) != int(want_ids, r * c.idw + i)) {
                    bad += 1;
                    break;
                }
            }
        }
        if (c.qsa) {
            std.debug.print("exact cutoff tie substitutions: {d} rows\n", .{exact_tie_diffs});
            const twice_error = 2.0 * score_max_abs;
            const margin_known = c.cutoff_margin != null;
            const exceeds_margin = if (c.cutoff_margin) |margin| twice_error > margin else false;
            std.debug.print("{s}: observed vLLM topk={s} rows={d} width={d}, {d} candidates, scores {d} differ (max abs {d:.6}, rel {d:.6}); cutoff expected/actual {d}/{d}, ties expected {d}/{d} actual {d}/{d}, finite cutoff {d} (finite margin {d:.6}), nonfinite expected/actual {d}/{d}, cutoff margin {d:.6} known {} 2*error>margin {}; membership diffs {d}, order diffs {d} blocks/{d} expanded, causal-tail diffs {d}, cutoff score/tie diffs {d}/{d} ({d:.0} us)\n", .{
                c.name, c.topk_dispatch.backend, c.topk_dispatch.rows, c.topk_dispatch.logits_width, c.valid_candidates, score_bad, score_max_abs, score_max_rel, c.cutoff_score orelse std.math.nan(f32), actual_cutoff_score orelse std.math.nan(f32), c.selected_cutoff_ties, c.cutoff_ties, actual_selected_cutoff_ties, actual_cutoff_ties, c.finite_cutoff_score orelse std.math.nan(f32), c.finite_cutoff_margin orelse std.math.nan(f32), c.nonfinite_candidate_count, actual_nonfinite_candidates, c.cutoff_margin orelse std.math.nan(f32), margin_known, exceeds_margin, membership_diffs, ordering_diffs, expanded_diffs, tail_diffs, cutoff_score_diffs, cutoff_tie_diffs, us,
            });
            if (cutoff_score_diffs + cutoff_tie_diffs + nonfinite_diffs != 0) bad += cutoff_score_diffs + cutoff_tie_diffs + nonfinite_diffs;

            // Replay both scorers with both selectors in the pinned runner.
            try writeFixtureFile(gpa, io, dir, c.name, "tf_scores.bin", got_scores.?);
            try writeFixtureFile(gpa, io, dir, c.name, "tf_ids.bin", selector_ids);
            try writeFixtureFile(gpa, io, dir, c.name, "tf_nk.bin", got_nk);
            try writeFixtureFile(gpa, io, dir, c.name, "ref_score_tf_selector_ids.bin", ref_score_selector_ids.?);
            try writeFixtureFile(gpa, io, dir, c.name, "ref_score_tf_selector_nk.bin", ref_score_selector_nk.?);
            if (c.attention_fixture_sha256) |attention_hashes| {
                try runTensorFoldAttention(
                    gpa,
                    io,
                    dir,
                    &driver,
                    stream,
                    attention_fn.?,
                    c,
                    attention_hashes,
                    "tensorfold_scores_tensorfold_selector",
                    selector_ids,
                    got_nk,
                    got_sp,
                );
                try runTensorFoldAttention(
                    gpa,
                    io,
                    dir,
                    &driver,
                    stream,
                    attention_fn.?,
                    c,
                    attention_hashes,
                    "vllm_scores_tensorfold_selector",
                    ref_score_selector_ids.?,
                    ref_score_selector_nk.?,
                    ref_score_selector_sp.?,
                );
                try runTensorFoldAttention(
                    gpa,
                    io,
                    dir,
                    &driver,
                    stream,
                    attention_fn.?,
                    c,
                    attention_hashes,
                    "vllm_scores_vllm_selector",
                    want_ids,
                    want_nk,
                    want_sp,
                );
                if (replay_vllm_selector) {
                    const replay_ids = try readAll(
                        gpa,
                        io,
                        dir,
                        c.name,
                        "tf_scores_ref_selector_native_ids",
                        c.idw * 4,
                        null,
                    );
                    defer gpa.free(replay_ids);
                    const replay_nk = try readAll(gpa, io, dir, c.name, "tf_scores_ref_selector_nk", 4, null);
                    defer gpa.free(replay_nk);
                    const replay_sparse = try gpa.alloc(u8, 4);
                    defer gpa.free(replay_sparse);
                    const sparse_flag: i32 = if (c.valid_candidates > 512) 1 else 0;
                    std.mem.writeInt(i32, replay_sparse[0..4], sparse_flag, .little);
                    try runTensorFoldAttention(
                        gpa,
                        io,
                        dir,
                        &driver,
                        stream,
                        attention_fn.?,
                        c,
                        attention_hashes,
                        "tensorfold_scores_vllm_selector",
                        replay_ids,
                        replay_nk,
                        replay_sparse,
                    );
                }
            }
        } else {
            std.debug.print("{s}: {d} rows at {d}, {d} blocks a row, {d} sparse: {d} differ ({d:.0} us)\n", .{ c.name, c.rows, c.pos0, c.nb, sparse_rows, bad, us });
        }
        if (bad != 0) failed = true;
    }
    std.debug.print("{s}\n", .{if (failed) "differ" else "match"});
    return if (failed) 1 else 0;
}
