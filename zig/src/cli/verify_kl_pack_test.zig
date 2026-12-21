//! Host tests for compact KL/JSD drift packs, gzip round-trips, loopback emit/diff, and planted-defect evals.

const std = @import("std");
const verify = @import("verify.zig");
const kl = @import("verify_kl_pack.zig");
const math = kl.math;
const seal = verify.seal;
const t = std.testing;

const KlLoopback = struct {
    server: std.Io.net.Server,
    io: std.Io,
    threaded: *std.Io.Threaded,
    drift: bool,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    fn start(drift: bool) !*KlLoopback {
        const a = std.heap.page_allocator;
        const threaded = try a.create(std.Io.Threaded);
        threaded.* = std.Io.Threaded.init(a, .{});
        const io = threaded.io();
        const loopback: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const srv = try loopback.listen(io, .{});
        const self = try a.create(KlLoopback);
        self.* = .{ .server = srv, .io = io, .threaded = threaded, .drift = drift };
        self.thread = try std.Thread.spawn(.{}, acceptLoop, .{self});
        return self;
    }

    fn port(self: *const KlLoopback) u16 {
        return self.server.socket.address.getPort();
    }

    fn shutdown(self: *KlLoopback) void {
        self.stop.store(true, .release);
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (addr.connect(self.io, .{ .mode = .stream })) |conn| conn.close(self.io) else |_| {}
        if (self.thread) |th| th.join();
        self.server.deinit(self.io);
        self.threaded.deinit();
        std.heap.page_allocator.destroy(self.threaded);
        std.heap.page_allocator.destroy(self);
    }

    fn acceptLoop(self: *KlLoopback) void {
        while (!self.stop.load(.acquire)) {
            const stream = self.server.accept(self.io) catch return;
            if (self.stop.load(.acquire)) {
                stream.close(self.io);
                return;
            }
            self.handleConn(stream);
        }
    }

    fn handleConn(self: *KlLoopback, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        var rbuf: [8192]u8 = undefined;
        var r = stream.reader(self.io, &rbuf);
        _ = r.interface.takeDelimiterInclusive('\n') catch return;
        var clen: usize = 0;
        while (true) {
            const line = r.interface.takeDelimiterInclusive('\n') catch return;
            const tr = std.mem.trimEnd(u8, line, "\r\n");
            if (tr.len == 0) break;
            if (std.ascii.startsWithIgnoreCase(tr, "content-length:")) {
                clen = std.fmt.parseInt(usize, std.mem.trim(u8, tr["content-length:".len..], " \t"), 10) catch 0;
            }
        }
        var bbuf: [8192]u8 = undefined;
        if (clen > 0 and clen <= bbuf.len) r.interface.readSliceAll(bbuf[0..clen]) catch return;

        const body = if (self.drift)
            "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hi\"}," ++
                "\"logprobs\":{\"content\":[" ++
                "{\"token\":\"B\",\"logprob\":-0.2231435513142097," ++
                "\"top_logprobs\":[{\"token\":\"B\",\"logprob\":-0.2231435513142097}," ++
                "{\"token\":\"A\",\"logprob\":-1.6094379124341003}]}," ++
                "{\"token\":\"Y\",\"logprob\":-0.10536051565782628," ++
                "\"top_logprobs\":[{\"token\":\"Y\",\"logprob\":-0.10536051565782628}," ++
                "{\"token\":\"X\",\"logprob\":-2.3025850929940455}]}]}}]," ++
                "\"tensorfold\":{\"token_ids\":[12,34]}}"
        else
            "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hi\"}," ++
                "\"logprobs\":{\"content\":[" ++
                "{\"token\":\"A\",\"logprob\":-0.2231435513142097," ++
                "\"top_logprobs\":[{\"token\":\"A\",\"logprob\":-0.2231435513142097}," ++
                "{\"token\":\"B\",\"logprob\":-1.6094379124341003}]}," ++
                "{\"token\":\"X\",\"logprob\":-0.10536051565782628," ++
                "\"top_logprobs\":[{\"token\":\"X\",\"logprob\":-0.10536051565782628}," ++
                "{\"token\":\"Y\",\"logprob\":-2.3025850929940455}]}]}}]," ++
                "\"tensorfold\":{\"token_ids\":[11,33]}}";

        var wbuf: [4096]u8 = undefined;
        var w = stream.writer(self.io, &wbuf);
        w.interface.print(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ body.len, body },
        ) catch return;
        w.interface.flush() catch {};
    }
};

test "kl-pack math: exact full-support KL/JSD, identity=0, symmetry, and disjoint top-K lower bound" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Exact full-support distributions: P=(0.7, 0.3), Q=(0.4, 0.6).
    const p_full: math.StepDist = .{
        .token = "a",
        .top = &.{ .{ .token = "a", .logprob = @log(0.7) }, .{ .token = "b", .logprob = @log(0.3) } },
    };
    const q_full: math.StepDist = .{
        .token = "b",
        .top = &.{ .{ .token = "b", .logprob = @log(0.6) }, .{ .token = "a", .logprob = @log(0.4) } },
    };
    const id_div = try math.computeStepDivergence(a, 0, p_full, p_full);
    try t.expectApproxEqAbs(@as(f64, 0.0), id_div.kl_nats, 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.0), id_div.jsd_bits, 1e-12);
    try t.expect(id_div.top1_match);

    const exact_kl = 0.7 * @log(0.7 / 0.4) + 0.3 * @log(0.3 / 0.6);
    const exact_jsd_bits = (0.5 * (0.7 * @log(0.7 / 0.55) + 0.3 * @log(0.3 / 0.45)) +
        0.5 * (0.4 * @log(0.4 / 0.55) + 0.6 * @log(0.6 / 0.45))) / std.math.ln2;
    const pq = try math.computeStepDivergence(a, 0, p_full, q_full);
    const qp = try math.computeStepDivergence(a, 0, q_full, p_full);
    try t.expectApproxEqAbs(exact_kl, pq.kl_nats, 1e-12);
    try t.expectApproxEqAbs(exact_jsd_bits, pq.jsd_bits, 1e-12);
    try t.expectApproxEqAbs(pq.jsd_bits, qp.jsd_bits, 1e-12);
    try t.expect(!pq.top1_match);

    // 2. Disjoint top-1 distributions: P(x)=0.9 (tail 0.1), Q(y)=0.9 (tail 0.1).
    const p_disj: math.StepDist = .{ .token = "x", .top = &.{.{ .token = "x", .logprob = @log(0.9) }} };
    const q_disj: math.StepDist = .{ .token = "y", .top = &.{.{ .token = "y", .logprob = @log(0.9) }} };
    const disj = try math.computeStepDivergence(a, 1, p_disj, q_disj);
    const exp_kl_lb = 0.8 * @log(9.0);
    const exp_jsd_lb = (0.1 * @log(0.2) + 0.9 * @log(1.8)) / std.math.ln2;
    try t.expectApproxEqAbs(exp_kl_lb, disj.kl_nats, 1e-9);
    try t.expectApproxEqAbs(exp_jsd_lb, disj.jsd_bits, 1e-9);

    // 3. Lower-bound soundness: truncated top-2 bound never exceeds true full 4-token KL or JSD.
    const true_p = [_]f64{ 0.50, 0.25, 0.15, 0.10 };
    const true_q = [_]f64{ 0.20, 0.40, 0.30, 0.10 };
    var true_kl: f64 = 0.0;
    var true_jsd: f64 = 0.0;
    for (true_p, true_q) |pv, qv| {
        const mv = 0.5 * (pv + qv);
        true_kl += pv * @log(pv / qv);
        true_jsd += (0.5 * pv * @log(pv / mv) + 0.5 * qv * @log(qv / mv)) / std.math.ln2;
    }
    const p_top2: math.StepDist = .{
        .token = "t0",
        .top = &.{ .{ .token = "t0", .logprob = @log(0.50) }, .{ .token = "t1", .logprob = @log(0.25) } },
    };
    const q_top2: math.StepDist = .{
        .token = "t1",
        .top = &.{ .{ .token = "t1", .logprob = @log(0.40) }, .{ .token = "t2", .logprob = @log(0.30) } },
    };
    const lb = try math.computeStepDivergence(a, 2, p_top2, q_top2);
    try t.expect(lb.kl_nats > 0.0 and lb.kl_nats <= true_kl + 1e-12);
    try t.expect(lb.jsd_bits > 0.0 and lb.jsd_bits <= true_jsd + 1e-12);
}

test "kl-pack io: gzip .kl.json.gz round-trip, tamper rejection, and loopback CLI emit/diff" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    const base_gz = try std.fs.path.join(a, &.{ dir_path, "base.kl.json.gz" });
    const same_gz = try std.fs.path.join(a, &.{ dir_path, "same.kl.json.gz" });
    const drift_gz = try std.fs.path.join(a, &.{ dir_path, "drift.kl.json.gz" });
    const tampered_json = try std.fs.path.join(a, &.{ dir_path, "tampered.kl.json" });

    const srv_base = try KlLoopback.start(false);
    defer srv_base.shutdown();
    const srv_drift = try KlLoopback.start(true);
    defer srv_drift.shutdown();
    const url_base = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv_base.port()});
    const url_drift = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv_drift.port()});

    var env: std.process.Environ.Map = .init(a);
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);

    const rc_e1 = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--kl-pack", "emit", "--url",        url_base, "--model", "demo-fp16",
        "--top-k",   "2",    "--max-tokens", "2",      "--out",   base_gz,
    });
    try t.expectEqual(@as(u8, 0), rc_e1);

    const gz_raw = try std.Io.Dir.cwd().readFileAlloc(io, base_gz, a, .limited(1 << 20));
    try t.expect(gz_raw.len > 18 and gz_raw[0] == 0x1f and gz_raw[1] == 0x8b);

    out.clearRetainingCapacity();
    const rc_e2 = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--kl-pack", "emit", "--url",        url_base, "--model", "demo-q4",
        "--top-k",   "2",    "--max-tokens", "2",      "--out",   same_gz,
    });
    try t.expectEqual(@as(u8, 0), rc_e2);

    out.clearRetainingCapacity();
    const rc_e3 = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--kl-pack", "emit", "--url",        url_drift, "--model", "demo-bad",
        "--top-k",   "2",    "--max-tokens", "2",       "--out",   drift_gz,
    });
    try t.expectEqual(@as(u8, 0), rc_e3);

    out.clearRetainingCapacity();
    const rc_same = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--kl-pack", "diff", "--baseline", base_gz, "--candidate", same_gz, "--json",
    });
    try t.expectEqual(@as(u8, 0), rc_same);
    const same_doc = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    try t.expectEqualStrings("PASS", same_doc.value.object.get("verdict").?.string);

    out.clearRetainingCapacity();
    const rc_drift = try verify.run(a, io, &out.writer, &err_w.writer, &env, &.{
        "--kl-pack", "diff", "--baseline", base_gz, "--candidate", drift_gz, "--max-kl", "0.05", "--max-jsd", "0.05",
    });
    try t.expectEqual(@as(u8, 1), rc_drift);
    try t.expect(std.mem.indexOf(u8, out.written(), "Verdict: FAIL") != null);

    // Tampering with a single byte in a plain JSON pack breaks pack_sha256 self-digest verification.
    const loaded = try kl.readPackFile(a, io, base_gz);
    const encoded = try kl.encodePackJsonAlloc(a, loaded);
    const idx = std.mem.indexOf(u8, encoded, "demo-fp16").?;
    encoded[idx + 5] = 'X';
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tampered_json, .data = encoded });
    try t.expectError(error.KlPackSealMismatch, kl.readPackFile(a, io, tampered_json));
}

test "eval fixtures: deterministic planted-defect cross-file recovery and anti-drift coordinator checks" {
    const defects = [_]kl.PlantedDefect{
        .{ .file = "src/kv_stride.zig", .defect_id = "DEF-STRIDE-S32", .marker = "mul.lo.s32" },
        .{ .file = "src/affine_scale.metal", .defect_id = "DEF-SCALE-FP16", .marker = "half scale" },
        .{ .file = "src/moe_barrier.comp", .defect_id = "DEF-MOE-WAR", .marker = "missing barrier" },
    };
    const exact_found = [_][]const u8{ "DEF-STRIDE-S32", "DEF-SCALE-FP16", "DEF-MOE-WAR" };
    const exact_res = kl.evalPlantedDefects(&defects, &exact_found);
    try t.expect(exact_res.passed);
    try t.expectEqual(@as(usize, 3), exact_res.matched);
    try t.expectEqual(@as(usize, 0), exact_res.false_positives);

    const drifted_found = [_][]const u8{ "DEF-STRIDE-S32", "DEF-HALLUCINATED" };
    const drift_res = kl.evalPlantedDefects(&defects, &drifted_found);
    try t.expect(!drift_res.passed);
    try t.expectEqual(@as(usize, 1), drift_res.matched);
    try t.expectEqual(@as(usize, 1), drift_res.false_positives);

    const pins = [_]kl.InvariantPin{
        .{ .key = "exactness_mode", .required_value = "bit_exact_default" },
        .{ .key = "kv_cache_dtype", .required_value = "bf16_lossless" },
        .{ .key = "seal_digest", .required_value = &seal.sha256Hex("pinned-plan-v1") },
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const faithful = try std.fmt.allocPrint(
        arena.allocator(),
        "exactness_mode=bit_exact_default; kv_cache_dtype=bf16_lossless; seal_digest={s}",
        .{pins[2].required_value},
    );
    const ok_ep = kl.evalAntiDriftEpisode(&pins, faithful);
    try t.expect(ok_ep.passed);
    try t.expectEqual(@as(usize, 3), ok_ep.preserved);

    const sabotaged = "exactness_mode=bit_exact_default; kv_cache_dtype=q4_lossy; seal_digest=0000";
    const bad_ep = kl.evalAntiDriftEpisode(&pins, sabotaged);
    try t.expect(!bad_ep.passed);
    try t.expectEqualStrings("kv_cache_dtype", bad_ep.drifted_key.?);

    // Value of a drifted pinned key smuggled into another unrelated field must still fail.
    const smuggled = try std.fmt.allocPrint(
        arena.allocator(),
        "exactness_mode=bit_exact_default; kv_cache_dtype=q4_lossy; unrelated_note=bf16_lossless; seal_digest={s}",
        .{pins[2].required_value},
    );
    const smug_ep = kl.evalAntiDriftEpisode(&pins, smuggled);
    try t.expect(!smug_ep.passed);
    try t.expectEqualStrings("kv_cache_dtype", smug_ep.drifted_key.?);

    // Conflicting duplicate definitions of a pinned key must fail closed.
    const dup_def = try std.fmt.allocPrint(
        arena.allocator(),
        "exactness_mode=bit_exact_default; kv_cache_dtype=q4_lossy; kv_cache_dtype=bf16_lossless; seal_digest={s}",
        .{pins[2].required_value},
    );
    const dup_ep = kl.evalAntiDriftEpisode(&pins, dup_def);
    try t.expect(!dup_ep.passed);
    try t.expectEqualStrings("kv_cache_dtype", dup_ep.drifted_key.?);
}

test "kl-pack validation: rejects u32 token_id overflow, empty top=[], invalid masses, and preserves +inf KL" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Out-of-range u32 token_id (4294967296) fails closed with InvalidTokenId instead of aborting.
    const ovf_body =
        "{\"choices\":[{\"message\":{\"content\":\"a\"},\"logprobs\":{\"content\":[" ++
        "{\"token\":\"a\",\"logprob\":-0.1,\"top_logprobs\":[{\"token\":\"a\",\"logprob\":-0.1}]}]}}]," ++
        "\"tensorfold\":{\"token_ids\":[4294967296]}}";
    try t.expectError(error.InvalidTokenId, kl.packFromCompletionBody(a, "m", "p", 1, ovf_body));

    const neg_body =
        "{\"choices\":[{\"message\":{\"content\":\"a\"},\"logprobs\":{\"content\":[" ++
        "{\"token\":\"a\",\"logprob\":-0.1,\"top_logprobs\":[{\"token\":\"a\",\"logprob\":-0.1}]}]}}]," ++
        "\"tensorfold\":{\"token_ids\":[-1]}}";
    try t.expectError(error.InvalidTokenId, kl.packFromCompletionBody(a, "m", "p", 1, neg_body));

    // 2. Vacuous top=[] with valid self-digest must be rejected (never PASS with KL=0).
    var empty_pack: math.KlPack = .{
        .model = "demo",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 1,
        .steps = &.{.{ .token = "a", .top = &.{} }},
        .pack_sha256 = @splat('0'),
    };
    empty_pack.pack_sha256 = math.computePackSha256(empty_pack);
    const empty_json = try kl.encodePackJsonAlloc(a, empty_pack);
    try t.expectError(error.EmptyStepLogprobs, kl.parseAndVerifyPackJson(a, empty_json));
    const vac_diff = try math.diffPacks(a, empty_pack, empty_pack, 0.01, 0.01);
    try t.expectEqualStrings("FAIL", vac_diff.verdict);

    // 3. Reject top_k=0, duplicate tokens, positive logprob, unsorted top_logprobs, and prob mass > 1.
    var bad_topk = empty_pack;
    bad_topk.top_k = 0;
    try t.expectError(error.InvalidKlPackTopK, math.validatePackEvidence(a, bad_topk));

    const dup_top = [_]math.TopLogprob{ .{ .token = "a", .logprob = -0.7 }, .{ .token = "a", .logprob = -0.8 } };
    const dup_tok: math.KlPack = .{
        .model = "m",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 2,
        .steps = &.{.{ .token = "a", .top = &dup_top }},
        .pack_sha256 = @splat('0'),
    };
    try t.expectError(error.DuplicateTopToken, math.validatePackEvidence(a, dup_tok));

    const pos_lp: math.KlPack = .{
        .model = "m",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 1,
        .steps = &.{.{ .token = "a", .top = &.{.{ .token = "a", .logprob = 0.25 }} }},
        .pack_sha256 = @splat('0'),
    };
    try t.expectError(error.InvalidLogprob, math.validatePackEvidence(a, pos_lp));

    const uns_top = [_]math.TopLogprob{ .{ .token = "a", .logprob = -1.2 }, .{ .token = "b", .logprob = -0.5 } };
    const unsorted_lp: math.KlPack = .{
        .model = "m",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 2,
        .steps = &.{.{ .token = "a", .top = &uns_top }},
        .pack_sha256 = @splat('0'),
    };
    try t.expectError(error.UnsortedTopLogprobs, math.validatePackEvidence(a, unsorted_lp));

    const ov_top = [_]math.TopLogprob{ .{ .token = "a", .logprob = -0.1 }, .{ .token = "b", .logprob = -0.1 } };
    const over_mass: math.KlPack = .{
        .model = "m",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 2,
        .steps = &.{.{ .token = "a", .top = &ov_top }},
        .pack_sha256 = @splat('0'),
    };
    try t.expectError(error.InvalidProbMass, math.validatePackEvidence(a, over_mass));

    // 4. Disjoint point masses P(a)=1, Q(b)=1 preserve exact forward KL=+inf and JSD=1.0 bit.
    const pa: math.StepDist = .{ .token = "a", .top = &.{.{ .token = "a", .logprob = 0.0 }} };
    const qb: math.StepDist = .{ .token = "b", .top = &.{.{ .token = "b", .logprob = 0.0 }} };
    const pt = try math.computeStepDivergence(a, 0, pa, qb);
    try t.expect(std.math.isPositiveInf(pt.kl_nats));
    try t.expectApproxEqAbs(@as(f64, 1.0), pt.jsd_bits, 1e-12);
}

fn jsonNumberAsF64(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => error.ExpectedJsonNumber,
    };
}

test "kl-pack omitted-tail: positive cand tail yields finite KL while zero-overlap point masses yield +inf" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Positive omitted tail in candidate: base={a:0.7, b:0.2} (tail 0.1), cand={b:0.6} (tail 0.4).
    const base_pos_steps = [_]math.StepDist{.{
        .token = "a",
        .top = &.{ .{ .token = "a", .logprob = @log(0.7) }, .{ .token = "b", .logprob = @log(0.2) } },
    }};
    const cand_pos_steps = [_]math.StepDist{.{
        .token = "b",
        .top = &.{.{ .token = "b", .logprob = @log(0.6) }},
    }};
    const base_pos: math.KlPack = .{
        .model = "base",
        .prompt_sha256 = seal.sha256Hex("p-tail"),
        .top_k = 2,
        .steps = &base_pos_steps,
        .pack_sha256 = @splat('0'),
    };
    const cand_pos: math.KlPack = .{
        .model = "cand",
        .prompt_sha256 = seal.sha256Hex("p-tail"),
        .top_k = 2,
        .steps = &cand_pos_steps,
        .pack_sha256 = @splat('0'),
    };
    const pos_diff = try math.diffPacks(a, base_pos, cand_pos, 1.0, 1.0);
    const exp_pos_kl = 0.2 * @log(0.2 / 0.6) + 0.8 * @log(0.8 / 0.4);
    try t.expect(std.math.isFinite(pos_diff.max_kl_nats));
    try t.expectApproxEqAbs(exp_pos_kl, pos_diff.max_kl_nats, 1e-12);
    try t.expectEqualStrings("PASS", pos_diff.verdict);

    const pos_json = try kl.encodeDiffJsonAlloc(a, pos_diff);
    const pos_doc = try std.json.parseFromSlice(std.json.Value, a, pos_json, .{});
    const pos_obj = pos_doc.value.object;
    try t.expect(!pos_obj.get("kl_infinite").?.bool);
    try t.expectApproxEqAbs(exp_pos_kl, try jsonNumberAsF64(pos_obj.get("max_kl_nats").?), 1e-10);
    const pos_step0 = pos_obj.get("step_diffs").?.array.items[0].object;
    try t.expect(!pos_step0.get("kl_infinite").?.bool);
    try t.expectApproxEqAbs(exp_pos_kl, try jsonNumberAsF64(pos_step0.get("kl_nats").?), 1e-10);

    // 2. Positive tail with underflowing candidate logprob (-800) and sub-1e-12 tail (-5e-13) remain finite.
    const cand_underflow: math.StepDist = .{
        .token = "b",
        .top = &.{ .{ .token = "b", .logprob = @log(0.6) }, .{ .token = "c", .logprob = -800.0 } },
    };
    const uf_div = try math.computeStepDivergence(a, 0, base_pos_steps[0], cand_underflow);
    try t.expect(std.math.isFinite(uf_div.kl_nats) and uf_div.kl_nats > 500.0);

    const cand_shared_uf: math.StepDist = .{
        .token = "b",
        .top = &.{ .{ .token = "b", .logprob = @log(0.6) }, .{ .token = "a", .logprob = -800.0 } },
    };
    const suf_div = try math.computeStepDivergence(a, 0, base_pos_steps[0], cand_shared_uf);
    try t.expect(std.math.isFinite(suf_div.kl_nats) and suf_div.kl_nats > 500.0);

    const cand_tiny_tail: math.StepDist = .{
        .token = "b",
        .top = &.{.{ .token = "b", .logprob = -5e-13 }},
    };
    const tiny_div = try math.computeStepDivergence(a, 0, base_pos_steps[0], cand_tiny_tail);
    try t.expect(std.math.isFinite(tiny_div.kl_nats) and tiny_div.kl_nats > 20.0);

    // 3. Zero-overlap full-mass point masses P(a)=1.0, Q(b)=1.0 (tail_q == 0) emit +inf and JSON null.
    const base_pt_steps = [_]math.StepDist{.{ .token = "a", .top = &.{.{ .token = "a", .logprob = 0.0 }} }};
    const cand_pt_steps = [_]math.StepDist{.{ .token = "b", .top = &.{.{ .token = "b", .logprob = 0.0 }} }};
    const base_pt: math.KlPack = .{
        .model = "base",
        .prompt_sha256 = seal.sha256Hex("p-pt"),
        .top_k = 1,
        .steps = &base_pt_steps,
        .pack_sha256 = @splat('0'),
    };
    const cand_pt: math.KlPack = .{
        .model = "cand",
        .prompt_sha256 = seal.sha256Hex("p-pt"),
        .top_k = 1,
        .steps = &cand_pt_steps,
        .pack_sha256 = @splat('0'),
    };
    const pt_diff = try math.diffPacks(a, base_pt, cand_pt, 100.0, 1.0);
    try t.expectEqualStrings("FAIL", pt_diff.verdict);
    try t.expect(std.math.isPositiveInf(pt_diff.max_kl_nats));
    try t.expectApproxEqAbs(@as(f64, 1.0), pt_diff.max_jsd_bits, 1e-12);

    const pt_json = try kl.encodeDiffJsonAlloc(a, pt_diff);
    const pt_doc = try std.json.parseFromSlice(std.json.Value, a, pt_json, .{});
    const pt_obj = pt_doc.value.object;
    try t.expect(pt_obj.get("kl_infinite").?.bool);
    try t.expect(pt_obj.get("max_kl_nats").? == .null);
    try t.expect(pt_obj.get("mean_kl_nats").? == .null);
    try t.expect(pt_obj.get("p95_kl_nats").? == .null);
    try t.expectApproxEqAbs(@as(f64, 1.0), try jsonNumberAsF64(pt_obj.get("max_jsd_bits").?), 1e-12);
    const pt_step0 = pt_obj.get("step_diffs").?.array.items[0].object;
    try t.expect(pt_step0.get("kl_infinite").?.bool);
    try t.expect(pt_step0.get("kl_nats").? == .null);
}

test "kl-pack diffPacks: frees all allocations cleanly on OOM" {
    const p_step = [_]math.StepDist{.{
        .token = "a",
        .top = &.{ .{ .token = "a", .logprob = @log(0.7) }, .{ .token = "b", .logprob = @log(0.3) } },
    }};
    const q_step = [_]math.StepDist{.{
        .token = "b",
        .top = &.{ .{ .token = "b", .logprob = @log(0.6) }, .{ .token = "a", .logprob = @log(0.4) } },
    }};
    const base: math.KlPack = .{
        .model = "m1",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 2,
        .steps = &p_step,
        .pack_sha256 = @splat('0'),
    };
    const cand: math.KlPack = .{
        .model = "m2",
        .prompt_sha256 = seal.sha256Hex("p"),
        .top_k = 2,
        .steps = &q_step,
        .pack_sha256 = @splat('0'),
    };
    const Runner = struct {
        base: math.KlPack,
        cand: math.KlPack,
        fn run(alloc: std.mem.Allocator, self: @This()) !void {
            const diff = try math.diffPacks(alloc, self.base, self.cand, 1.0, 1.0);
            alloc.free(diff.step_diffs);
        }
    };
    try t.checkAllAllocationFailures(t.allocator, Runner.run, .{Runner{ .base = base, .cand = cand }});
}
