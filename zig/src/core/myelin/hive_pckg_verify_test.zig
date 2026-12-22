const std = @import("std");
const v = @import("hive_pckg_verify.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

const good_source =
    \\kernel void tf_lane_reg(device const float* a, device float* b) {
    \\    // braces in a line comment stay ignored: { (
    \\    b[0] = a[0] * 2.0f;
    \\}
;

const good_target: v.TargetSpec = .{
    .chip_norm = "apple-m5-max",
    .backend = .metal4,
    .arch = "deepseek_v3",
    .kind = .matmul,
    .role = "down_proj",
    .k = 4096,
    .n = 2048,
    .xs = false,
    .entry = "tf_lane_reg",
};

const Cfg = struct {
    schema: []const u8 = "myelin.pckg.v1",
    genome_id: []const u8 = "genome-alpha",
    chip_norm: []const u8 = "apple-m5-max",
    backend: []const u8 = "metal4",
    arch: []const u8 = "deepseek_v3",
    kind: []const u8 = "matmul",
    role: []const u8 = "down_proj",
    k: u32 = 4096,
    n: u32 = 2048,
    xs: bool = false,
    entry: []const u8 = "tf_lane_reg",
    dna: []const u8 = "sg4x2u2",
    source: []const u8 = good_source,
    bit_exact: bool = true,
    baseline_us: f64 = 100.0,
    active_us: f64 = 80.0,
    gain_pct: ?f64 = null,
    code_sha256: ?[]const u8 = null,
    receipt_hash: ?[]const u8 = null,
    bundle_sha256: ?[]const u8 = null,
};

const WireHw = struct {
    chip: []const u8 = "Apple M5 Max",
    chip_norm: []const u8,
    backend: []const u8,
    bandwidth_gbs: f64 = 546.0,
    tflops: f64 = 35.0,
};

const WireTarget = struct {
    kind: []const u8,
    shape_id: u32 = 1,
    arch: []const u8,
    role: []const u8,
    phase: []const u8 = "decode",
    n: u32,
    k: u32,
    bits: u8 = 4,
    group: u16 = 64,
    sk: u8 = 0,
    external_sums: bool = false,
    xs: bool,
    entry: []const u8,
};

const WirePayload = struct {
    dna: []const u8,
    row_mult: u8 = 1,
    tile_mult: u8 = 1,
    code_sha256: []const u8,
    source: []const u8,
};

const WireProof = struct {
    bit_exact: bool,
    baseline_us: f64,
    active_us: f64,
    gain_pct: f64,
    base_tgem: u32 = 0,
    receipt_tx_id: u64 = 0,
    receipt_hash: []const u8,
    bundle_sha256: []const u8,
};

const Wire = struct {
    schema: []const u8,
    genome_id: []const u8,
    published_at: i64 = 0,
    hardware: WireHw,
    target: WireTarget,
    payload: WirePayload,
    proof: WireProof,
};

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn bundleSha(a: Allocator, cfg: Cfg, code_s: []const u8, receipt_s: []const u8, gain: f64) ![64]u8 {
    const pre = try std.fmt.allocPrint(a, "myelin.pckg.v1|{s}|{s}|{s}|{s}|{s}|{s}|{s}|{d:.2}|{}", .{
        cfg.chip_norm, cfg.arch, cfg.kind, cfg.role, cfg.dna, code_s, receipt_s, gain, cfg.bit_exact,
    });
    defer a.free(pre);
    return sha256Hex(pre);
}

fn buildJson(a: Allocator, cfg: Cfg) ![]u8 {
    const code_buf = sha256Hex(cfg.source);
    const code_s = cfg.code_sha256 orelse code_buf[0..];
    const receipt_buf = sha256Hex("receipt-seed");
    const receipt_s = cfg.receipt_hash orelse receipt_buf[0..];
    const gain = if (cfg.gain_pct) |g| g else (cfg.baseline_us - cfg.active_us) / cfg.baseline_us * 100.0;
    const bundle_buf = try bundleSha(a, cfg, code_s, receipt_s, gain);
    const bundle_s = cfg.bundle_sha256 orelse bundle_buf[0..];
    const wire: Wire = .{
        .schema = cfg.schema,
        .genome_id = cfg.genome_id,
        .hardware = .{ .chip_norm = cfg.chip_norm, .backend = cfg.backend },
        .target = .{ .kind = cfg.kind, .arch = cfg.arch, .role = cfg.role, .k = cfg.k, .n = cfg.n, .xs = cfg.xs, .entry = cfg.entry },
        .payload = .{ .dna = cfg.dna, .code_sha256 = code_s, .source = cfg.source },
        .proof = .{ .bit_exact = cfg.bit_exact, .baseline_us = cfg.baseline_us, .active_us = cfg.active_us, .gain_pct = gain, .receipt_hash = receipt_s, .bundle_sha256 = bundle_s },
    };
    return std.json.Stringify.valueAlloc(a, wire, .{});
}

fn parseCfg(a: Allocator, cfg: Cfg) !v.Pckg {
    const json = try buildJson(a, cfg);
    defer a.free(json);
    return v.parseAndVerifyPckg(a, json);
}

fn expectParseError(cfg: Cfg, expected: anyerror) !void {
    const a = t.allocator;
    const json = try buildJson(a, cfg);
    defer a.free(json);
    if (v.parseAndVerifyPckg(a, json)) |value| {
        var p = value;
        p.deinit();
        return error.TestUnexpectedSuccess;
    } else |err| try t.expectEqual(expected, @as(anyerror, err));
}

fn expectScreenError(source: []const u8, entry: []const u8, expected: anyerror) !void {
    if (v.screenKernelSource(source, entry)) |_| {
        return error.TestUnexpectedSuccess;
    } else |err| try t.expectEqual(expected, @as(anyerror, err));
}

fn sourced(a: Allocator, id: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n// {s}\n", .{ good_source, id });
}

fn digestForIndex(i: usize) [64]u8 {
    var buf: [32]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "quarantine-{d}", .{i}) catch unreachable;
    return sha256Hex(s);
}

fn oomParse(a: Allocator, json: []const u8) !void {
    var p = try v.parseAndVerifyPckg(a, json);
    p.deinit();
}

fn oomRank(a: Allocator, cands: []const v.Candidate, opts: v.RankOptions) !void {
    const ranked = try v.rankCandidates(a, cands, opts);
    a.free(ranked);
}

test "parseAndVerifyPckg accepts a proof-carrying candidate and matches strictly" {
    const a = t.allocator;
    const json = try buildJson(a, .{});
    defer a.free(json);
    var p = try v.parseAndVerifyPckg(a, json);
    defer p.deinit();
    try t.expectEqualStrings("genome-alpha", p.genome_id);
    try t.expectEqualStrings("apple-m5-max", p.hardware.chip_norm);
    try t.expectEqual(v.Backend.metal4, p.hardware.backend);
    try t.expectEqual(v.Kind.matmul, p.target.kind);
    try t.expectEqualStrings("deepseek_v3", p.target.arch);
    try t.expectEqualStrings("down_proj", p.target.role);
    try t.expectEqual(@as(u32, 4096), p.target.k);
    try t.expectEqual(@as(u32, 2048), p.target.n);
    try t.expect(!p.target.xs);
    try t.expectEqualStrings("tf_lane_reg", p.target.entry);
    try t.expectEqualStrings("sg4x2u2", p.dna);
    try t.expectEqualStrings(good_source, p.source);
    try t.expect(p.proof.bit_exact);
    try t.expect(p.proof.baseline_us == 100.0 and p.proof.active_us == 80.0);
    try t.expect(@abs(p.proof.gain_pct - 20.0) < 1e-9);
    try t.expect(v.matchesTarget(&p, good_target));

    var bad = good_target;
    bad.chip_norm = "nvidia-gb10";
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.backend = .cuda;
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.arch = "qwen3_235b";
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.kind = .open;
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.role = "gate_proj";
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.k = 2048;
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.n = 4096;
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.xs = true;
    try t.expect(!v.matchesTarget(&p, bad));
    bad = good_target;
    bad.entry = "other_entry";
    try t.expect(!v.matchesTarget(&p, bad));
}

test "parseAndVerifyPckg rejects malformed and out-of-contract inputs" {
    const a = t.allocator;
    try t.expectError(error.EmptyInput, v.parseAndVerifyPckg(a, ""));
    try t.expectError(error.InvalidJson, v.parseAndVerifyPckg(a, "{"));
    const big = try a.alloc(u8, v.max_pckg_bytes + 1);
    defer a.free(big);
    @memset(big, ' ');
    try t.expectError(error.InputTooLarge, v.parseAndVerifyPckg(a, big));

    try expectParseError(.{ .schema = "myelin.pckg.v2" }, error.SchemaMismatch);
    try expectParseError(.{ .genome_id = "" }, error.InvalidGenomeId);
    try expectParseError(.{ .genome_id = "bad id" }, error.InvalidGenomeId);
    var long_id: [65]u8 = @splat('a');
    try expectParseError(.{ .genome_id = &long_id }, error.InvalidGenomeId);
    try expectParseError(.{ .chip_norm = "Apple M5" }, error.InvalidHardware);
    try expectParseError(.{ .chip_norm = "a--b" }, error.InvalidHardware);
    try expectParseError(.{ .chip_norm = "-a" }, error.InvalidHardware);
    try expectParseError(.{ .backend = "opencl" }, error.UnsupportedBackend);
    try expectParseError(.{ .kind = "gemm" }, error.InvalidTarget);
    try expectParseError(.{ .arch = "" }, error.InvalidTarget);
    try expectParseError(.{ .role = "" }, error.InvalidTarget);
    try expectParseError(.{ .k = 0 }, error.InvalidTarget);
    try expectParseError(.{ .n = 0 }, error.InvalidTarget);
    try expectParseError(.{ .entry = "1bad" }, error.InvalidEntry);
    try expectParseError(.{ .dna = "" }, error.InvalidPayload);
    try expectParseError(.{ .code_sha256 = "abc" }, error.InvalidPayload);
    var upper_code = sha256Hex(good_source);
    for (&upper_code) |*c| c.* = std.ascii.toUpper(c.*);
    try expectParseError(.{ .code_sha256 = &upper_code }, error.InvalidPayload);
}

test "parseAndVerifyPckg enforces fail-closed proof invariants" {
    const a = t.allocator;
    try expectParseError(.{ .bit_exact = false }, error.BitExactRequired);
    try expectParseError(.{ .baseline_us = 0, .gain_pct = 20.0 }, error.InvalidProof);
    try expectParseError(.{ .baseline_us = -1, .gain_pct = 20.0 }, error.InvalidProof);
    try expectParseError(.{ .active_us = 0 }, error.InvalidProof);
    try expectParseError(.{ .active_us = -1, .gain_pct = 20.0 }, error.InvalidProof);
    try expectParseError(.{ .gain_pct = 10001.0 }, error.InvalidProof);
    try expectParseError(.{ .gain_pct = -101.0 }, error.InvalidProof);
    try expectParseError(.{ .gain_pct = 30.0 }, error.InconsistentProof);
    try expectParseError(.{ .receipt_hash = "abc" }, error.InvalidProof);
    var upper_receipt = sha256Hex("receipt-seed");
    for (&upper_receipt) |*c| c.* = std.ascii.toUpper(c.*);
    try expectParseError(.{ .receipt_hash = &upper_receipt }, error.InvalidProof);
    try expectParseError(.{ .bundle_sha256 = "abc" }, error.InvalidProof);

    const ok = try parseCfg(a, .{ .baseline_us = 1.0, .active_us = 0.5, .gain_pct = 49.8 });
    var p = ok;
    defer p.deinit();
    try t.expect(@abs(p.proof.gain_pct - 49.8) < 1e-9);
}

test "parseAndVerifyPckg rejects hash tampering and delimiter smuggling" {
    const a = t.allocator;
    const wrong_code = sha256Hex("different source");
    try expectParseError(.{ .code_sha256 = &wrong_code }, error.CodeHashMismatch);
    const wrong_bundle = sha256Hex("different bundle");
    try expectParseError(.{ .bundle_sha256 = &wrong_bundle }, error.BundleHashMismatch);
    try expectParseError(.{ .dna = "sg4|2u2" }, error.DelimiterSmuggling);
    try expectParseError(.{ .arch = "deepseek|v3" }, error.DelimiterSmuggling);
    try expectParseError(.{ .role = "down|proj" }, error.DelimiterSmuggling);
    try expectParseError(.{ .chip_norm = "apple|m5" }, error.DelimiterSmuggling);

    const json = try buildJson(a, .{});
    defer a.free(json);
    const marker = "\"receipt_hash\":\"";
    const pos = std.mem.indexOf(u8, json, marker).? + marker.len;
    const tampered = try a.dupe(u8, json);
    defer a.free(tampered);
    tampered[pos] = if (tampered[pos] == '0') '1' else '0';
    try t.expectError(error.BundleHashMismatch, v.parseAndVerifyPckg(a, tampered));
}

test "screenKernelSource passes safe comments and literals" {
    const ob = "/" ++ "*";
    const cb = "*" ++ "/";
    const complex = try std.fmt.allocPrint(t.allocator, "kernel void tf_lane_reg() {{ {s} {{ ( {s}\n    // #include <x>\n    const char* s = \"}} {{ ( ) #include\";\n    if (true) {{ }}\n}}", .{ ob, cb });
    defer t.allocator.free(complex);
    try v.screenKernelSource(complex, "tf_lane_reg");
}

test "screenKernelSource rejects unsafe bytes, directives and malformed syntax" {
    const a = t.allocator;
    try expectScreenError("", "tf_lane_reg", error.EmptySource);
    const big = try a.alloc(u8, v.max_source_bytes + 1);
    defer a.free(big);
    @memset(big, 'x');
    try expectScreenError(big, "tf_lane_reg", error.SourceTooLarge);
    try expectScreenError("kernel void tf_lane_reg() {\x00}", "tf_lane_reg", error.NulByte);
    try expectScreenError("kernel void tf_lane_reg() {\x01}", "tf_lane_reg", error.ControlByte);
    try expectScreenError("kernel void tf_lane_reg() {\x7f}", "tf_lane_reg", error.ControlByte);
    try expectScreenError("kernel void tf_lane_reg() {\xc3\xa9}", "tf_lane_reg", error.NonAscii);
    try expectScreenError("kernel void tf_lane_reg() {", "tf_lane_reg", error.UnbalancedDelimiter);
    try expectScreenError("kernel void tf_lane_reg() {}}", "tf_lane_reg", error.UnbalancedDelimiter);
    try expectScreenError("kernel void tf_lane_reg() {)", "tf_lane_reg", error.UnbalancedDelimiter);
    try expectScreenError("kernel void tf_lane_reg() { \"abc }", "tf_lane_reg", error.UnterminatedLiteral);
    try expectScreenError("kernel void tf_lane_reg() { 'a }", "tf_lane_reg", error.UnterminatedLiteral);
    try expectScreenError("kernel void other_entry() {}", "tf_lane_reg", error.MissingEntry);
    try expectScreenError("// tf_lane_reg\nkernel void other_entry() {}", "tf_lane_reg", error.MissingEntry);
    try expectScreenError("kernel void tf_lane_reg2() {}", "tf_lane_reg", error.MissingEntry);
    try expectScreenError("kernel void tf_lane_reg() {}", "bad-name", error.InvalidEntryName);

    const ob = "/" ++ "*";
    const cb = "*" ++ "/";
    const unterminated = try std.fmt.allocPrint(a, "kernel void tf_lane_reg() {{ {s} x }}", .{ob});
    defer a.free(unterminated);
    try expectScreenError(unterminated, "tf_lane_reg", error.UnterminatedComment);
    const stray = try std.fmt.allocPrint(a, "kernel void tf_lane_reg() {{ {s} }}", .{cb});
    defer a.free(stray);
    try expectScreenError(stray, "tf_lane_reg", error.UnbalancedComment);

    const bad_lines = [_][]const u8{
        "#include <metal_stdlib>",
        "// line\r#include <metal_stdlib>",
        "# embed \"x\"",
        "#import \"x\"",
        "#line 1",
        "#pragma clang module import x",
        "asm volatile(\"\");",
        "__asm__ volatile(\"\");",
        "syscall(1);",
        "system(\"x\");",
        "popen (\"x\");",
        "fopen(\"x\");",
        "dlopen(\"x\");",
        "const char* p = \"../x\";",
        "const char* q = \"..\\escape\";",
    };
    for (bad_lines) |line| {
        const src = try std.fmt.allocPrint(a, "kernel void tf_lane_reg() {{ {s} }}", .{line});
        defer a.free(src);
        try expectScreenError(src, "tf_lane_reg", error.ForbiddenDirective);
    }
}

test "rankCandidates orders deterministically and skips quarantine and mismatches" {
    const a = t.allocator;
    const src_high = try sourced(a, "genome-high");
    defer a.free(src_high);
    const src_a = try sourced(a, "genome-a");
    defer a.free(src_a);
    const src_z = try sourced(a, "genome-z");
    defer a.free(src_z);
    const src_low = try sourced(a, "genome-low");
    defer a.free(src_low);
    const src_q = try sourced(a, "genome-quar");
    defer a.free(src_q);
    const src_other = try sourced(a, "genome-other");
    defer a.free(src_other);

    var p_high = try parseCfg(a, .{ .genome_id = "genome-high", .source = src_high, .baseline_us = 100.0, .active_us = 70.0 });
    defer p_high.deinit();
    var p_a = try parseCfg(a, .{ .genome_id = "genome-a", .source = src_a });
    defer p_a.deinit();
    var p_z = try parseCfg(a, .{ .genome_id = "genome-z", .source = src_z });
    defer p_z.deinit();
    var p_low = try parseCfg(a, .{ .genome_id = "genome-low", .source = src_low });
    defer p_low.deinit();
    var p_q = try parseCfg(a, .{ .genome_id = "genome-quar", .source = src_q, .baseline_us = 100.0, .active_us = 50.0 });
    defer p_q.deinit();
    var p_other = try parseCfg(a, .{ .genome_id = "genome-other", .source = src_other, .chip_norm = "nvidia-gb10", .backend = "cuda" });
    defer p_other.deinit();

    var qs = v.QuarantineSet.init();
    try t.expect(qs.add(&p_q.code_sha256));
    const cands = [_]v.Candidate{
        .{ .pckg = &p_high, .votes_up = 10, .votes_down = 0 },
        .{ .pckg = &p_a, .votes_up = 10, .votes_down = 0 },
        .{ .pckg = &p_z, .votes_up = 10, .votes_down = 0 },
        .{ .pckg = &p_low, .votes_up = 5, .votes_down = 4 },
        .{ .pckg = &p_q, .votes_up = 20, .votes_down = 0 },
        .{ .pckg = &p_other, .votes_up = 50, .votes_down = 0 },
    };
    const opts: v.RankOptions = .{ .target = good_target, .min_quorum = 2, .quarantine = &qs };
    const ranked = try v.rankCandidates(a, &cands, opts);
    defer a.free(ranked);
    try t.expectEqual(@as(usize, 3), ranked.len);
    try t.expectEqualStrings("genome-high", ranked[0].pckg.genome_id);
    try t.expectEqualStrings("genome-a", ranked[1].pckg.genome_id);
    try t.expectEqualStrings("genome-z", ranked[2].pckg.genome_id);
    try t.expectEqual(@as(i64, 10), ranked[0].quorum_votes);
    try t.expect(@abs(ranked[0].gain_pct - 30.0) < 1e-9);

    var noq = opts;
    noq.quarantine = null;
    const ranked_noq = try v.rankCandidates(a, &cands, noq);
    defer a.free(ranked_noq);
    try t.expectEqual(@as(usize, 4), ranked_noq.len);
    try t.expectEqualStrings("genome-quar", ranked_noq[0].pckg.genome_id);
    try t.expectEqual(@as(i64, 20), ranked_noq[0].quorum_votes);
    try t.checkAllAllocationFailures(a, oomRank, .{ cands[0..], opts });
}

test "QuarantineSet deduplicates and evicts FIFO at capacity" {
    var qs = v.QuarantineSet.init();
    var first: [64]u8 = undefined;
    var second: [64]u8 = undefined;
    var i: usize = 0;
    while (i < v.max_quarantine) : (i += 1) {
        const digest = digestForIndex(i);
        if (i == 0) first = digest;
        if (i == 1) second = digest;
        try t.expect(qs.add(&digest));
    }
    try t.expectEqual(@as(usize, v.max_quarantine), qs.count);
    try t.expect(qs.contains(&first));
    try t.expect(!qs.add(&first));
    try t.expectEqual(@as(usize, v.max_quarantine), qs.count);
    const extra = digestForIndex(v.max_quarantine);
    try t.expect(qs.add(&extra));
    try t.expectEqual(@as(usize, v.max_quarantine), qs.count);
    try t.expect(!qs.contains(&first));
    try t.expect(qs.contains(&second));
    try t.expect(qs.contains(&extra));
    const hex_buf = sha256Hex("hex-quarantine");
    try t.expect(try qs.addHex(hex_buf[0..]));
    try t.expect(qs.contains(&hex_buf));
    try t.expectError(error.InvalidDigest, qs.addHex("short"));
}

test "parseAndVerifyPckg allocation failures normalize to OutOfMemory without leaks" {
    const a = t.allocator;
    const json = try buildJson(a, .{});
    defer a.free(json);
    try t.checkAllAllocationFailures(a, oomParse, .{json});
}

test "screenKernelSource blocks line splicing, comments, digraphs, trigraphs and non-call entry" {
    const a = t.allocator;
    const ob = "/" ++ "*";
    const cb = "*" ++ "/";
    const blocked = [_][]const u8{
        "kernel void tf_lane_reg() { #inc\\\nlude <metal_stdlib>\n }",
        "kernel void tf_lane_reg() { #\\\ninclude <metal_stdlib>\n }",
        "kernel void tf_lane_reg() { #\\\r\nimport \"x\"\n }",
        "kernel void tf_lane_reg() { %:include <metal_stdlib>\n }",
        "kernel void tf_lane_reg() { ??=include <metal_stdlib>\n }",
        "kernel void tf_lane_reg() { sys\\\ntem(\"x\"); }",
        "kernel void tf_lane_reg() { a\\\nsm volatile(\"\"); }",
        "kernel void tf_lane_reg() { system // comment\n (\"x\"); }",
        "kernel void tf_lane_reg() { (system)(\"x\"); }",
        "kernel void tf_lane_reg() { const char* p = \".\\\n./etc\"; }",
    };
    for (blocked) |src| try expectScreenError(src, "tf_lane_reg", error.ForbiddenDirective);

    const cmt_inc = try std.fmt.allocPrint(a, "kernel void tf_lane_reg() {{ #{s}{s}include <x>\n }}", .{ ob, cb });
    defer a.free(cmt_inc);
    try expectScreenError(cmt_inc, "tf_lane_reg", error.ForbiddenDirective);
    const cmt_prg = try std.fmt.allocPrint(a, "kernel void tf_lane_reg() {{ #pragma {s}{s} clang {s}{s} module x\n }}", .{ ob, cb, ob, cb });
    defer a.free(cmt_prg);
    try expectScreenError(cmt_prg, "tf_lane_reg", error.ForbiddenDirective);
    const cmt_sys = try std.fmt.allocPrint(a, "kernel void tf_lane_reg() {{ system{s}{s}(\"x\"); }}", .{ ob, cb });
    defer a.free(cmt_sys);
    try expectScreenError(cmt_sys, "tf_lane_reg", error.ForbiddenDirective);

    try expectScreenError("kernel void other() { int tf_lane_reg = 0; }", "tf_lane_reg", error.MissingEntry);
    try expectScreenError("#define tf_lane_reg 1\nkernel void other() {}", "tf_lane_reg", error.MissingEntry);
    try expectScreenError("// spliced comment \\\nkernel void tf_lane_reg() {}", "tf_lane_reg", error.MissingEntry);
}

test "parseAndVerifyPckg enforces timing floor, duplicate keys, nesting, matmul xs and bundle sha" {
    const a = t.allocator;
    const code = sha256Hex(good_source);
    const rec = sha256Hex("receipt-seed");
    const bsha = v.computeBundleSha("apple-m5-max", "deepseek_v3", "matmul", "down_proj", "sg4x2u2", code, rec, 20.0, true);
    const ref_sha = try bundleSha(a, .{}, &code, &rec, 20.0);
    try t.expectEqualStrings(&ref_sha, &bsha);
    const nz_sha = v.computeBundleSha("apple-m5-max", "deepseek_v3", "matmul", "down_proj", "sg4x2u2", code, rec, -0.0, true);
    const ref_nz = try bundleSha(a, .{}, &code, &rec, -0.0);
    try t.expectEqualStrings(&ref_nz, &nz_sha);

    try expectParseError(.{ .baseline_us = 1e-5, .active_us = 1e-4, .gain_pct = 10000.0 }, error.InvalidProof);
    try expectParseError(.{ .baseline_us = 0.01, .active_us = 0.01, .gain_pct = 10.0 }, error.InconsistentProof);
    try expectParseError(.{ .baseline_us = 1e13, .active_us = 1e13, .gain_pct = 0.0 }, error.InvalidProof);

    const matmul_no_xs = try std.fmt.allocPrint(a,
        \\{{"schema":"myelin.pckg.v1","genome_id":"g-matmul","hardware":{{"chip_norm":"apple-m5-max","backend":"metal4"}},"target":{{"kind":"matmul","arch":"deepseek_v3","role":"down_proj","n":2048,"k":4096,"entry":"tf_lane_reg"}},"payload":{{"dna":"sg4x2u2","code_sha256":"{s}","source":{f}}},"proof":{{"bit_exact":true,"baseline_us":100.00,"active_us":80.00,"gain_pct":20.00,"receipt_hash":"{s}","bundle_sha256":"{s}"}}}}
    , .{ code, std.json.fmt(good_source, .{}), rec, bsha });
    defer a.free(matmul_no_xs);
    var parsed_mm = try v.parseAndVerifyPckg(a, matmul_no_xs);
    defer parsed_mm.deinit();
    try t.expect(!parsed_mm.target.xs);

    const open_no_xs = try std.fmt.allocPrint(a,
        \\{{"schema":"myelin.pckg.v1","genome_id":"g-open","hardware":{{"chip_norm":"apple-m5-max","backend":"metal4"}},"target":{{"kind":"open","arch":"deepseek_v3","role":"down_proj","n":2048,"k":4096,"entry":"tf_lane_reg"}},"payload":{{"dna":"sg4x2u2","code_sha256":"{s}","source":{f}}},"proof":{{"bit_exact":true,"baseline_us":100.00,"active_us":80.00,"gain_pct":20.00,"receipt_hash":"{s}","bundle_sha256":"{s}"}}}}
    , .{ code, std.json.fmt(good_source, .{}), rec, bsha });
    defer a.free(open_no_xs);
    try t.expectError(error.InvalidTarget, v.parseAndVerifyPckg(a, open_no_xs));

    const dup_unk = try std.fmt.allocPrint(a, "{{\"extra\":1,\"extra\":2,{s}", .{matmul_no_xs[1..]});
    defer a.free(dup_unk);
    try t.expectError(error.InvalidJson, v.parseAndVerifyPckg(a, dup_unk));

    const dup_known = try std.fmt.allocPrint(a, "{{\"schema\":\"myelin.pckg.v1\",{s}", .{matmul_no_xs[1..]});
    defer a.free(dup_known);
    try t.expectError(error.InvalidJson, v.parseAndVerifyPckg(a, dup_known));

    var deep: std.ArrayList(u8) = .empty;
    defer deep.deinit(a);
    try deep.appendSlice(a, "{\"extra\":");
    for (0..v.max_json_depth + 2) |_| try deep.append(a, '[');
    for (0..v.max_json_depth + 2) |_| try deep.append(a, ']');
    try deep.append(a, ',');
    try deep.appendSlice(a, matmul_no_xs[1..]);
    try t.expectError(error.InvalidJson, v.parseAndVerifyPckg(a, deep.items));
}
