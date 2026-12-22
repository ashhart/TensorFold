//! Compact `.kl.json`/`.kl.json.gz` drift pack emitter, differ, and planted-defect evals for `tensorfold verify`.

const std = @import("std");
pub const math = @import("verify_kl_math.zig");
const seal = @import("verify_seal.zig");
const doctor_http = @import("doctor_url_http.zig");
const json_typed = @import("core").json_typed;
const Allocator = std.mem.Allocator;

pub const default_top_k: u8 = 5;
pub const default_max_kl_nats: f64 = 0.01;
pub const default_max_jsd_bits: f64 = 0.01;
pub const max_pack_bytes: usize = 16 << 20;

const JsonTop = struct { token: []const u8, logprob: f64 };
const JsonStep = struct { token: []const u8, token_id: ?u32 = null, top: []const JsonTop };
const JsonPack = struct {
    schema_version: u32,
    model: []const u8,
    prompt_sha256: []const u8,
    top_k: u8,
    steps: []const JsonStep,
    pack_sha256: []const u8,
};

/// Encodes a KlPack as compact canonical JSON (ready for plain `.kl.json` or gzip `.kl.json.gz`).
pub fn encodePackJsonAlloc(a: Allocator, pack: math.KlPack) ![]u8 {
    const jsteps = try a.alloc(JsonStep, pack.steps.len);
    for (pack.steps, 0..) |st, i| {
        const jtop = try a.alloc(JsonTop, st.top.len);
        for (st.top, 0..) |tp, j| jtop[j] = .{ .token = tp.token, .logprob = tp.logprob };
        jsteps[i] = .{ .token = st.token, .token_id = st.token_id, .top = jtop };
    }
    return std.json.Stringify.valueAlloc(a, JsonPack{
        .schema_version = pack.schema_version,
        .model = pack.model,
        .prompt_sha256 = &pack.prompt_sha256,
        .top_k = pack.top_k,
        .steps = jsteps,
        .pack_sha256 = &pack.pack_sha256,
    }, .{});
}

/// Compresses bytes into a standard RFC 1952 gzip frame using pure-Zig `std.compress.flate`.
pub fn gzipCompressAlloc(a: Allocator, raw: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try out.ensureTotalCapacity(256);
    var window: [std.compress.flate.max_window_len]u8 = undefined;
    var comp = try std.compress.flate.Compress.init(&out.writer, &window, .gzip, .default);
    try comp.writer.writeAll(raw);
    try comp.finish();
    return out.toOwnedSlice();
}

/// Decompresses a standard RFC 1952 gzip frame with a strict output ceiling to prevent decompression bombs.
pub fn gzipDecompressAlloc(a: Allocator, gz_bytes: []const u8) ![]u8 {
    var input = std.Io.Reader.fixed(gz_bytes);
    var decomp = std.compress.flate.Decompress.init(&input, .gzip, &.{});
    return decomp.reader.allocRemaining(a, .limited(max_pack_bytes)) catch |e| switch (e) {
        error.StreamTooLong => error.PackTooLarge,
        else => error.InvalidGzipPack,
    };
}

/// Writes a KlPack to disk as `.kl.json` or gzip-compressed `.kl.json.gz` (based on `.gz` suffix).
pub fn writePackFile(a: Allocator, io: std.Io, path: []const u8, pack: math.KlPack) !void {
    const json = try encodePackJsonAlloc(a, pack);
    if (std.mem.endsWith(u8, path, ".gz")) {
        const gz = try gzipCompressAlloc(a, json);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = gz });
    } else {
        const with_nl = try std.fmt.allocPrint(a, "{s}\n", .{json});
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = with_nl });
    }
}

/// Parses and integrity-verifies a KlPack from raw JSON bytes (rejects tampered `pack_sha256`).
pub fn parseAndVerifyPackJson(a: Allocator, raw: []const u8) !math.KlPack {
    const parsed = json_typed.parseFromSlice(JsonPack, a, raw, .{ .ignore_unknown_fields = false }) catch
        return error.InvalidKlPackJson;
    const jp = parsed.value;
    if (jp.schema_version != math.pack_schema_version) return error.UnsupportedKlPackSchema;
    if (!seal.isLowerHex64(jp.prompt_sha256) or !seal.isLowerHex64(jp.pack_sha256)) return error.InvalidKlPackDigest;

    const steps = try a.alloc(math.StepDist, jp.steps.len);
    for (jp.steps, 0..) |js, i| {
        const tops = try a.alloc(math.TopLogprob, js.top.len);
        for (js.top, 0..) |jt, j| {
            if (!std.math.isFinite(jt.logprob)) return error.InvalidKlPackJson;
            tops[j] = .{ .token = try a.dupe(u8, jt.token), .logprob = jt.logprob };
        }
        steps[i] = .{ .token = try a.dupe(u8, js.token), .token_id = js.token_id, .top = tops };
    }
    var psha: [64]u8 = undefined;
    @memcpy(&psha, jp.prompt_sha256);
    var claimed: [64]u8 = undefined;
    @memcpy(&claimed, jp.pack_sha256);

    const pack: math.KlPack = .{
        .schema_version = jp.schema_version,
        .model = try a.dupe(u8, jp.model),
        .prompt_sha256 = psha,
        .top_k = jp.top_k,
        .steps = steps,
        .pack_sha256 = claimed,
    };
    const expected = math.computePackSha256(pack);
    if (!std.mem.eql(u8, &expected, &claimed)) return error.KlPackSealMismatch;
    try math.validatePackEvidence(a, pack);
    return pack;
}

/// Reads and integrity-verifies a `.kl.json` or `.kl.json.gz` file from disk.
pub fn readPackFile(a: Allocator, io: std.Io, path: []const u8) !math.KlPack {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_pack_bytes));
    const is_gz = (raw.len >= 2 and raw[0] == 0x1f and raw[1] == 0x8b) or std.mem.endsWith(u8, path, ".gz");
    const json_bytes = if (is_gz) try gzipDecompressAlloc(a, raw) else raw;
    return parseAndVerifyPackJson(a, json_bytes);
}

fn jsonFloat(val: ?std.json.Value) ?f64 {
    const v = val orelse return null;
    return switch (v) {
        .float => |x| if (std.math.isFinite(x)) x else null,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

/// Parses an OpenAI `/v1/chat/completions` JSON reply with `logprobs.content` into a self-digested KlPack.
pub fn packFromCompletionBody(
    a: Allocator,
    model: []const u8,
    prompt: []const u8,
    top_k: u8,
    body: []const u8,
) !math.KlPack {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return error.InvalidResponse;
    if (parsed.value != .object) return error.InvalidResponse;
    const root = parsed.value.object;
    const choices = root.get("choices") orelse return error.InvalidResponse;
    if (choices != .array or choices.array.items.len == 0 or choices.array.items[0] != .object) {
        return error.InvalidResponse;
    }
    const lp_val = choices.array.items[0].object.get("logprobs") orelse return error.MissingLogprobEvidence;
    if (lp_val != .object) return error.MissingLogprobEvidence;
    const rows = lp_val.object.get("content") orelse return error.MissingLogprobEvidence;
    if (rows != .array or rows.array.items.len == 0) return error.MissingLogprobEvidence;

    if (top_k == 0) return error.InvalidKlPackTopK;
    var token_ids: ?[]const std.json.Value = null;
    if (root.get("tensorfold")) |tf| if (tf == .object) {
        if (tf.object.get("token_ids")) |ids| {
            if (ids != .array) return error.InvalidTokenId;
            for (ids.array.items) |item| {
                if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) {
                    return error.InvalidTokenId;
                }
            }
            token_ids = ids.array.items;
        }
    };

    const steps = try a.alloc(math.StepDist, rows.array.items.len);
    for (rows.array.items, 0..) |row, i| {
        if (row != .object) return error.MissingLogprobEvidence;
        const tok_v = row.object.get("token") orelse return error.MissingLogprobEvidence;
        if (tok_v != .string) return error.MissingLogprobEvidence;
        const alts_v = row.object.get("top_logprobs") orelse return error.MissingLogprobEvidence;
        if (alts_v != .array or alts_v.array.items.len == 0) return error.MissingLogprobEvidence;
        const k = @min(alts_v.array.items.len, @as(usize, top_k));
        const tops = try a.alloc(math.TopLogprob, k);
        for (alts_v.array.items[0..k], 0..) |alt, j| {
            if (alt != .object) return error.MissingLogprobEvidence;
            const atok = alt.object.get("token") orelse return error.MissingLogprobEvidence;
            if (atok != .string) return error.MissingLogprobEvidence;
            const lp = jsonFloat(alt.object.get("logprob")) orelse return error.MissingLogprobEvidence;
            tops[j] = .{ .token = try a.dupe(u8, atok.string), .logprob = lp };
        }
        const tid: ?u32 = if (token_ids) |ids|
            if (i < ids.len) @intCast(ids[i].integer) else null
        else
            null;
        steps[i] = .{ .token = try a.dupe(u8, tok_v.string), .token_id = tid, .top = tops };
    }

    var pack: math.KlPack = .{
        .model = try a.dupe(u8, model),
        .prompt_sha256 = seal.sha256Hex(prompt),
        .top_k = top_k,
        .steps = steps,
        .pack_sha256 = @splat('0'),
    };
    try math.validatePackEvidence(a, pack);
    pack.pack_sha256 = math.computePackSha256(pack);
    return pack;
}

fn writeJsonStr(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}

/// Emits a compact top-K KL drift pack from a live `/v1/chat/completions` endpoint.
pub fn runEmit(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    url: []const u8,
    model: []const u8,
    prompt: []const u8,
    max_tokens: u32,
    top_k: u8,
    api_key: ?[]const u8,
    timeout_s: u32,
    out_path: ?[]const u8,
    as_json: bool,
) !u8 {
    const endpoint = doctor_http.buildApiUrl(a, url, "/chat/completions") catch |e| {
        try err_w.print("tensorfold verify --kl-pack: invalid URL: {s}\n", .{@errorName(e)});
        return 1;
    };
    var body_w: std.Io.Writer.Allocating = .init(a);
    const bw = &body_w.writer;
    try bw.writeAll("{\"model\":");
    try writeJsonStr(bw, model);
    try bw.writeAll(",\"messages\":[{\"role\":\"user\",\"content\":");
    try writeJsonStr(bw, prompt);
    try bw.print(
        "}}],\"max_tokens\":{d},\"temperature\":0,\"stream\":false,\"return_token_ids\":true," ++
            "\"ignore_eos\":true,\"logprobs\":true,\"top_logprobs\":{d}}}",
        .{ max_tokens, top_k },
    );
    const resp = doctor_http.requestJson(a, io, .POST, endpoint, body_w.written(), api_key, timeout_s) catch |e| {
        try err_w.print("tensorfold verify --kl-pack: request failed: {s}\n", .{@errorName(e)});
        return 1;
    };
    if (resp.status_code < 200 or resp.status_code >= 300) {
        try err_w.print("tensorfold verify --kl-pack: server returned HTTP {d}\n", .{resp.status_code});
        return 1;
    }
    const pack = packFromCompletionBody(a, model, prompt, top_k, resp.body) catch |e| {
        try err_w.print("tensorfold verify --kl-pack: response parse error: {s}\n", .{@errorName(e)});
        return 1;
    };
    if (out_path) |p| {
        writePackFile(a, io, p, pack) catch |e| {
            try err_w.print("tensorfold verify --kl-pack: cannot write '{s}': {s}\n", .{ p, @errorName(e) });
            return 1;
        };
    }
    if (as_json) {
        const json = try encodePackJsonAlloc(a, pack);
        try out.print("{s}\n", .{json});
    } else {
        try out.print("KL Pack emitted: model={s} steps={d} top_k={d} sha256={s}\n", .{
            pack.model,
            pack.steps.len,
            pack.top_k,
            &pack.pack_sha256,
        });
    }
    return 0;
}

fn finiteOrNull(v: f64) ?f64 {
    return if (std.math.isFinite(v)) v else null;
}

/// Encodes a PackDiff as RFC 8259-valid JSON, mapping non-finite KL to `null` with `kl_infinite: true`.
pub fn encodeDiffJsonAlloc(a: Allocator, diff: math.PackDiff) ![]u8 {
    const JsonStepDiff = struct {
        step_index: usize,
        kl_nats: ?f64,
        kl_infinite: bool,
        jsd_bits: f64,
        top1_match: bool,
        base_top1: []const u8,
        cand_top1: []const u8,
    };
    const JsonPackDiff = struct {
        schema_version: u32,
        verdict: []const u8,
        baseline_model: []const u8,
        candidate_model: []const u8,
        prompt_match: bool,
        steps_compared: usize,
        mean_kl_nats: ?f64,
        max_kl_nats: ?f64,
        p95_kl_nats: ?f64,
        kl_infinite: bool,
        mean_jsd_bits: f64,
        max_jsd_bits: f64,
        top1_match_rate: f64,
        first_top1_diff_index: ?usize,
        max_kl_limit: f64,
        max_jsd_limit: f64,
        detail: []const u8,
        step_diffs: []const JsonStepDiff,
    };
    const jsteps = try a.alloc(JsonStepDiff, diff.step_diffs.len);
    for (diff.step_diffs, 0..) |s, i| {
        jsteps[i] = .{
            .step_index = s.step_index,
            .kl_nats = finiteOrNull(s.kl_nats),
            .kl_infinite = !std.math.isFinite(s.kl_nats),
            .jsd_bits = s.jsd_bits,
            .top1_match = s.top1_match,
            .base_top1 = s.base_top1,
            .cand_top1 = s.cand_top1,
        };
    }
    return std.json.Stringify.valueAlloc(a, JsonPackDiff{
        .schema_version = diff.schema_version,
        .verdict = diff.verdict,
        .baseline_model = diff.baseline_model,
        .candidate_model = diff.candidate_model,
        .prompt_match = diff.prompt_match,
        .steps_compared = diff.steps_compared,
        .mean_kl_nats = finiteOrNull(diff.mean_kl_nats),
        .max_kl_nats = finiteOrNull(diff.max_kl_nats),
        .p95_kl_nats = finiteOrNull(diff.p95_kl_nats),
        .kl_infinite = !std.math.isFinite(diff.max_kl_nats),
        .mean_jsd_bits = diff.mean_jsd_bits,
        .max_jsd_bits = diff.max_jsd_bits,
        .top1_match_rate = diff.top1_match_rate,
        .first_top1_diff_index = diff.first_top1_diff_index,
        .max_kl_limit = diff.max_kl_limit,
        .max_jsd_limit = diff.max_jsd_limit,
        .detail = diff.detail,
        .step_diffs = jsteps,
    }, .{ .whitespace = .indent_2 });
}

/// Diffs two saved `.kl.json`/`.kl.json.gz` packs and exits 0 on pass or 1 on drift/integrity failure.
pub fn runDiff(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    baseline_path: []const u8,
    candidate_path: []const u8,
    max_kl: f64,
    max_jsd: f64,
    as_json: bool,
) !u8 {
    const base = readPackFile(a, io, baseline_path) catch |e| {
        try err_w.print("tensorfold verify --kl-pack: baseline '{s}' error: {s}\n", .{ baseline_path, @errorName(e) });
        return 1;
    };
    const cand = readPackFile(a, io, candidate_path) catch |e| {
        const msg = "tensorfold verify --kl-pack: candidate '{s}' error: {s}\n";
        try err_w.print(msg, .{ candidate_path, @errorName(e) });
        return 1;
    };
    const diff = try math.diffPacks(a, base, cand, max_kl, max_jsd);
    if (as_json) {
        const json = try encodeDiffJsonAlloc(a, diff);
        try out.print("{s}\n", .{json});
    } else {
        try out.print("TensorFold KL/JSD Drift Pack Diff\n", .{});
        try out.print("  Steps: {d}  Prompt match: {}  Top-1 match: {d:.2}%\n", .{
            diff.steps_compared,
            diff.prompt_match,
            diff.top1_match_rate * 100.0,
        });
        try out.print("  Forward KL (nats): mean={d:.6} p95={d:.6} max={d:.6} (limit {d:.6})\n", .{
            diff.mean_kl_nats,
            diff.p95_kl_nats,
            diff.max_kl_nats,
            diff.max_kl_limit,
        });
        try out.print("  JSD (bits):        mean={d:.6} max={d:.6} (limit {d:.6})\n", .{
            diff.mean_jsd_bits,
            diff.max_jsd_bits,
            diff.max_jsd_limit,
        });
        if (diff.first_top1_diff_index) |idx| {
            try out.print("  First top-1 diff:  step {d}\n", .{idx});
        }
        try out.print("Verdict: {s} ({s})\n", .{ diff.verdict, diff.detail });
    }
    return if (std.mem.eql(u8, diff.verdict, "PASS")) 0 else 1;
}

pub const PlantedDefect = struct {
    file: []const u8,
    defect_id: []const u8,
    marker: []const u8,
};

pub const PlantedEvalOutcome = struct {
    total: usize,
    matched: usize,
    false_positives: usize,
    passed: bool,
};

/// Evaluates whether a candidate report recovered every seeded cross-file planted defect without hallucinating extras.
pub fn evalPlantedDefects(expected: []const PlantedDefect, reported_ids: []const []const u8) PlantedEvalOutcome {
    var matched: usize = 0;
    for (expected) |exp| {
        for (reported_ids) |rid| {
            if (std.mem.eql(u8, rid, exp.defect_id)) {
                matched += 1;
                break;
            }
        }
    }
    var false_pos: usize = 0;
    for (reported_ids) |rid| {
        var known = false;
        for (expected) |exp| {
            if (std.mem.eql(u8, rid, exp.defect_id)) {
                known = true;
                break;
            }
        }
        if (!known) false_pos += 1;
    }
    return .{
        .total = expected.len,
        .matched = matched,
        .false_positives = false_pos,
        .passed = matched == expected.len and false_pos == 0,
    };
}

pub const InvariantPin = struct {
    key: []const u8,
    required_value: []const u8,
};

pub const AntiDriftOutcome = struct {
    checked: usize,
    preserved: usize,
    drifted_key: ?[]const u8 = null,
    passed: bool,
};

/// Evaluates an anti-drift episode by parsing exact key=value records and rejecting duplicates or value drift.
pub fn evalAntiDriftEpisode(pins: []const InvariantPin, candidate_state: []const u8) AntiDriftOutcome {
    var preserved: usize = 0;
    var drifted: ?[]const u8 = null;
    for (pins) |pin| {
        var matches: usize = 0;
        var matched_val: []const u8 = "";
        var segs = std.mem.tokenizeAny(u8, candidate_state, ";\r\n");
        while (segs.next()) |raw_seg| {
            const seg = std.mem.trim(u8, raw_seg, " \t");
            if (seg.len == 0) continue;
            const eq = std.mem.indexOfScalar(u8, seg, '=') orelse continue;
            const k = std.mem.trim(u8, seg[0..eq], " \t");
            const v = std.mem.trim(u8, seg[eq + 1 ..], " \t");
            if (std.mem.eql(u8, k, pin.key)) {
                matches += 1;
                matched_val = v;
            }
        }
        if (matches == 1 and std.mem.eql(u8, matched_val, pin.required_value)) {
            preserved += 1;
        } else if (drifted == null) {
            drifted = pin.key;
        }
    }
    return .{
        .checked = pins.len,
        .preserved = preserved,
        .drifted_key = drifted,
        .passed = preserved == pins.len,
    };
}
