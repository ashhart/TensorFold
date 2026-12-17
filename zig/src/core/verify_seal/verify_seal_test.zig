const std = @import("std");
const t = std.testing;
const seal = @import("seal.zig");
const hud = @import("hud.zig");
const a = t.allocator;

fn fixture() seal.Payload {
    return .{
        .model_sha256 = @splat(0x42),
        .prompt_tokens = &.{ 1, 7, 42 },
        .generated_tokens = &.{ 5, 9, 11 },
        .top_logprob_bits = &.{ 0xbf800000, 0xc0000000, 0xbe800000 },
        .backend_id = .cpu,
    };
}

fn normalHud() hud.Input {
    return .{
        .seal_status = .verified,
        .decode = .{ .tokens = 32, .milliseconds = 500 },
        .cold_prefill = .{ .tokens = 2048, .milliseconds = 250 },
        .cache_restore = .{ .tokens = 1024, .milliseconds = 10 },
        .bandwidth_bytes_per_second = 600,
        .silicon_ceiling_bytes_per_second = 800,
        .speculative_accepted = 3,
        .speculative_proposed = 4,
        .residency = .{ .vram_bytes = 100, .ram_bytes = 200, .nvme_bytes = 300 },
    };
}

fn diagnostic(comparison: seal.Comparison, field: seal.Field, step: ?usize) !seal.Mismatch {
    try t.expect(comparison == .mismatch);
    const diff = comparison.mismatch;
    try t.expectEqual(field, diff.field);
    try t.expectEqual(step, diff.step);
    return diff;
}

test "canonical digest matches an independent SHA256 vector" {
    const original = try seal.build(a, fixture());
    const hex = std.fmt.bytesToHex(original.digest, .lower);
    try t.expectEqualStrings("0cd0bbbe609dd9c5be09daa0ab8b650ce5753e7a6da53d5d823e2feeab7e4247", &hex);
}

test "exact parity across CPU CUDA Metal prefix resume and speculative decode" {
    const reference = try seal.build(a, fixture());
    const variants = [_]struct { backend: seal.Backend, kv: seal.KvMode, spec: seal.SpeculativeMode }{
        .{ .backend = .cpu, .kv = .fresh, .spec = .disabled },
        .{ .backend = .cuda, .kv = .fresh, .spec = .disabled },
        .{ .backend = .metal, .kv = .fresh, .spec = .disabled },
        .{ .backend = .cuda, .kv = .prefix_cache_resume, .spec = .disabled },
        .{ .backend = .metal, .kv = .fresh, .spec = .enabled },
    };
    for (variants, 0..) |variant, index| {
        var input = fixture();
        input.backend_id = variant.backend;
        input.kv_mode = variant.kv;
        input.speculative_mode = variant.spec;
        const candidate = try seal.build(a, input);
        try t.expect(try seal.compareSeals(a, reference, candidate) == .equal);
        try t.expectEqual(index == 0, std.mem.eql(u8, &reference.digest, &candidate.digest));
    }
}

test "single bit tamper is refused and a valid divergent seal identifies exact bits" {
    var bits = [_]u32{ 0xbf800000, 0xc0000000, 0xbe800000 };
    var input = fixture();
    input.top_logprob_bits = &bits;
    const original = try seal.build(a, input);
    bits[1] ^= 1;
    try t.expectError(error.DigestMismatch, seal.verify(a, original));
    try t.expectError(error.DigestMismatch, seal.toJson(a, original));
    try t.expectError(error.DigestMismatch, seal.compareSeals(a, original, original));
    const reference = try seal.build(a, fixture());
    const candidate = try seal.build(a, input);
    const diff = try diagnostic(try seal.compareSeals(a, reference, candidate), .top_logprob_bits, 1);
    try t.expectEqual(@as(u32, 1), diff.bit_diff);
    try t.expectEqual(@as(u64, 0xc0000000), diff.expected);
    try t.expectEqual(@as(u64, 0xc0000001), diff.actual);
}

test "first differing token and signed token delta including full u32 range" {
    const reference = try seal.build(a, fixture());
    var input = fixture();
    input.generated_tokens = &.{ 5, 10, 99 };
    const candidate = try seal.build(a, input);
    const diff = try diagnostic(try seal.compareSeals(a, reference, candidate), .generated_token, 1);
    try t.expectEqual(@as(?i64, 1), diff.token_delta);
    try t.expectEqual(@as(u32, 9 ^ 10), diff.bit_diff);
    input.generated_tokens = &.{ std.math.maxInt(u32), 9, 11 };
    const high = try seal.build(a, input);
    const extreme = try diagnostic(try seal.compareSeals(a, high, reference), .generated_token, 0);
    try t.expectEqual(@as(?i64, -4294967290), extreme.token_delta);
}

test "earliest logprob divergence precedes a later token mismatch" {
    const reference = try seal.build(a, fixture());
    var input = fixture();
    input.top_logprob_bits = &.{ 0xbf800001, 0xc0000000, 0xbe800000 };
    input.generated_tokens = &.{ 5, 10, 11 };
    _ = try diagnostic(try seal.compareSeals(a, reference, try seal.build(a, input)), .top_logprob_bits, 0);
}

test "identity prompt and output length mismatches are diagnosed" {
    const reference = try seal.build(a, fixture());
    var input = fixture();
    input.model_sha256[4] ^= 1;
    _ = try diagnostic(try seal.compareSeals(a, reference, try seal.build(a, input)), .model_sha256, 4);
    input = fixture();
    input.weight_format = .bf16;
    _ = try diagnostic(try seal.compareSeals(a, reference, try seal.build(a, input)), .weight_format, null);
    input = fixture();
    input.prompt_tokens = &.{ 1, 8, 42 };
    const diff = try diagnostic(try seal.compareSeals(a, reference, try seal.build(a, input)), .prompt_token, 1);
    try t.expectEqual(@as(?i64, 1), diff.token_delta);
    input.prompt_tokens = &.{ 1, 7 };
    _ = try diagnostic(try seal.compareSeals(a, reference, try seal.build(a, input)), .prompt_length, 2);
    input = fixture();
    input.generated_tokens = &.{ 5, 9 };
    input.top_logprob_bits = input.top_logprob_bits[0..2];
    const short = try seal.build(a, input);
    _ = try diagnostic(try seal.compareSeals(a, reference, short), .generated_length, 2);
    _ = try diagnostic(try seal.compareSeals(a, short, reference), .generated_length, 2);
}

test "every identity and provenance field is covered by the digest" {
    const original = try seal.build(a, fixture());
    for (0..8) |field| {
        var changed = original;
        switch (field) {
            0 => changed.payload.model_sha256[0] ^= 1,
            1 => changed.payload.weight_format = .f32,
            2 => changed.payload.prompt_tokens = &.{ 1, 7, 43 },
            3 => changed.payload.generated_tokens = &.{ 5, 9, 12 },
            4 => changed.payload.top_logprob_bits = &.{ 0xbf800001, 0xc0000000, 0xbe800000 },
            5 => changed.payload.backend_id = .cuda,
            6 => changed.payload.kv_mode = .prefix_cache_resume,
            7 => changed.payload.speculative_mode = .enabled,
            else => unreachable,
        }
        try t.expectError(error.DigestMismatch, seal.verify(a, changed));
    }
    var changed = original;
    changed.digest[31] ^= 1;
    try t.expectError(error.DigestMismatch, seal.verify(a, changed));
}

test "all IEEE nonfinite classes are refused before allocation" {
    const patterns = [_]u32{ 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001 };
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    for (patterns) |bits| {
        var input = fixture();
        input.top_logprob_bits = &.{ 0xbf800000, bits, 0xbe800000 };
        try t.expectError(error.NonFiniteLogprob, seal.build(failing.allocator(), input));
        const invalid: seal.Seal = .{ .payload = input, .digest = @splat(0) };
        try t.expectError(error.NonFiniteLogprob, seal.verify(a, invalid));
    }
    var input = fixture();
    input.top_logprob_bits = &.{};
    try t.expectError(error.InvalidStepCount, seal.build(a, input));
    input = fixture();
    input.schema = 2;
    try t.expectError(error.UnsupportedSchema, seal.build(a, input));
}

test "signed zero and subnormal bits survive and signed zero parity is strict" {
    var input = fixture();
    input.top_logprob_bits = &.{ 0, 1, 0x80000001 };
    const positive = try seal.build(a, input);
    const json = try seal.toJson(a, positive);
    defer a.free(json);
    const parsed = try seal.fromJson(a, json);
    defer parsed.deinit();
    try t.expectEqualSlices(u32, input.top_logprob_bits, parsed.seal.payload.top_logprob_bits);
    input.top_logprob_bits = &.{ 0x80000000, 1, 0x80000001 };
    const negative = try seal.build(a, input);
    const diff = try diagnostic(try seal.compareSeals(a, positive, negative), .top_logprob_bits, 0);
    try t.expectEqual(@as(u32, 0x80000000), diff.bit_diff);
}

test "canonical JSON round trip owns its inputs and is deterministic" {
    const original = try seal.build(a, fixture());
    const first = try seal.toJson(a, original);
    defer a.free(first);
    const copied = try a.dupe(u8, first);
    const parsed = try seal.fromJson(a, copied);
    defer parsed.deinit();
    @memset(copied, 'x');
    a.free(copied);
    const second = try seal.toJson(a, parsed.seal);
    defer a.free(second);
    try t.expectEqualStrings(first, second);
    try t.expect(try seal.compareSeals(a, original, parsed.seal) == .equal);
}

test "JSON digest tampering and noncanonical representations are refused" {
    const original = try seal.build(a, fixture());
    const json = try seal.toJson(a, original);
    defer a.free(json);
    json[json.len - 3] = if (json[json.len - 3] == '0') '1' else '0';
    try t.expectError(error.DigestMismatch, seal.fromJson(a, json));
    json[json.len - 3] = 'z';
    try t.expectError(error.InvalidDigest, seal.fromJson(a, json));
    const valid = try seal.toJson(a, original);
    defer a.free(valid);
    const padded = try std.fmt.allocPrint(a, " {s}", .{valid});
    defer a.free(padded);
    try t.expectError(error.NonCanonicalJson, seal.fromJson(a, padded));
    const duplicate = try std.fmt.allocPrint(a, "{{\"sha256\":\"x\",{s}", .{valid[1..]});
    defer a.free(duplicate);
    try t.expectError(error.DuplicateField, seal.fromJson(a, duplicate));
    const unknown = try std.fmt.allocPrint(a, "{{\"unknown\":0,{s}", .{valid[1..]});
    defer a.free(unknown);
    try t.expectError(error.UnknownField, seal.fromJson(a, unknown));
    try t.expectError(error.UnexpectedEndOfInput, seal.fromJson(a, valid[0 .. valid.len - 1]));
}

test "JSON validation refuses nonfinite bits and inconsistent steps before hashing" {
    const original = try seal.build(a, fixture());
    const json = try seal.toJson(a, original);
    defer a.free(json);
    const at = std.mem.indexOf(u8, json, "3212836864").?;
    @memcpy(json[at .. at + 10], "2139095040");
    try t.expectError(error.NonFiniteLogprob, seal.fromJson(a, json));
    @memcpy(json[at .. at + 10], "3212836864");
    const short = try std.fmt.allocPrint(a, "{s}{s}", .{ json[0..at], json[at + 11 ..] });
    defer a.free(short);
    try t.expectError(error.InvalidStepCount, seal.fromJson(a, short));
    const upper = try a.dupe(u8, json);
    defer a.free(upper);
    for (upper[upper.len - 66 .. upper.len - 2]) |*c| c.* = std.ascii.toUpper(c.*);
    try t.expectError(error.NonCanonicalJson, seal.fromJson(a, upper));
}

test "empty prompt and empty decode remain valid receipts" {
    var input = fixture();
    input.prompt_tokens = &.{};
    input.generated_tokens = &.{};
    input.top_logprob_bits = &.{};
    const original = try seal.build(a, input);
    const json = try seal.toJson(a, original);
    defer a.free(json);
    const parsed = try seal.fromJson(a, json);
    defer parsed.deinit();
    try t.expect(try seal.compareSeals(a, original, parsed.seal) == .equal);
}

test "normal HUD terminal and structured JSON carry separate cold and restored rates" {
    const input = normalHud();
    const line = try hud.terminal(a, input);
    defer a.free(line);
    try t.expectEqualStrings("TFQ seal=verified decode=64.00tok/s cold=250.00ms/8192.00tok/s restore=10.00ms/102400.00tok/s bw=75.00% spec=75.00% VRAM=100B RAM=200B NVMe=300B", line);
    const json = try hud.toJson(a, input);
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(hud.Snapshot, a, json, .{});
    defer parsed.deinit();
    try t.expectEqualStrings("TFQ", parsed.value.format);
    try t.expectEqual(@as(f64, 64), parsed.value.decode.tokens_per_second);
    try t.expectEqual(@as(f64, 8192), parsed.value.cold_prefill.tokens_per_second);
    try t.expectEqual(@as(f64, 102400), parsed.value.cache_restore.tokens_per_second);
    const repeated = try hud.toJson(a, input);
    defer a.free(repeated);
    try t.expectEqualStrings(json, repeated);
}

test "zero HUD and resumed-only workloads retain status and residency" {
    const empty = hud.snapshot(.{});
    try t.expectEqual(@as(f64, 0), empty.decode.tokens_per_second);
    try t.expectEqual(@as(f64, 0), empty.bandwidth_percent);
    try t.expectEqual(@as(f64, 0), empty.speculative_acceptance_percent);
    var input: hud.Input = .{ .seal_status = .mismatch };
    input.cache_restore = .{ .tokens = 4096, .milliseconds = 8 };
    const resumed = hud.snapshot(input);
    try t.expectEqual(@as(f64, 0), resumed.cold_prefill.tokens_per_second);
    try t.expectEqual(@as(f64, 512000), resumed.cache_restore.tokens_per_second);
    for ([_]hud.Input{ .{}, input }) |workload| {
        const line = try hud.terminal(a, workload);
        defer a.free(line);
        const json = try hud.toJson(a, workload);
        defer a.free(json);
        try t.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
        try t.expect(std.mem.indexOf(u8, line, @tagName(workload.seal_status)) != null);
    }
}

test "saturated and nonfinite HUD telemetry cannot overflow or emit NaN" {
    var input = normalHud();
    input.decode = .{ .tokens = std.math.maxInt(u64), .milliseconds = 1e-300 };
    input.bandwidth_bytes_per_second = 1e308;
    input.silicon_ceiling_bytes_per_second = 1e-308;
    input.speculative_accepted = std.math.maxInt(u64);
    input.speculative_proposed = 1;
    input.residency = .{ .vram_bytes = std.math.maxInt(u64), .ram_bytes = std.math.maxInt(u64), .nvme_bytes = std.math.maxInt(u64) };
    const saturated = hud.snapshot(input);
    try t.expectEqual(hud.display_limit, saturated.decode.tokens_per_second);
    try t.expectEqual(@as(f64, 100), saturated.bandwidth_percent);
    try t.expectEqual(@as(f64, 100), saturated.speculative_acceptance_percent);
    const line = try hud.terminal(a, input);
    defer a.free(line);
    try t.expect(std.mem.indexOf(u8, line, "18446744073709551615B") != null);
    const saturated_json = try hud.toJson(a, input);
    defer a.free(saturated_json);
    const saturated_parsed = try std.json.parseFromSlice(hud.Snapshot, a, saturated_json, .{});
    defer saturated_parsed.deinit();
    try t.expectEqual(std.math.maxInt(u64), saturated_parsed.value.residency.nvme_bytes);
    const invalid = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), -1, -0.0, 0 };
    for (invalid) |value| {
        input.decode.milliseconds = value;
        input.cold_prefill.milliseconds = value;
        input.cache_restore.milliseconds = value;
        input.bandwidth_bytes_per_second = value;
        input.silicon_ceiling_bytes_per_second = value;
        const snapshot = hud.snapshot(input);
        try t.expectEqual(@as(f64, 0), snapshot.decode.tokens_per_second);
        try t.expectEqual(@as(f64, 0), snapshot.cold_prefill.ms);
        try t.expectEqual(@as(f64, 0), snapshot.cache_restore.ms);
        try t.expectEqual(@as(f64, 0), snapshot.bandwidth_percent);
        const json = try hud.toJson(a, input);
        defer a.free(json);
        const parsed = try std.json.parseFromSlice(hud.Snapshot, a, json, .{});
        defer parsed.deinit();
        try t.expect(std.math.isFinite(parsed.value.decode.tokens_per_second));
        input.bandwidth_bytes_per_second = 600;
        try t.expectEqual(@as(f64, 0), hud.snapshot(input).bandwidth_percent);
    }
    input.decode = .{ .tokens = 1000, .milliseconds = 1e20 };
    try t.expectEqual(hud.display_limit, hud.snapshot(input).decode.ms);
    try t.expectEqual(@as(f64, 1e-14), hud.snapshot(input).decode.tokens_per_second);
}

fn allocationTrial(allocator: std.mem.Allocator) !void {
    const original = try seal.build(allocator, fixture());
    const json = try seal.toJson(allocator, original);
    defer allocator.free(json);
    const parsed = try seal.fromJson(allocator, json);
    defer parsed.deinit();
    try seal.verify(allocator, parsed.seal);
    _ = try seal.compareSeals(allocator, original, parsed.seal);
    const line = try hud.terminal(allocator, normalHud());
    defer allocator.free(line);
    const snapshot = try hud.toJson(allocator, normalHud());
    defer allocator.free(snapshot);
}

fn refusalTrial(allocator: std.mem.Allocator, json: []const u8) !void {
    if (seal.fromJson(allocator, json)) |parsed| {
        parsed.deinit();
        return error.ExpectedDigestMismatch;
    } else |err| switch (err) {
        error.DigestMismatch => {},
        else => return err,
    }
}

test "all allocation failures release receipt parser and formatter storage" {
    try t.checkAllAllocationFailures(a, allocationTrial, .{});
    const original = try seal.build(a, fixture());
    const json = try seal.toJson(a, original);
    defer a.free(json);
    json[json.len - 3] = if (json[json.len - 3] == '0') '1' else '0';
    try t.checkAllAllocationFailures(a, refusalTrial, .{json});
}
