//! Host tests for sealed recipes and serve's loader: tampering, stale builds, other devices, corrupt files, opt-out.

const std = @import("std");
const recipe = @import("tune_recipe.zig");
const loader = @import("tune_loader.zig");
const fingerprint = @import("tune_fingerprint.zig");
const registry = @import("tune_registry.zig");
const sample_fp = @import("tune_registry_test.zig").sample_fp;

const a = std.testing.allocator;
const io = std.testing.io;
const target: registry.Target = .{ .backend = .cuda, .sm = 120, .model_type = "qwen3_5" };
const hex_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const hex_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const hex_c = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

const fp_id = blk: {
    @setEvalBranchQuota(1_000_000);
    break :blk fingerprint.id(sample_fp);
};
const overrides = [_]recipe.Override{ .{ .name = "TF_QWEN_DECODE_W2", .value = "1" }, .{ .name = "TF_QWEN_PDL", .value = "1" } };

fn sampleBody() recipe.Body {
    return .{
        .fingerprint_id = &fp_id,
        .fingerprint = sample_fp,
        .overrides = &overrides,
        .receipt = .{
            .corpus_sha256 = hex_a,
            .prompts = 8,
            .tokens_sha256 = hex_b,
            .logits_sha256 = hex_c,
            .logit_evidence = .logprobs,
            .baseline_tok_s = 100.0,
            .candidate_tok_s = 106.5,
            .baseline_ttft_ms = 41.25,
            .candidate_ttft_ms = 40.5,
            .gain_pct = 6.5,
            .min_gain_pct = 3.0,
        },
        .created_utc = "2026-12-13T12:00:00Z",
    };
}

test "tune recipe: an encoded recipe decodes, keeps its seal and verifies on its own fingerprint" {
    const bytes = try recipe.encode(a, sampleBody());
    defer a.free(bytes);
    var d = try recipe.decode(a, bytes);
    defer d.deinit();
    try recipe.verify(d.body(), sample_fp, target);
    try std.testing.expectEqualStrings("TF_QWEN_PDL", d.body().overrides[1].name);
    try std.testing.expectEqual(recipe.Evidence.logprobs, d.body().receipt.logit_evidence);
    try std.testing.expectEqual(@as(f64, 41.25), d.body().receipt.baseline_ttft_ms);
    const again = try recipe.encode(a, d.body());
    defer a.free(again);
    try std.testing.expectEqualStrings(bytes, again);
}

fn replaceOnce(text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, text, from).?;
    return std.mem.concat(a, u8, &.{ text[0..at], to, text[at + from.len ..] });
}

test "tune recipe: any edited value, an unknown field or another schema is refused before use" {
    const bytes = try recipe.encode(a, sampleBody());
    defer a.free(bytes);
    const edits = [_][2][]const u8{
        .{ "\"value\": \"1\"", "\"value\": \"0\"" },
        .{ "106.5", "116.5" },
        .{ "\"prompts\": 8", "\"prompts\": 9" },
        .{ "RTX 5090", "RTX 5080" },
        .{ "\"logprobs\"", "\"full_logits\"" },
    };
    for (edits) |e| {
        const edited = try replaceOnce(bytes, e[0], e[1]);
        defer a.free(edited);
        try std.testing.expectError(error.Tampered, recipe.decode(a, edited));
    }
    const extra = try replaceOnce(bytes, "\"sha256\"", "\"note\": \"x\",\n  \"sha256\"");
    defer a.free(extra);
    try std.testing.expectError(error.Malformed, recipe.decode(a, extra));
    const schema = try replaceOnce(bytes, "\"schema_version\": 1", "\"schema_version\": 2");
    defer a.free(schema);
    try std.testing.expectError(error.UnsupportedSchema, recipe.decode(a, schema));
    for ([_][]const u8{ "", "{", "[]", "{\"recipe\":{},\"sha256\":\"\"}", bytes[0 .. bytes.len / 2] }) |bad| {
        try std.testing.expectError(error.Malformed, recipe.decode(a, bad));
    }
    const huge = try a.alloc(u8, recipe.max_file_bytes + 1);
    defer a.free(huge);
    @memset(huge, ' ');
    try std.testing.expectError(error.Malformed, recipe.decode(a, huge));
}

test "tune recipe: another device, a stale engine build or another checkpoint is refused by part" {
    var other = sample_fp;
    other.device = "NVIDIA GeForce RTX 4090";
    try std.testing.expectError(error.DeviceMismatch, recipe.verify(sampleBody(), other, target));
    other = sample_fp;
    other.driver = "590.10.01";
    try std.testing.expectError(error.DeviceMismatch, recipe.verify(sampleBody(), other, target));
    other = sample_fp;
    other.engine = "1.4.1";
    try std.testing.expectError(error.EngineMismatch, recipe.verify(sampleBody(), other, target));
    other = sample_fp;
    other.model_id = hex_a;
    try std.testing.expectError(error.ModelMismatch, recipe.verify(sampleBody(), other, target));
    var body = sampleBody();
    body.fingerprint_id = hex_a;
    try std.testing.expectError(error.FingerprintInconsistent, recipe.verify(body, sample_fp, target));
}

test "tune recipe: a gain under the 3% floor, an inconsistent receipt or a non-exact override is refused" {
    var body = sampleBody();
    body.receipt.min_gain_pct = 2.0;
    body.receipt.gain_pct = 2.5;
    body.receipt.candidate_tok_s = 102.5;
    try std.testing.expectError(error.BelowGainFloor, recipe.verify(body, sample_fp, target));
    body = sampleBody();
    body.receipt.gain_pct = 2.9;
    try std.testing.expectError(error.BelowGainFloor, recipe.verify(body, sample_fp, target));
    body = sampleBody();
    body.receipt.candidate_tok_s = 102.0;
    try std.testing.expectError(error.BelowGainFloor, recipe.verify(body, sample_fp, target));
    body = sampleBody();
    body.receipt.prompts = 0;
    try std.testing.expectError(error.ReceiptInvalid, recipe.verify(body, sample_fp, target));
    body = sampleBody();
    body.receipt.tokens_sha256 = "abc";
    try std.testing.expectError(error.ReceiptInvalid, recipe.verify(body, sample_fp, target));
    body = sampleBody();
    body.receipt.baseline_tok_s = std.math.nan(f64);
    try std.testing.expectError(error.ReceiptInvalid, recipe.verify(body, sample_fp, target));
    body = sampleBody();
    body.overrides = &.{};
    try std.testing.expectError(error.NoOverrides, recipe.verify(body, sample_fp, target));
    const lossy = [_]recipe.Override{.{ .name = "TF_ANE_COLUMNS", .value = "64" }};
    body.overrides = &lossy;
    try std.testing.expectError(error.NotExact, recipe.verify(body, sample_fp, target));
    const twice = [_]recipe.Override{ overrides[0], overrides[0] };
    body.overrides = &twice;
    try std.testing.expectError(error.DuplicateOverride, recipe.verify(body, sample_fp, target));
    const off_family = [_]recipe.Override{.{ .name = "TF_GLM_GRAPHS", .value = "1" }};
    body.overrides = &off_family;
    try std.testing.expectError(error.GuardRefused, recipe.verify(body, sample_fp, target));
    try recipe.verify(body, null, null);
}

/// An environment map standing in for the process environment, with an optional failing name.
const FakeEnv = struct {
    map: std.StringArrayHashMapUnmanaged([]const u8) = .empty,
    fail_on: ?[]const u8 = null,
    unsets: usize = 0,

    fn deinit(f: *FakeEnv) void {
        for (f.map.keys(), f.map.values()) |k, v| {
            a.free(k);
            a.free(v);
        }
        f.map.deinit(a);
    }
    fn put(f: *FakeEnv, k: []const u8, v: []const u8) !void {
        try f.map.put(a, try a.dupe(u8, k), try a.dupe(u8, v));
    }
    fn setter(f: *FakeEnv) loader.Setter {
        return .{ .ctx = f, .getFn = get, .setFn = set, .unsetFn = unset };
    }
    fn get(raw: *anyopaque, name: [:0]const u8) ?[]const u8 {
        const f: *FakeEnv = @ptrCast(@alignCast(raw));
        return f.map.get(name);
    }
    fn set(raw: *anyopaque, name: [:0]const u8, value: [:0]const u8) bool {
        const f: *FakeEnv = @ptrCast(@alignCast(raw));
        if (f.fail_on) |n| if (std.mem.eql(u8, n, name)) return false;
        f.put(name, value) catch return false;
        return true;
    }
    fn unset(raw: *anyopaque, name: [:0]const u8) void {
        const f: *FakeEnv = @ptrCast(@alignCast(raw));
        f.unsets += 1;
        if (f.map.fetchSwapRemove(name)) |kv| {
            a.free(kv.key);
            a.free(kv.value);
        }
    }
};

fn tmpPath(tmp: *std.testing.TmpDir) ![:0]u8 {
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

test "tune loader: no recipe, no identity or an opt-out leave the environment untouched" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer a.free(dir);
    var env: FakeEnv = .{};
    defer env.deinit();
    var none = try loader.run(a, io, .{ .dir = dir, .live = sample_fp, .target = target }, env.setter());
    defer none.deinit(a);
    try std.testing.expectEqual(loader.Kind.none, none.kind);
    const saved = try recipe.save(a, io, dir, sampleBody());
    defer a.free(saved);
    var off = try loader.run(a, io, .{ .opt_out = true, .dir = dir, .live = sample_fp, .target = target }, env.setter());
    defer off.deinit(a);
    try std.testing.expectEqual(loader.Kind.off, off.kind);
    var nodir = try loader.run(a, io, .{ .dir = null, .live = sample_fp, .target = target }, env.setter());
    defer nodir.deinit(a);
    try std.testing.expectEqual(loader.Kind.unidentified, nodir.kind);
    var nofp = try loader.run(a, io, .{ .dir = dir, .live = null, .target = target }, env.setter());
    defer nofp.deinit(a);
    try std.testing.expectEqual(loader.Kind.unidentified, nofp.kind);
    try std.testing.expectEqual(@as(usize, 0), env.map.count());
    const line = try loader.describe(a, off);
    defer a.free(line);
    try std.testing.expect(std.mem.indexOf(u8, line, "serving defaults") != null);
}

test "tune loader: a matching recipe applies every setting, and an explicit environment value wins" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer a.free(dir);
    const saved = try recipe.save(a, io, dir, sampleBody());
    defer a.free(saved);
    var env: FakeEnv = .{};
    defer env.deinit();
    try env.put("TF_QWEN_PDL", "0");
    var r = try loader.run(a, io, .{ .dir = dir, .live = sample_fp, .target = target }, env.setter());
    defer r.deinit(a);
    try std.testing.expectEqual(loader.Kind.applied, r.kind);
    try std.testing.expectEqualStrings(saved, r.path.?);
    try std.testing.expectEqual(@as(u32, 1), r.applied);
    try std.testing.expectEqual(@as(u32, 1), r.kept);
    try std.testing.expectEqualStrings("1", env.map.get("TF_QWEN_DECODE_W2").?);
    try std.testing.expectEqualStrings("0", env.map.get("TF_QWEN_PDL").?);
    const line = try loader.describe(a, r);
    defer a.free(line);
    try std.testing.expect(std.mem.indexOf(u8, line, "+6.5%") != null);
}

test "tune loader: corrupt, tampered, stale or foreign recipes are ignored and change nothing" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer a.free(dir);
    const path = try recipe.save(a, io, dir, sampleBody());
    defer a.free(path);
    const good = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(recipe.max_file_bytes));
    defer a.free(good);
    const Case = struct { bytes: []const u8, why: []const u8 };
    const tampered = try replaceOnce(good, "\"value\": \"1\"", "\"value\": \"0\"");
    defer a.free(tampered);
    const cases = [_]Case{
        .{ .bytes = good[0 .. good.len / 3], .why = "Malformed" },
        .{ .bytes = "\x00\xff garbage", .why = "Malformed" },
        .{ .bytes = tampered, .why = "Tampered" },
    };
    var env: FakeEnv = .{};
    defer env.deinit();
    for (cases) |c| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = c.bytes });
        var r = try loader.run(a, io, .{ .dir = dir, .live = sample_fp, .target = target }, env.setter());
        defer r.deinit(a);
        try std.testing.expectEqual(loader.Kind.rejected, r.kind);
        try std.testing.expectEqualStrings(c.why, r.why);
    }
    // a recipe written for another build of the engine sits under another id: the stale file is never even read
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = good });
    var newer = sample_fp;
    newer.engine = "1.5.0";
    var stale = try loader.run(a, io, .{ .dir = dir, .live = newer, .target = target }, env.setter());
    defer stale.deinit(a);
    try std.testing.expectEqual(loader.Kind.none, stale.kind);
    // a file copied under this build's id still names the build it was measured on
    const newer_path = try recipe.pathFor(a, dir, newer);
    defer a.free(newer_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = newer_path, .data = good });
    var copied = try loader.run(a, io, .{ .dir = dir, .live = newer, .target = target }, env.setter());
    defer copied.deinit(a);
    try std.testing.expectEqual(loader.Kind.rejected, copied.kind);
    try std.testing.expectEqualStrings("EngineMismatch", copied.why);
    // the same file on a target its knobs do not serve
    var gemma = try loader.run(a, io, .{ .dir = dir, .live = sample_fp, .target = .{ .backend = .cuda, .sm = 120, .model_type = "gemma4" } }, env.setter());
    defer gemma.deinit(a);
    try std.testing.expectEqual(loader.Kind.rejected, gemma.kind);
    try std.testing.expectEqualStrings("GuardRefused", gemma.why);
    try std.testing.expectEqual(@as(usize, 0), env.map.count());
}

test "tune loader: a failed setting withdraws the ones already set, so no partial recipe is served" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer a.free(dir);
    const saved = try recipe.save(a, io, dir, sampleBody());
    defer a.free(saved);
    var env: FakeEnv = .{ .fail_on = "TF_QWEN_PDL" };
    defer env.deinit();
    var r = try loader.run(a, io, .{ .dir = dir, .live = sample_fp, .target = target }, env.setter());
    defer r.deinit(a);
    try std.testing.expectEqual(loader.Kind.rejected, r.kind);
    try std.testing.expectEqualStrings("SetFailed", r.why);
    try std.testing.expectEqual(@as(usize, 1), env.unsets);
    try std.testing.expectEqual(@as(usize, 0), env.map.count());
}

test "tune recipe: save refuses a recipe that could never load and writes under the fingerprint id" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer a.free(dir);
    var body = sampleBody();
    body.receipt.min_gain_pct = 1.0;
    try std.testing.expectError(error.BelowGainFloor, recipe.save(a, io, dir, body));
    const nested = try std.fs.path.join(a, &.{ dir, "a", "b" });
    defer a.free(nested);
    const path = try recipe.save(a, io, nested, sampleBody());
    defer a.free(path);
    try std.testing.expect(std.mem.endsWith(u8, path, &(fp_id ++ ".json".*)));
    var d = try recipe.load(a, io, path);
    defer d.deinit();
    try recipe.verify(d.body(), sample_fp, target);
    const missing = try std.fs.path.join(a, &.{ dir, "missing.json" });
    defer a.free(missing);
    try std.testing.expectError(error.NotFound, recipe.load(a, io, missing));
}
