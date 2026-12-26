//! Rejection ownership after cleanup, BF16 alignment and allocation-failure discovery controls.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const gguf = @import("core_bridge").gguf;
const metal = @import("metal");
const admit = @import("q4k_admit.zig");
const weights = @import("q4k_weights.zig");
const f = @import("q4k_admit_test.zig");

fn releasedProblem(defect: f.Defect, expected: anyerror) !admit.Problem {
    const doc = try f.build(f.tiny(), defect);
    defer {
        f.freeNames(doc.infos);
        doc.deinit();
    }
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.gguf", .data = doc.bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "model.gguf", a);
    defer a.free(path);
    const z = try a.dupeSentinel(u8, path, 0);
    defer a.free(z);
    const closed = metal.MappedFile.closed;
    var problem: admit.Problem = .{};
    if (comptime @hasDecl(weights, "admitMapped")) {
        if (weights.admitMapped(a, z, f.tiny(), &problem)) |value| {
            var unexpected = value;
            unexpected.deinit(a);
            return error.UnexpectedAdmission;
        } else |err| try t.expectEqual(expected, err);
    } else {
        // The V1 control exercises its original map/parse/admit cleanup boundary without GPU allocation.
        const map = try metal.MappedFile.open(z.ptr);
        defer map.deinit();
        var parsed = try gguf.Document.parse(a, map.bytes[0..map.size], .{});
        defer parsed.deinit();
        if (admit.admit(a, f.tiny(), &parsed, &problem)) |value| {
            var unexpected = value;
            unexpected.deinit(a);
            return error.UnexpectedAdmission;
        } else |err| try t.expectEqual(expected, err);
    }
    try t.expectEqual(closed + 1, metal.MappedFile.closed);
    return problem;
}

fn owned(problem: *const admit.Problem, expected: []const u8) !void {
    const name = f.diagnostic(problem);
    const begin = @intFromPtr(problem);
    const ptr = @intFromPtr(name.ptr);
    try t.expect(ptr >= begin and ptr + name.len <= begin + @sizeOf(admit.Problem));
    try t.expectEqualStrings(expected, name);
    try t.expect(problem.why.len > 0);
}

test "q4k v2: missing generated tensor name survives admission return and mapping cleanup" {
    const name = "blk.0.attn_q.weight";
    const problem = try releasedProblem(.{ .missing = name }, error.MissingTensor);
    try owned(&problem, name);
}

test "q4k v2: unsupported tensor name survives admission return and mapping cleanup" {
    const name = "blk.0.attn_q.weight";
    const problem = try releasedProblem(.{ .kind = .{ .name = name, .kind = .bf16 } }, error.UnsupportedTensorKind);
    try owned(&problem, name);
}

test "q4k v2: misshapen tensor name survives admission return and mapping cleanup" {
    const name = "blk.0.attn_q.weight";
    const problem = try releasedProblem(.{ .shape = .{ .name = name, .shape = .{ 256, 512 } } }, error.TensorShape);
    try owned(&problem, name);
}

test "q4k v2: parser-valid custom alignment accepts even BF16 offsets and refuses odd embedding offsets" {
    var even = false;
    var odd = false;
    for ([_]u1{ 0, 1 }) |padding| {
        const doc = try f.build(f.tiny(), .{ .alignment = 1, .padding = padding });
        defer {
            f.freeNames(doc.infos);
            doc.deinit();
        }
        var parsed = try gguf.Document.parse(a, doc.bytes, .{});
        defer parsed.deinit();
        const tensor = parsed.getTensor("token_embd.weight").?;
        var problem: admit.Problem = .{};
        const result = admit.admit(a, f.tiny(), &parsed, &problem);
        if ((parsed.data_offset + tensor.offset) % 2 == 0) {
            var plan = try result;
            defer plan.deinit(a);
            try t.expectEqual(@as(u64, 0), plan.embed.offset % 2);
            try t.expectEqual(@as(u64, 0), plan.lm_head.offset % 2);
            even = true;
        } else {
            if (result) |value| {
                var unexpected = value;
                unexpected.deinit(a);
                return error.OddEmbeddingAdmitted;
            } else |err| try t.expectEqual(@as(anyerror, error.TensorAlignment), err);
            try t.expectEqualStrings("token_embd.weight", f.diagnostic(&problem));
            odd = true;
        }
    }
    try t.expect(even and odd);
}

test "q4k v2: an odd output offset is refused independently of an even embedding" {
    var checked = false;
    for ([_]u1{ 0, 1 }) |padding| {
        const doc = try f.build(f.tiny(), .{ .alignment = 1, .padding = padding, .odd_output = true });
        defer {
            f.freeNames(doc.infos);
            doc.deinit();
        }
        var parsed = try gguf.Document.parse(a, doc.bytes, .{});
        defer parsed.deinit();
        const embed = parsed.getTensor("token_embd.weight").?;
        if ((parsed.data_offset + embed.offset) % 2 != 0) continue;
        const output = parsed.getTensor("output.weight").?;
        try t.expectEqual(@as(u64, 1), (parsed.data_offset + output.offset) % 2);
        var problem: admit.Problem = .{};
        if (admit.admit(a, f.tiny(), &parsed, &problem)) |value| {
            var unexpected = value;
            unexpected.deinit(a);
            return error.OddOutputAdmitted;
        } else |err| try t.expectEqual(@as(anyerror, error.TensorAlignment), err);
        try t.expectEqualStrings("output.weight", f.diagnostic(&problem));
        checked = true;
    }
    try t.expect(checked);
}

fn discovery(allocator: std.mem.Allocator, path: []const u8, wanted: bool) !void {
    const result = try weights.find(allocator, t.io, path);
    defer if (result) |p| allocator.free(p);
    try t.expectEqual(wanted, result != null);
    if (result) |p| try t.expect(std.mem.endsWith(u8, p, "model.gguf"));
}

fn discoveryFailures(gguf_file: bool) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = if (gguf_file) "model.gguf" else "model.safetensors", .data = "" });
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(path);
    try t.checkAllAllocationFailures(a, discovery, .{ path, gguf_file });
}

test "q4k v2: discovery releases filenames at every allocation failure without a GGUF" {
    try discoveryFailures(false);
}

test "q4k v2: discovery releases filenames and selected path at every allocation failure with a GGUF" {
    try discoveryFailures(true);
}
