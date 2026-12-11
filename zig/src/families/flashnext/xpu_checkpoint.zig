//! The Qwen4-35B-A3B FP8 checkpoint check on the CPU (xpu-flashnext --check-checkpoint): geometry, experts and PLE.
const std = @import("std");
const core = @import("core");
const ld = @import("xpu_load.zig");
const ple = @import("xpu_ple.zig");

pub const Why = core.modelopt.Why;

/// What a passing check read: expert matrices, PLE shards and bytes, the rows gathered and their digest.
pub const Report = struct {
    model: ld.geometry.Shape,
    experts: usize = 0,
    ple_shards: usize = 0,
    ple_bytes: usize = 0,
    rows: usize = 0,
    width: usize = 0,
    digest: u64 = 0,
    splits: usize = 0,
};

/// The tokens the PLE check gathers: an EOS in the middle, so a chunk may start right after one.
pub fn tokens(eos: i64) [6]u32 {
    return .{ 273, 810, @intCast(eos), 485, 247, 510 };
}

/// Geometry, every expert matrix (FP8 checkpoints) and the PLE rows of `tokens`, whole and in every chunking.
pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: *Why) !Report {
    const model = try ld.geometry.read(gpa, io, dir);
    var out: Report = .{ .model = model };
    if (model.format == .tfq) try @import("xpu_tfq.zig").checkCheckpoint(gpa, io, dir, model.pack);
    if (model.format == .fp8) out.experts = try experts(gpa, io, dir, model, why);
    var ngram = try ple.Ngram.initWithFormat(gpa, io, dir, model.format);
    defer ngram.deinit();
    if (ngram.width() != model.hidden or ngram.hash.n != 3) return error.UnexpectedCheckpointPle;
    const ids = tokens(ngram.hash.eos);
    const whole = try gpa.alloc(u16, ids.len * ngram.width());
    defer gpa.free(whole);
    var history = [_]i64{ ngram.hash.eos, ngram.hash.eos };
    try ngram.rows(&history, &ids, whole);
    if (std.mem.allEqual(u16, whole, 0)) return error.EmptyPleRows;
    out.splits = try seams(gpa, &ngram, &ids, whole, history);
    out.ple_shards = ngram.hash.shards;
    out.ple_bytes = ngram.total_bytes;
    out.rows = ids.len;
    out.width = ngram.width();
    out.digest = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(whole));
    return out;
}

/// Every split of `ids` into non-empty chunks, each chunk from the history the last left, against the whole call.
pub fn seams(gpa: std.mem.Allocator, ngram: *const ple.Ngram, ids: []const u32, whole: []const u16, after: [2]i64) !usize {
    const w = ngram.width();
    const split = try gpa.alloc(u16, whole.len);
    defer gpa.free(split);
    const cuts: u64 = @as(u64, 1) << @intCast(ids.len - 1); // bit i set: a chunk starts at token i + 1
    for (0..cuts) |mask| {
        var history = [_]i64{ ngram.hash.eos, ngram.hash.eos };
        var start: usize = 0;
        for (1..ids.len + 1) |end| {
            if (end < ids.len and mask & (@as(u64, 1) << @intCast(end - 1)) == 0) continue;
            try ngram.rows(&history, ids[start..end], split[start * w .. end * w]);
            start = end;
        }
        if (!std.mem.eql(u16, whole, split) or !std.mem.eql(i64, &after, &history)) return error.PleChunkMismatch;
    }
    return cuts;
}

/// Every layer's expert gate, up and down matrices as FP8 with FP32 block scales; the matrices read.
pub fn experts(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, model: ld.geometry.Shape, why: *Why) !usize {
    var store = try ld.Store.open(gpa, io, dir);
    defer store.deinit();
    var buf: [256]u8 = undefined;
    for (0..model.layers) |layer| {
        for (0..model.experts) |expert| {
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |projection, i| {
                const down = i == 2;
                const n = if (down) model.hidden else model.expert_width;
                const k = if (down) model.expert_width else model.hidden;
                const stem = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, expert, projection });
                _ = core.quant.fp8.read(&store, stem, n, k, .f32, why) catch |err| {
                    if (why.len == 0) why.set("{s}: {s}", .{ stem, @errorName(err) });
                    return err;
                };
            }
        }
        store.release();
    }
    return model.layers * model.experts * 3;
}
