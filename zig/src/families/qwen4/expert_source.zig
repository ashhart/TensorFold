//! The expert cache's read source.
const std = @import("std");
const sys = @import("sys");
const lat = @import("expert_lat.zig");
const fsr = @import("core").fsr;
const read_pool = @import("read_pool.zig");
const q2_file = @import("expert_q2_file.zig");

/// One stored piece of a split run: `length` bytes of `file` at `offset` go `slot_offset` bytes into the slot.
pub const Piece = struct { file: usize, offset: u64, length: usize, slot_offset: usize };
/// A run whose pieces sit in different shards (an expert cut by a shard boundary).
pub const Split = struct { pieces: [3]Piece, count: usize };
pub const split_shift = 32;

/// TF_QWEN4_EXPERT_Q2: a key's codes span names virtual file files.len + 1; `q2_runs[key]` is its FP4 run.
pub fn q2File(files: usize) usize {
    return files + 1;
}

/// The checkpoint's files reopened for positional reads with the Darwin (macOS, iOS) cache bypass.
pub const Source = struct {
    files: []fsr.file.File,
    splits: []const Split = &.{},
    /// TF_QWEN4_EXPERT_Q2: every key's FP4 codes run, read at 2 bits into the slot (see `q2File`); empty: off.
    q2_runs: []const fsr.reader.Span = &.{},
    /// TF_QWEN4_EXPERT_Q2_FILE: `files` and then the pre-converted 2-bit file (expert_q2_file.zig).
    pre_files: []const fsr.file.File = &.{},
    /// How many keys (the first ones) the pre-converted file holds; later keys are converted as they are read.
    pre_keys: usize = 0,
    pool: ?*read_pool.Pool = null,
    ahead: bool = false,
    /// The reader flushes up to `fsr.reader.batch_width` requests a call; `queue` of them are read at once.
    pub const rolling_reads = true;
    const batch_width = fsr.reader.batch_width;
    const queue = 64;
    /// The forecast worker takes this many experts per batch.
    pub const ahead_batch = 4;
    /// TF_QWEN4_EXPERT_AHEAD_BATCH=1..4.
    pub fn aheadBatch() usize {
        return (sys.environment.read(usize, "TF_QWEN4_EXPERT_AHEAD_BATCH", ahead_batch) catch ahead_batch);
    }
    /// A forecast was issued (the owner's thread), and its worker has reads of it in hand: TF_QWEN4_LAT times the two.
    pub fn aheadIssued(_: Source) void {
        lat.issued();
    }
    pub fn aheadTook(_: Source) void {
        lat.took();
    }
    pub fn forAhead(s: Source) Source {
        var out = s;
        out.ahead = true;
        return out;
    }
    /// The arena's read-ahead worker, at its entry (TF_QWEN4_EXPERT_AHEAD_QOS).
    pub fn aheadStarted(_: Source) void {
        if (read_pool.aheadQosFromEnv()) read_pool.raiseQos();
    }
    pub fn fileSize(s: Source, which: usize) !u64 {
        if (which == s.files.len) return @as(u64, s.splits.len + 1) << split_shift;
        if (which == q2File(s.files.len) and s.q2_runs.len != 0) return @as(u64, s.q2_runs.len + 1) << split_shift;
        if (which > s.files.len) return error.NoFile;
        return s.files[which].fileSize(0);
    }
    pub fn readAt(s: Source, which: usize, out: []u8, offset: u64) !usize {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].readAt(0, out, offset);
    }
    pub fn readMany(s: Source, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats) !void {
        var expanded: [3 * batch_width]fsr.reader.Request = undefined;
        // which of them are 2-bit reads (TF_QWEN4_EXPERT_Q2): FP4 codes twice the destination's length
        var q2s: [3 * batch_width]bool = undefined;
        var any_q2 = false;
        var n: usize = 0;
        for (requests) |r| {
            if (r.span.file != s.files.len and r.span.file != q2File(s.files.len)) {
                if (n == expanded.len) return error.InvalidExpertComponents;
                expanded[n] = r;
                q2s[n] = false;
                n += 1;
                continue;
            }
            // a whole split or 2-bit run, never a merged or cut one: the reader only merges or cuts within one file run
            const at = r.span.offset >> split_shift;
            if (r.span.offset & ((1 << split_shift) - 1) != 0) return error.InvalidTensorSpan;
            const two = r.span.file != s.files.len;
            // a 2-bit run's codes: its FP4 run's span, or that span's split
            var run: fsr.reader.Span = r.span;
            if (two) {
                if (at >= s.q2_runs.len) return error.InvalidTensorSpan;
                run = s.q2_runs[at];
                if (run.length != 2 * r.destination.len) return error.InvalidTensorSpan;
                if (s.pre_files.len != 0 and at < s.pre_keys) {
                    // already at 2 bits: key `at`'s codes, read as they are
                    if (n == expanded.len) return error.InvalidExpertComponents;
                    expanded[n] = .{ .span = .{ .file = s.files.len, .offset = q2_file.header_len + @as(u64, at) * r.destination.len, .length = r.destination.len }, .destination = r.destination };
                    q2s[n] = false;
                    n += 1;
                    continue;
                }
                any_q2 = true;
                if (run.file != s.files.len) {
                    if (n == expanded.len) return error.InvalidExpertComponents;
                    expanded[n] = .{ .span = run, .destination = r.destination };
                    q2s[n] = true;
                    n += 1;
                    continue;
                }
            }
            const index = run.offset >> split_shift;
            if (index >= s.splits.len or run.offset & ((1 << split_shift) - 1) != 0) return error.InvalidTensorSpan;
            const sp = s.splits[index];
            // a 2-bit piece goes half its slot offset into the slot, at half its length
            const shift: u1 = @intFromBool(two);
            for (sp.pieces[0..sp.count]) |piece| {
                if (two and (piece.slot_offset % 2 != 0 or piece.length % 2 != 0)) return error.InvalidTensorSpan;
                if ((piece.slot_offset + piece.length) >> shift > r.destination.len) return error.InvalidTensorSpan;
                if (n == expanded.len) return error.InvalidExpertComponents;
                expanded[n] = .{ .span = .{ .file = piece.file, .offset = piece.offset, .length = piece.length }, .destination = r.destination[piece.slot_offset >> shift ..][0 .. piece.length >> shift] };
                q2s[n] = two;
                n += 1;
            }
        }
        const io = if (s.pre_files.len != 0) s.pre_files else s.files;
        if (s.pool) |p| return p.readKinds(io, expanded[0..n], if (any_q2) q2s[0..n] else null, stats, s.ahead);
        if (any_q2) return error.Qwen4ExpertQ2NeedsReadPool;
        var at: usize = 0;
        while (at < n) : (at += queue) try fsr.io_macos.readManyWide(queue, io, expanded[at..@min(n, at + queue)], stats);
    }
};

test "expert source: TF_QWEN4_EXPERT_Q2 runs (whole and split) are read as 2-bit codes beside plain reads" {
    const t = std.testing;
    const q2 = @import("expert_q2.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const name = try std.fmt.allocPrintSentinel(t.allocator, ".zig-cache/tmp/{s}/experts.bin", .{tmp.sub_path}, 0);
    defer t.allocator.free(name);
    var bytes: [4096]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x51);
    prng.random().bytes(&bytes);
    {
        const f = std.c.fopen(name, "wb") orelse return error.OpenFailed;
        defer _ = std.c.fclose(f);
        try t.expectEqual(bytes.len, std.c.fwrite(&bytes, 1, bytes.len, f));
    }
    var files = [_]fsr.file.File{try fsr.file.File.openCached(name)};
    defer files[0].close();
    // key 0: one FP4 run; key 1: a run in two pieces stored out of slot order
    const splits = [_]Split{.{ .pieces = .{ .{ .file = 0, .offset = 2000, .length = 200, .slot_offset = 400 }, .{ .file = 0, .offset = 3000, .length = 400, .slot_offset = 0 }, undefined }, .count = 2 }};
    const runs = [_]fsr.reader.Span{ .{ .file = 0, .offset = 100, .length = 1000 }, .{ .file = files.len, .offset = 0, .length = 600 } };
    var want_a: [500]u8 = undefined;
    q2.transcodeTable(&want_a, bytes[100..1100]);
    var want_b: [300]u8 = undefined;
    q2.transcodeTable(want_b[0..200], bytes[3000..3400]);
    q2.transcodeTable(want_b[200..300], bytes[2000..2200]);
    // with reader threads (a scratch shorter than a run, and then reads cut in pieces), and without
    for ([_][2]usize{ .{ 2, 256 }, .{ 3, 256 }, .{ 0, 0 } }, 0..) |shape, round| {
        const pool = try read_pool.Pool.create(t.allocator, shape[0], shape[1]);
        defer pool.destroy();
        if (round == 1) pool.chunk = 128;
        const s: Source = .{ .files = &files, .splits = &splits, .q2_runs = &runs, .pool = pool };
        try t.expectEqual(@as(u64, 3) << split_shift, try s.fileSize(q2File(files.len)));
        var a: [500]u8 = undefined;
        var b: [300]u8 = undefined;
        var c: [50]u8 = undefined;
        var stats: fsr.reader.Stats = .{};
        try s.readMany(&.{
            .{ .span = .{ .file = q2File(files.len), .offset = 0, .length = a.len }, .destination = &a },
            .{ .span = .{ .file = q2File(files.len), .offset = 1 << split_shift, .length = b.len }, .destination = &b },
            .{ .span = .{ .file = 0, .offset = 10, .length = c.len }, .destination = &c },
        }, &stats);
        try t.expectEqualSlices(u8, &want_a, &a);
        try t.expectEqualSlices(u8, &want_b, &b);
        try t.expectEqualSlices(u8, bytes[10..60], &c);
        // the bytes read from the file: the runs' FP4 codes
        try t.expectEqual(@as(u64, 1000 + 600 + 50), stats.bytes);
        // a 2-bit span must be half its run
        try t.expectError(error.InvalidTensorSpan, s.readMany(&.{.{ .span = .{ .file = q2File(files.len), .offset = 0, .length = 400 }, .destination = a[0..400] }}, &stats));
    }
}
