//! Several streams' drafted windows in one shared verify pass against each window alone, byte for byte.
const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");
const check = @import("check.zig");
const prompt = flash.prompt;
const mtp = flash.mtp;

const WidthTrace = struct {
    rows: [16]usize = std.mem.zeroes([16]usize),
    len: usize = 0,
};

fn sameDeviceBuffer(gpu: check.Gpu, label: []const u8, a: cuda.DeviceBuffer, b: cuda.DeviceBuffer) !void {
    if (a.len != b.len) return error.FlashNextStateShape;
    if (a.len == 0) return;
    const pair = try gpu.gpa.alloc(u8, try std.math.mul(usize, a.len, 2));
    defer gpu.gpa.free(pair);
    const left = pair[0..a.len];
    const right = pair[a.len..];
    try cuda.memory.download(gpu.d, a.ptr, left);
    try cuda.memory.download(gpu.d, b.ptr, right);
    try check.sameBytes(label, left, right);
}

fn sameState(gpu: check.Gpu, a: *const prompt.Seq, b: *const prompt.Seq, a_state: []const cuda.DeviceBuffer, b_state: []const cuda.DeviceBuffer) !void {
    if (a.conv.len != b.conv.len or a_state.len != b_state.len) return error.FlashNextStateShape;
    for (a.conv, b.conv) |left, right| try sameDeviceBuffer(gpu, "convolution history", left, right);
    for (a_state, b_state) |left, right| try sameDeviceBuffer(gpu, "FP32 recurrent state", left, right);
    try sameDeviceBuffer(gpu, "PLE tail", a.tail, b.tail);
}

fn sameFixedState(gpu: check.Gpu, label: []const u8, a: *const prompt.Seq, b: *const prompt.Seq) !void {
    try sameState(gpu, a, b, a.state, b.state);
    try check.sameBytes(label, a.logits, b.logits);
    try check.expect(prompt.argmax(a.logits) == prompt.argmax(b.logits), "next token matches after exact fixed-state comparison", .{});
}

/// Each explicit slice is a single forward pass when the retained scratch admits its width.
fn forwardSliced(e: *prompt.Engine, ops: mtp.Ops(flash.Tri), seq: *prompt.Seq, ids: []const u32, limit: usize) !WidthTrace {
    var trace: WidthTrace = .{};
    var at: usize = 0;
    while (at < ids.len) {
        if (trace.len == trace.rows.len) return error.TooManyPromptSlices;
        const rows = @min(limit, ids.len - at);
        try check.expect(e.chunk >= rows, "submitted prompt slice {d} fits configured chunk {d}", .{ rows, e.chunk });
        const fed_before = seq.fed;
        try e.forward(flash.Tri, ops.tri, seq, ids[at..][0..rows], .{ .prompt = true, .logits = if (at + rows == ids.len) .last else .none, .next = ids[at + rows .. @min(ids.len, at + rows + limit)] });
        const resident = e.admittedRows();
        try check.expect(resident >= rows, "resident scratch capacity {d} admits one {d}-row pass", .{ resident, rows });
        const executed = @min(resident, rows);
        try check.expect(executed == rows and seq.fed - fed_before == executed, "prompt pass executed exactly {d} rows", .{rows});
        trace.rows[trace.len] = executed;
        trace.len += 1;
        at += rows;
    }
    return trace;
}

fn expectWidths(trace: WidthTrace, ids_len: usize, limit: usize) !void {
    var at: usize = 0;
    var index: usize = 0;
    while (at < ids_len) : (index += 1) {
        const want = @min(limit, ids_len - at);
        const actual = if (index < trace.len) trace.rows[index] else 0;
        try check.expect(index < trace.len and actual == want, "executed prompt width {d} is {d}; expected {d}", .{ index, actual, want });
        at += want;
    }
    try check.expect(index == trace.len, "executed {d} prompt passes for {d} rows", .{ trace.len, ids_len });
}

/// Window widths in one shared pass: none past 16 rows in all, past 16 (the router's few rows), 32, and 64.
const shapes = [_][]const usize{ &.{ 1, 1, 1, 1 }, &.{ 5, 5, 5, 5 }, &.{ 1, 16, 3, 7 }, &.{ 16, 16 }, &.{ 16, 16, 16, 16 } };

const Side = struct {
    seqs: [4]prompt.Seq = undefined,
    drafts: [4]mtp.Draft = undefined,
    made: usize = 0,

    fn deinit(s: *Side, gpa: std.mem.Allocator) void {
        for (s.seqs[0..s.made], s.drafts[0..s.made]) |*q, *d| {
            d.deinit();
            q.deinit(gpa);
        }
    }
};

pub fn run(gpu: check.Gpu, dir: []const u8, ids_path: []const u8) !void {
    const source = try std.Io.Dir.cwd().readFileAlloc(gpu.io, ids_path, gpu.gpa, .limited(1 << 20));
    defer gpu.gpa.free(source);
    var base: std.ArrayList(u32) = .empty;
    defer base.deinit(gpu.gpa);
    var words = std.mem.tokenizeAny(u8, source, " \r\n\t");
    while (words.next()) |word| try base.append(gpu.gpa, try std.fmt.parseInt(u32, word, 10));
    if (base.items.len < 16) return error.BadPrompt;
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var glue = try flash.Glue.load(gpu.d);
    defer glue.deinit();
    const tri: flash.Tri = .{ .s = stream, .own = &glue };
    const e = try prompt.Engine.init(gpu.gpa, gpu.io, @constCast(gpu.d), &stream, dir);
    defer e.deinit();
    const ops: mtp.Ops(flash.Tri) = .{ .e = e, .tri = tri, .h = undefined };
    const row_bytes = prompt.vocabulary * 2;
    var shared = try cuda.DeviceBuffer.alloc(gpu.d, 64 * row_bytes);
    defer shared.free();
    // a short prompt (dense attention) and one past 2,048 keys (the block indexer's sparse selection)
    for ([_]usize{ @min(base.items.len, 100), 2600 }) |length| {
        const ids = try gpu.gpa.alloc(u32, length);
        defer gpu.gpa.free(ids);
        for (ids, 0..) |*t, i| t.* = base.items[i % base.items.len];
        for (shapes) |widths| try shape(gpu, e, ops, &stream, shared.ptr, ids, widths);
    }
}

fn shape(gpu: check.Gpu, e: *prompt.Engine, ops: mtp.Ops(flash.Tri), stream: *cuda.Stream, shared: u64, ids: []const u32, widths: []const usize) !void {
    const gpa = gpu.gpa;
    const row_bytes = prompt.vocabulary * 2;
    const configured_chunk = e.chunk;
    defer e.chunk = configured_chunk;
    const cap = ids.len + 64;
    var alone: Side = .{};
    defer alone.deinit(gpa);
    var together: Side = .{};
    defer together.deinit(gpa);
    var windows: [4][16]u32 = undefined;
    var total: usize = 0;
    for (widths, 0..) |w, i| {
        // each stream its own prompt length (so its own positions) and its own forced window
        const prompt_len = ids.len - 3 * i;
        for (windows[i][0..w], 0..) |*t, r| t.* = @intCast((37 + 101 * i + 17 * r) % 50_000);
        inline for (.{ &alone, &together }, 0..) |side, side_index| {
            // Keep MTP staging bounded; exercise the target prefill at one wide pass and 512-row seams.
            e.chunk = 512;
            side.seqs[i] = try e.newSeq(cap);
            side.drafts[i] = mtp.Draft.init(gpa, e.driver, stream.*, cap, 1, e.chunk, e.heads) catch |err| {
                side.seqs[i].deinit(gpa);
                return err;
            };
            side.made += 1;
            const pass_limit = if (side_index == 0) 16384 else 512;
            e.chunk = pass_limit;
            const width_trace = try forwardSliced(e, ops, &side.seqs[i], ids[0..prompt_len], pass_limit);
            try expectWidths(width_trace, prompt_len, pass_limit);
            if (side_index == 1 and prompt_len == 2600) {
                const want = [_]usize{ 512, 512, 512, 512, 512, 40 };
                try check.expect(width_trace.len == want.len, "2,600-row narrow reference submits six passes", .{});
                for (want, 0..) |rows, pass| {
                    const actual = if (pass < width_trace.len) width_trace.rows[pass] else 0;
                    try check.expect(actual == rows, "2,600-row narrow pass {d} executes {d} rows", .{ pass, actual });
                }
                check.pass("2,600-row narrow reference executed 512,512,512,512,512,40", .{});
            }
        }
        total += w;
    }
    e.chunk = configured_chunk;
    try stream.synchronize();
    if (ids.len > 512) for (widths, 0..) |_, i| {
        try sameFixedState(gpu, "wide and 512-row prompt passes preserve exact logits", &alone.seqs[i], &together.seqs[i]);
    };
    const hidden = alone.drafts[0].streams.len / alone.drafts[0].rows_cap;
    // each window alone, its rows' scores and hidden rows read back
    const want_logits = try gpa.alloc(u8, total * row_bytes);
    defer gpa.free(want_logits);
    const want_hidden = try gpa.alloc(u8, total * hidden);
    defer gpa.free(want_hidden);
    var row0: usize = 0;
    for (widths, 0..) |w, i| {
        try ops.verify(&alone.seqs[i], &alone.drafts[i], windows[i][0..w]);
        try stream.synchronize();
        try cuda.memory.download(e.driver, alone.drafts[i].logits.ptr, std.mem.sliceAsBytes(want_logits[row0 * row_bytes ..])[0 .. w * row_bytes]);
        try cuda.memory.download(e.driver, alone.drafts[i].streams.ptr, std.mem.sliceAsBytes(want_hidden[row0 * hidden ..])[0 .. w * hidden]);
        row0 += w;
    }
    // the same windows in one shared pass
    var seqs: [4]*prompt.Seq = undefined;
    var ds: [4]*mtp.Draft = undefined;
    var idss: [4][]const u32 = undefined;
    for (widths, 0..) |w, i| {
        seqs[i] = &together.seqs[i];
        ds[i] = &together.drafts[i];
        idss[i] = windows[i][0..w];
    }
    const n = widths.len;
    try ops.verifyMany(seqs[0..n], ds[0..n], idss[0..n], shared);
    try stream.synchronize();
    for (widths, 0..) |_, i| {
        try check.expect(alone.drafts[i].open == together.drafts[i].open, "verify state ownership matches", .{});
        if (alone.drafts[i].open) {
            if (alone.drafts[i].spare) |*a_spare| {
                if (together.drafts[i].spare) |*b_spare| {
                    try sameState(gpu, &alone.seqs[i], &together.seqs[i], a_spare[0..], b_spare[0..]);
                } else {
                    return error.FlashNextStateShape;
                }
            } else {
                return error.FlashNextStateShape;
            }
        } else {
            try sameState(gpu, &alone.seqs[i], &together.seqs[i], alone.seqs[i].state, together.seqs[i].state);
        }
    }
    const got = try gpa.alloc(u8, @max(row_bytes, hidden) * 16);
    defer gpa.free(got);
    row0 = 0;
    for (widths, 0..) |w, i| {
        try cuda.memory.download(e.driver, together.drafts[i].logits.ptr, std.mem.sliceAsBytes(got)[0 .. w * row_bytes]);
        try check.sameBytes("a shared window's scores equal its lone pass's", got[0 .. w * row_bytes], want_logits[row0 * row_bytes ..][0 .. w * row_bytes]);
        try cuda.memory.download(e.driver, together.drafts[i].streams.ptr, std.mem.sliceAsBytes(got)[0 .. w * hidden]);
        try check.sameBytes("a shared window's hidden rows equal its lone pass's", got[0 .. w * hidden], want_hidden[row0 * hidden ..][0 .. w * hidden]);
        row0 += w;
    }
    // every stream keeps part of its window (its rollback replays the kept rows), then one more token
    for (widths, 0..) |w, i| {
        const keep = 1 + (3 * i) % w;
        try ops.rollback(&alone.seqs[i], &alone.drafts[i], keep);
        try ops.rollback(&together.seqs[i], &together.drafts[i], keep);
        try check.expect(alone.seqs[i].fed == together.seqs[i].fed, "kept positions match", .{});
        try check.expect(std.mem.eql(i64, &alone.seqs[i].history, &together.seqs[i].history), "kept n-gram histories match", .{});
        try ops.flushLate(&alone.seqs[i], &alone.drafts[i]);
        try ops.flushLate(&together.seqs[i], &together.drafts[i]);
        try stream.synchronize();
        try sameState(gpu, &alone.seqs[i], &together.seqs[i], alone.seqs[i].state, together.seqs[i].state);
        try e.forward(flash.Tri, ops.tri, &alone.seqs[i], &.{13}, .{});
        try e.forward(flash.Tri, ops.tri, &together.seqs[i], &.{13}, .{});
        try stream.synchronize();
        try sameFixedState(gpu, "resumed next row matches exact fixed state and logits", &alone.seqs[i], &together.seqs[i]);
    }
    check.pass("wide and 512-row prompt chunks, solo and shared verify, exact GDN state, PLE, logits and rollback at {d} prompt tokens", .{ids.len});
}
