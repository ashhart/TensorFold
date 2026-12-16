//! Nanbeige4.3-3B INT4 on the Intel GPU against the oracle's fixtures: forced top-1, cuts, states, plants, 2K timings.
const std = @import("std");
const xpu = @import("xpu");
const nb = @import("nanbeige43_xpu");
const rt = @import("rig.zig");

const model = nb.model;
const V: usize = nb.config.vocab;
const Case = struct { ids: []const u32, prompt_tokens: ?usize = null, top_ids: []const [2]u32, top_logits: []const [2]f64, margin: []const f64 };
const cases = [_][]const u8{ "code", "prose", "chinese", "prose-greedy" };

var bad = false;

fn verdict(ok: bool, comptime fmt: []const u8, args: anytype) void {
    if (!ok) bad = true;
    std.debug.print("{s} " ++ fmt ++ "\n", .{if (ok) "PASS" else "FAIL"} ++ args);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// The process's peak resident set (VmHWM), KiB.
fn peakKiB(io: std.Io, a: std.mem.Allocator) u64 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/proc/self/status", a, .limited(1 << 16)) catch return 0;
    defer a.free(text);
    const at = std.mem.indexOf(u8, text, "VmHWM:") orelse return 0;
    var it = std.mem.tokenizeAny(u8, text[at + 6 ..], " \t\n");
    return std.fmt.parseInt(u64, it.next() orelse "0", 10) catch 0;
}

/// One BF16 step at x: tf_compare.py's step(), 2^(floor(log2 |x|) - 7).
fn step(x: f64) f64 {
    return std.math.pow(f64, 2, @floor(std.math.log2(@max(@abs(x), std.math.floatMin(f64)))) - 7);
}

/// Clear top-1 misses; ties go to the lower id, a miss with the same two contenders within one BF16 step is exempt.
fn tieRule(label: []const u8, cs: Case, logits: []const f32) usize {
    var strict: usize = 0;
    var tie: usize = 0;
    var miss: usize = 0;
    for (cs.top_ids, cs.top_logits, cs.margin, 0..) |want, top, rm, i| {
        const row = logits[i * V ..][0..V];
        var o: usize = 0;
        for (row, 0..) |v, j| if (v > row[o]) {
            o = j;
        };
        var o2: usize = if (o == 0) 1 else 0;
        for (row, 0..) |v, j| if (j != o and v > row[o2]) {
            o2 = j;
        };
        if (o == want[0]) {
            strict += 1;
            continue;
        }
        const om: f64 = row[o] - row[o2];
        const pair = (o == want[0] and o2 == want[1]) or (o == want[1] and o2 == want[0]);
        if (pair and rm <= step(top[0]) and om <= step(row[o])) {
            tie += 1;
            continue;
        }
        miss += 1;
        std.debug.print("  {s} row {d}: oracle {d}/{d} margin {d:.4}, ours {d}/{d} margin {d:.4}\n", .{ label, i, want[0], want[1], rm, o, o2, om });
    }
    std.debug.print("  {s}: top-1 {d}/{d} strict, {d} tie-exempt, {d} miss\n", .{ label, strict, cs.top_ids.len, tie, miss });
    return miss;
}

/// Every row's logits of `ids` from position 0 of the bound stream, in windows of `cut` rows.
fn forced(m: *model.Model, ids: []const u32, cut: usize, out: []f32) !void {
    m.reset();
    var i: usize = 0;
    while (i < ids.len) {
        const n = @min(cut, ids.len - i);
        try m.forwardSegs(&.{.{ .q = m.seq, .ids = ids[i .. i + n] }}, .rows, false, null);
        try m.rowLogits(out[i * V .. (i + n) * V]);
        i += n;
    }
}

/// Logits as a bf16 [rows, vocab] .npy (the head's words are bf16 values: their low halves are zero).
fn writeNpy(io: std.Io, a: std.mem.Allocator, path: []const u8, logits: []const f32) !void {
    const rows = logits.len / V;
    var head: [128]u8 = @splat(' ');
    _ = try std.fmt.bufPrint(head[10..], "{{'descr': '<u2', 'fortran_order': False, 'shape': ({d}, {d}), }}", .{ rows, V });
    @memcpy(head[0..8], "\x93NUMPY\x01\x00");
    std.mem.writeInt(u16, head[8..10], 128 - 10, .little);
    head[127] = '\n';
    const body = try a.alloc(u16, logits.len);
    defer a.free(body);
    for (logits, body) |v, *o| {
        const w: u32 = @bitCast(v);
        if (w & 0xffff != 0) return error.LogitNotBf16;
        o.* = @intCast(w >> 16);
    }
    var f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, &head);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(body));
}

fn same(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u32, @ptrCast(a), @ptrCast(b));
}

pub const panic = std.debug.FullPanic(rt.panicDrain);
pub fn main(init: std.process.Init) !u8 {
    xpu.stop.install();
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 4) {
        std.debug.print("usage: tf-xpu-nanbeige43_fwd-test MODEL_DIR FIXTURE_DIR OUT_DIR [PROMPT_TOKENS=1984 [prof]]\n", .{});
        return 2;
    }
    const dir = args[1];
    // the prompt and its decode steps (64, and 16 profiled with `prof`) fit the tested context
    const prof = args.len > 5 and std.mem.eql(u8, args[5], "prof");
    const steps: usize = if (prof) 80 else 64;
    const bench_len: usize = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else model.context_limit - steps;
    if (bench_len == 0 or bench_len + steps > model.context_limit) {
        std.debug.print("PROMPT_TOKENS must be 1..{d}: the prompt and {d} decode steps fit {d} positions\n", .{ model.context_limit - steps, steps, model.context_limit });
        return 2;
    }
    try std.Io.Dir.cwd().createDirPath(io, args[3]);
    var r = try rt.open();
    defer r.deinit();
    const t0 = nowNs();
    var m = try model.Model.load(a, io, &r, dir, model.context_limit, 128, 64);
    std.debug.print("loaded in {d:.1} s: {d:.0} MiB on the device (allocation peak {d:.0} MiB), process peak {d} MiB\n", .{
        @as(f64, @floatFromInt(nowNs() - t0)) / 1e9,            @as(f64, @floatFromInt(m.device_bytes)) / (1 << 20),
        @as(f64, @floatFromInt(xpu.rt.alloc_peak)) / (1 << 20), peakKiB(io, a) / 1024,
    });
    var parsed: [cases.len]std.json.Parsed(Case) = undefined;
    for (&parsed, cases) |*p, name| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}.json", .{ args[2], name });
        const json = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 22));
        p.* = try std.json.parseFromSlice(Case, a, json, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    }
    // 1. teacher-forced top-1 under the tie rule, windows of 16 rows; the logits as the CUDA oracle writes them
    var full: [cases.len][]f32 = undefined;
    for (parsed, cases, &full) |p, name, *lg| {
        const ids = p.value.ids;
        lg.* = try a.alloc(f32, ids.len * V);
        try forced(&m, ids, 16, lg.*);
        const misses = tieRule(name, p.value, lg.*);
        verdict(misses == 0, "teacher-forced {s}: {d} rows, {d} clear misses", .{ name, ids.len, misses });
        const sub = try std.fmt.allocPrint(a, "{s}/{s}", .{ args[3], name });
        try std.Io.Dir.cwd().createDirPath(io, sub);
        try writeNpy(io, a, try std.fmt.allocPrint(a, "{s}/logits.npy", .{sub}), lg.*);
    }
    // 2. window cuts: one row (the one-row kernels), 5, 64 rows: the same bits as 16
    const code = parsed[0].value.ids;
    const scratch = try a.alloc(f32, code.len * V);
    for ([_]usize{ 1, 5, 64 }) |cut| {
        try forced(&m, code, cut, scratch);
        verdict(same(scratch, full[0]), "code in windows of {d} rows: logits bit-equal to windows of 16", .{cut});
    }
    // 3. the serving prefill (128-row windows, the last row's logits only) against the forced last row
    {
        m.reset();
        try m.prefill(code, null);
        const last = try a.alloc(f32, V);
        try m.fetchLogits(last);
        verdict(same(last, full[0][(code.len - 1) * V ..]), "prefill of code: the last row's logits bit-equal to the forced row", .{});
    }
    // 4. greedy from the prose-greedy prompt, twice: against the oracle's continuation
    {
        const p = parsed[3].value;
        const pre = p.prompt_tokens orelse return error.BadFixture;
        var got: [2][]u32 = undefined;
        for (&got) |*g| {
            g.* = try a.alloc(u32, p.ids.len - pre);
            m.reset();
            try m.prefill(p.ids[0..pre], null);
            g.*[0] = try m.argmax();
            for (1..g.len) |i| {
                try m.forward(g.*[i - 1 .. i], true, null);
                g.*[i] = try m.argmax();
            }
        }
        var n: usize = 0;
        while (n < got[0].len and got[0][n] == p.ids[pre + n]) n += 1;
        verdict(std.mem.eql(u32, got[0], got[1]), "greedy twice: {d} tokens identical", .{got[0].len});
        verdict(n == got[0].len, "greedy against the oracle: {d}/{d} tokens before the first difference", .{ n, got[0].len });
    }
    // 5. a kept state: code's first half kept, the rest forced; restored into a fresh stream, the same bits
    {
        const h = code.len / 2;
        m.reset();
        try m.prefill(code[0..h], null);
        const sn = try m.snapSave();
        const q = try m.newSeq();
        const own = m.seq;
        m.bind(q);
        try m.snapRestore(sn);
        var i: usize = h;
        while (i < code.len) : (i += 16) {
            const n = @min(16, code.len - i);
            try m.forwardSegs(&.{.{ .q = m.seq, .ids = code[i .. i + n] }}, .rows, false, null);
            try m.rowLogits(scratch[i * V .. (i + n) * V]);
        }
        m.bind(own);
        m.freeSeq(q);
        m.snapDrop(sn);
        verdict(same(scratch[h * V .. code.len * V], full[0][h * V ..]), "kept at {d}, restored in a new stream: rows {d}.. bit-equal to fresh", .{ h, h });
    }
    // 6. shared windows: code and prose at their own positions in one forward, each equal to its solo rows
    {
        const prose = parsed[1].value.ids;
        const q2 = try m.newSeq();
        const own = m.seq;
        m.reset();
        try m.prefill(code[0..40], null);
        m.bind(q2);
        try m.prefill(prose[0..30], null);
        m.bind(own);
        try m.forwardSegs(&.{ .{ .q = own, .ids = code[40..47] }, .{ .q = q2, .ids = prose[30..39] } }, .rows, false, null);
        const both = try a.alloc(f32, 16 * V);
        try m.rowLogits(both);
        m.freeSeq(q2);
        const ok = same(both[0 .. 7 * V], full[0][40 * V .. 47 * V]) and same(both[7 * V ..], full[1][30 * V .. 39 * V]);
        verdict(ok, "two streams in one window (7 + 9 rows): bit-equal to each one's own rows", .{});
    }
    // 7. planted faults: each must change the logits and leave clear misses under the tie rule
    for ([_]model.Plant{ .shared_kv, .skipped_norm }) |plant| {
        m.plant = plant;
        try forced(&m, code, 16, scratch);
        m.plant = .none;
        const misses = tieRule(@tagName(plant), parsed[0].value, scratch);
        verdict(misses > 0 and !same(scratch, full[0]), "plant {s}: red ({d} clear misses on code)", .{ @tagName(plant), misses });
    }
    // 8. timings: a prompt of bench_len tokens (the fixtures repeated), then 64 decode steps at that depth
    {
        const ids = try a.alloc(u32, bench_len);
        var k: usize = 0;
        outer: while (true) for (parsed) |p| for (p.value.ids) |id| {
            if (k == ids.len) break :outer;
            ids[k] = id;
            k += 1;
        };
        m.reset();
        try r.sync();
        const p0 = nowNs();
        try m.prefill(ids, null);
        var tok = try m.argmax();
        const p1 = nowNs();
        for (0..64) |_| {
            try m.forward(&.{tok}, true, null);
            tok = try m.argmax();
        }
        const p2 = nowNs();
        const pre_s = @as(f64, @floatFromInt(p1 - p0)) / 1e9;
        const dec_s = @as(f64, @floatFromInt(p2 - p1)) / 1e9;
        std.debug.print("TIMES prompt {d} tokens: first token {d:.2} s ({d:.1} tok/s prefill); decode 64 steps at depth {d}: {d:.2} tok/s\n", .{ bench_len, pre_s, @as(f64, @floatFromInt(bench_len)) / pre_s, bench_len, 64 / dec_s });
        if (prof) { // 16 more steps with a sync around every launch: time by kernel, launch costs included
            xpu.rt.prof_on = true;
            for (0..16) |_| {
                try m.forward(&.{tok}, true, null);
                tok = try m.argmax();
            }
            xpu.rt.prof_on = false;
            xpu.rt.profDump("16 decode steps");
        }
        std.debug.print("memory: {d:.0} MiB on the device (allocation peak {d:.0} MiB), process peak {d} MiB\n", .{ @as(f64, @floatFromInt(xpu.rt.alloc_now)) / (1 << 20), @as(f64, @floatFromInt(xpu.rt.alloc_peak)) / (1 << 20), peakKiB(io, a) / 1024 });
    }
    std.debug.print("{s}\n", .{if (bad) "nanbeige43_fwd: FAILED" else "nanbeige43_fwd: ok"});
    return if (bad) 1 else 0;
}
