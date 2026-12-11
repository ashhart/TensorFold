//! Diagnostic (macOS): the Qwen4 Metal engine's storage nodes for chosen positions.
const std = @import("std");
const sys = @import("sys");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);
const Kind = F.node_trace.Kind;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, problem: *F.Problem) !G {
        return G.load(a, b, c, problem, .hf);
    }
};

fn read(_: *B, buffer: B.Buffer, out: []u8) !void {
    @memcpy(out, buffer.contents()[0..out.len]);
}
const Capture = F.node_capture.Capture(B, read);
const Entry = struct { name: []const u8, rows: usize, width: usize, kind: Kind, first: usize, file: []const u8 };
const Taps = enum { ops, all, none };

fn argmax(logits: []const u16) u32 {
    var best: usize = 0;
    var bv: f32 = -std.math.inf(f32);
    for (logits, 0..) |h, i| {
        const v: f32 = @bitCast(@as(u32, h) << 16);
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return @intCast(best);
}

fn option(args: []const [:0]const u8, key: []const u8) ?[]const u8 {
    for (args) |arg| if (arg.len > key.len and std.mem.startsWith(u8, arg, key) and arg[key.len] == '=') return arg[key.len + 1 ..];
    return null;
}

fn number(args: []const [:0]const u8, key: []const u8, default: usize) !usize {
    return if (option(args, key)) |v| try std.fmt.parseInt(usize, v, 10) else default;
}

/// The final logits of `ids` fed to a fresh stream in `step`-row passes, with the sink (unfused kernels) or without.
fn fed(gpa: std.mem.Allocator, e: *E, b: *B, ids: []const u32, step: usize, traced: bool, out: []u16) !void {
    var p: F.Problem = .{};
    const slot = try e.lease();
    var at: usize = 0;
    while (at < ids.len) {
        const end = @min(ids.len, at + step);
        var capture: Capture = .{ .a = gpa, .backend = b };
        if (traced) e.trace = capture.sink();
        try e.forward(&.{.{ .state = &slot.state, .tokens = ids[at..end] }}, E.NoDraw{}, &p);
        e.trace = null;
        try e.keep(slot, end - at);
        try b.drain();
        try capture.close();
        at = end;
    }
    const logits: [*]const u16 = @ptrCast(@alignCast(slot.last.contents()));
    @memcpy(out, logits[0..out.len]);
    try e.release(slot);
}

fn tails(a: std.mem.Allocator, gpa: std.mem.Allocator, e: *E, b: *B, ids: []const u32, lengths: []const u8, window: usize) !void {
    const vocab = e.c.vocab;
    const windows = try a.alloc(u16, vocab);
    const single = try a.alloc(u16, vocab);
    const unfused = try a.alloc(u16, vocab);
    var bad: usize = 0;
    var it = std.mem.splitScalar(u8, lengths, ',');
    while (it.next()) |part| {
        const n = try std.fmt.parseInt(usize, part, 10);
        if (n == 0 or n > ids.len) return error.Usage;
        try fed(gpa, e, b, ids[0..n], window, false, windows);
        try fed(gpa, e, b, ids[0..n], 1, false, single);
        try fed(gpa, e, b, ids[0..n], 1, true, unfused);
        const same_single = std.mem.eql(u16, windows, single);
        const same_unfused = std.mem.eql(u16, windows, unfused);
        bad += @intFromBool(!same_single or !same_unfused);
        const last = if (n % window == 0) window else n % window;
        std.debug.print("QWEN4_TAIL_CHECK window={d} length={d} last_pass_rows={d} pick={d} single_rows={s} unfused={s} scratch_peak={d}/{d}\n", .{ window, n, last, argmax(windows), if (same_single) "same" else "DIFFER", if (same_unfused) "same" else "DIFFER", e.scratch.peak, e.scratch.capacity });
    }
    std.debug.print("QWEN4_TAIL_CHECK window={d} {s}\n", .{ window, if (bad == 0) "PASS" else "FAIL" });
    if (bad != 0) return error.Qwen4TailRowsDiffer;
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const gpa = std.heap.c_allocator;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 4) return error.Usage;
    const dir: []const u8 = args[2];
    const rest = args[4..];
    const context = try number(rest, "context", 16);
    const window = try number(rest, "window", 1);
    const taps = if (option(rest, "taps")) |v| std.meta.stringToEnum(Taps, v) orelse return error.Usage else Taps.ops;
    var ids: std.ArrayList(u32) = .empty;
    if (args[3][0] == '@') {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[3][1..], a, .limited(16 << 20));
        try ids.appendSlice(a, try std.json.parseFromSliceLeaky([]u32, a, bytes, .{}));
    } else {
        var it = std.mem.splitScalar(u8, args[3], ',');
        while (it.next()) |part| try ids.append(a, try std.fmt.parseInt(u32, part, 10));
    }
    const from = try number(rest, "from", 0);
    const prompt = try number(rest, "prompt", from);
    const files = try number(rest, "files", 1) != 0;
    const check = try number(rest, "check", 0) != 0;
    if (ids.items.len == 0 or from > ids.items.len or prompt > from or prompt >= ids.items.len or ids.items.len > context) return error.Usage;

    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(gpa, queue);
    defer commands.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &commands };
    var p: F.Problem = .{};
    const budget = device.maxWorkingSet() -| device.allocated();
    const e = E.open(gpa, io, args[1], &b, .{ .capacity = context, .window = window, .streams = 1, .budget = budget }, &p, Loader{}) catch |err| {
        std.debug.print("QWEN4_NODE_DUMP open failed {s} field={s}\n", .{ @errorName(err), p.name() });
        return err;
    };
    defer e.close() catch {};
    if (check) return tails(a, gpa, e, &b, ids.items, option(rest, "lengths") orelse "1,2,3,17,18", window);
    const slot = try e.lease();
    const vocab = e.c.vocab;
    const logits: [*]const u16 = @ptrCast(@alignCast(slot.last.contents()));

    var mismatches: usize = 0;
    var at: usize = 0;
    while (at < prompt) {
        const end = @min(prompt, at + window);
        try e.forward(&.{.{ .state = &slot.state, .tokens = ids.items[at..end] }}, E.NoDraw{}, &p);
        try e.keep(slot, end - at);
        try b.drain();
        at = end;
    }
    if (prompt > 0) {
        const pick = argmax(logits[0..vocab]);
        mismatches += @intFromBool(pick != ids.items[prompt]);
        std.debug.print("QWEN4_NODE_DUMP prompt={d} pick={d} next={d}\n", .{ prompt, pick, ids.items[prompt] });
    }
    var entries: std.ArrayList(Entry) = .empty;
    var picks: std.ArrayList(u32) = .empty;
    for (ids.items[prompt..], prompt..) |token, position| {
        const traced = taps != .none and position >= from;
        var capture: Capture = .{ .a = gpa, .backend = &b };
        if (traced) e.trace = capture.sink();
        if (traced and taps == .all) e.gpu.trace = capture.sink();
        try e.forward(&.{.{ .state = &slot.state, .tokens = &.{token} }}, E.NoDraw{}, &p);
        e.trace = null;
        e.gpu.trace = null;
        try e.keep(slot, 1);
        // Every tap's blit and the kernels before it have completed once the queue has drained.
        try b.drain();
        if (files) for (capture.entries.items) |entry| {
            const n = entry.rows * entry.width * @as(usize, if (entry.kind == .bf16) 2 else 4);
            const file = try std.fmt.allocPrint(a, "{d:0>4}.bin", .{entries.items.len});
            try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, file }), .data = entry.buffer.contents()[0..n] });
            try entries.append(a, .{ .name = try a.dupe(u8, entry.name), .rows = entry.rows, .width = entry.width, .kind = entry.kind, .first = entry.first, .file = file });
        };
        const tapped = capture.entries.items.len;
        try capture.close();
        const pick = argmax(logits[0..vocab]);
        try picks.append(a, pick);
        const next: ?u32 = if (position + 1 < ids.items.len) ids.items[position + 1] else null;
        if (next) |n| mismatches += @intFromBool(pick != n);
        std.debug.print("QWEN4_NODE_DUMP position={d} token={d} pick={d} next={?d} taps={d}\n", .{ position, token, pick, next, tapped });
    }
    std.debug.print("QWEN4_NODE_DUMP teacher_mismatches={d}\n", .{mismatches});
    std.debug.print("QWEN4_NODE_DUMP scratch peak={d} capacity={d} plan_rows={d}\n", .{ e.scratch.peak, e.scratch.capacity, e.plan.rows });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "last_logits.bin" }), .data = std.mem.sliceAsBytes(logits[0..vocab]) });
    if (taps != .none and files and from < ids.items.len) {
        const text = try std.json.Stringify.valueAlloc(a, entries.items, .{ .whitespace = .indent_2 });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "manifest.json" }), .data = text });
    }
    const run = .{ .engine = "metal", .token_ids = ids.items, .prompt = prompt, .from = from, .teacher_mismatches = mismatches, .rounding = "hf", .context = context, .window = window, .taps = @tagName(taps), .nodes = entries.items.len, .picks = picks.items, .resident_q8 = (sys.environment.read(bool, "TF_QWEN4_RESIDENT_Q8", false) catch false), .expert_cache_mb = (sys.environment.read(u64, "TF_QWEN4_EXPERT_CACHE_MB", 0) catch 0) };
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "run.json" }), .data = try std.json.Stringify.valueAlloc(a, run, .{ .whitespace = .indent_2 }) });
    try e.release(slot);
    std.debug.print("QWEN4_NODE_DUMP nodes={d} dir={s}\n", .{ entries.items.len, dir });
}
