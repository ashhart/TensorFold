//! Checkpoint gate: `--horizon-kv` against the same engine without it: tokens, logits, attention, whole states.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const compare = @import("flashnext_horizon_compare.zig");
const lanes = tf.lanes;
const fz = tf.flashnext_replay;
const fx = tf.flashnext_engine;
const snap = tf.flashnext_snapshot;
const Backend = tf.flashnext_backend.Backend;
const Session = tf.flashnext_session.Session;
const Diff = compare.Diff;
const Digest = compare.Digest;
const Options = compare.Options;
const Reply = compare.Reply;
const LAST = compare.LAST;
const SHORT = compare.SHORT;
const TAIL = compare.TAIL;
const Hash = std.crypto.hash.Blake3;
const print = std.debug.print;

/// Whether this tree has --horizon-kv. One without it prints its digests only: equal lines are equal bits.
const served = @hasDecl(fz.window_config, "Horizon");
const limits: compare.Limits = .{ .window = if (served) fz.window_config.Horizon.least else 12288, .past = 1 + tf.flashnext_slots.WINDOW };

const usage =
    \\tf-flashnext-horizon MODEL_DIR HORIZON_DIR [--context N] [--window N] [--prompt N] [--tokens N] [--ple-on-ssd]
    \\  Runs the same prompts without and with --horizon-kv HORIZON_DIR and compares every row bit for bit.
    \\  --context 16384   --window 12288   --tokens 32 a reply   --prompt: 1024 tokens past the window
    \\  Built in a tree that has no --horizon-kv, it prints the same "digest" lines, to compare with diff.
    \\
;

/// A conversation in the lanes and what it answered.
const Talk = struct { stream: lanes.Stream, reply: Reply };

/// The verify entry the lanes call, wrapped: the served one runs, then its rows are copied out for their replies.
const Tap = struct {
    inner: *const lanes.backend.Backend.VTable,
    talks: [2]?*Talk = .{ null, null },
    shared: usize = 0, // rounds two conversations ran in

    var now: Tap = undefined;

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        try now.inner.verify(ptr, windows, out);
        const b: *Backend = @ptrCast(@alignCast(ptr));
        const sh = b.e.r.shape;
        now.shared += @intFromBool(windows.len > 1);
        for (windows) |w| for (now.talks) |slot| if (slot) |t| if (&t.stream == w.stream) {
            const row = b.sessions[b.by.get(w.stream).?].row0;
            t.reply.add(rowsOf(b.primary.t.logits, row, w.rows(), sh.vocab * 2), rowsOf(b.primary.t.aout, row, w.rows(), sh.attnWidth() * 2));
        };
    }
};

fn rowsOf(b: fz.Buf, row: usize, n: usize, bytes: usize) []const u8 {
    return b.b.contents()[b.off + row * bytes ..][0 .. n * bytes];
}

/// States kept inside the long prompt's pass, one a mark.
const Marks = struct {
    back: *Backend,
    saved: [2]*anyopaque = undefined,
    n: usize = 0,
    err: ?anyerror = null,

    fn at(ptr: *anyopaque, stream: *lanes.Stream, pos: u32) void {
        const m: *Marks = @ptrCast(@alignCast(ptr));
        m.saved[m.n] = Backend.snapSave(m.back, stream, pos) catch |err| {
            m.err = err;
            return;
        };
        m.n += 1;
    }
};

/// Both engines' prompts. `a` starts with every row in memory and spills in mid-reply; `b` with rows on SSD.
const Plan = struct {
    o: Options,
    marks: [2]u32,
    long: []u32,
    a: []u32,
    b: []u32,

    fn init(gpa: std.mem.Allocator, o: Options) !Plan {
        const p: Plan = .{
            .o = o,
            .marks = .{ @intCast(o.window - SHORT), @intCast(o.prompt - LAST) },
            .long = try gpa.alloc(u32, o.prompt),
            .a = try gpa.alloc(u32, o.window - SHORT + TAIL),
            .b = try gpa.alloc(u32, o.prompt - LAST + TAIL),
        };
        var rng: std.Random.DefaultPrng = .init(12117);
        for ([_][]u32{ p.long, p.a, p.b }) |ids| for (ids) |*id| {
            id.* = rng.random().intRangeLessThan(u32, 1000, 100_000);
        };
        @memcpy(p.a[0..p.marks[0]], p.long[0..p.marks[0]]);
        @memcpy(p.b[0..p.marks[1]], p.long[0..p.marks[1]]);
        return p;
    }
};

/// A conversation's whole state: a digest a layer, and the tokens whose keys and values were on SSD.
const Whole = struct {
    from: usize,
    layers: []const Digest,
};

/// One loaded engine behind the lanes, as the server drives it.
const Arm = struct {
    a: std.mem.Allocator, // what was seen, kept to the end
    gpa: std.mem.Allocator,
    plan: *const Plan,
    eng: *fx.Engine,
    back: Backend,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    table: lanes.backend.Backend.VTable,
    core: lanes.Engine,
    marks: Marks,

    fn open(arm: *Arm, init: std.process.Init, plan: *const Plan, comptime paged: bool) !void {
        const o = plan.o;
        arm.a = init.arena.allocator();
        arm.gpa = init.gpa;
        arm.plan = plan;
        var settings: fz.WindowSettings = .{ .capacity = o.context, .ple_on_ssd = o.ple_on_ssd };
        if (paged) settings.horizon = .{ .dir = o.folder, .window = o.window };
        arm.eng = try fx.Engine.loadConfigured(init.gpa, init.io, o.model, null, null, settings);
        errdefer arm.eng.deinit();
        try arm.eng.warm();
        arm.eng.copy = false;
        arm.eng.hostMode();
        arm.back = try Backend.init(init.gpa, arm.eng, &.{ o.context, o.context });
        errdefer arm.back.deinit();
        arm.cfg = try lanes.Config.init(init.gpa, arm.back.facts(), fz.MAXR, 15);
        arm.clock = .{ .io = init.io };
        var tapped = arm.back.backend();
        Tap.now = .{ .inner = tapped.vtable };
        arm.table = tapped.vtable.*;
        arm.table.verify = Tap.verify;
        tapped.vtable = &arm.table;
        arm.core = lanes.Engine.init(init.gpa, &arm.cfg, tapped, arm.clock.clock());
        arm.marks = .{ .back = &arm.back };
        print("{s} the flag: FSR runtime {any}, prompts in two segments {any}, scale index {any}\n", .{ if (paged) "with" else "without", arm.eng.r.fsr != null, arm.eng.segments, arm.eng.r.sb_index });
    }

    fn close(arm: *Arm) void {
        for (arm.marks.saved[0..arm.marks.n]) |saved| Backend.snapDrop(&arm.back, saved);
        arm.core.deinit();
        arm.cfg.deinit(arm.gpa);
        arm.back.deinit();
        arm.eng.deinit();
    }

    fn session(arm: *Arm, t: *Talk) *Session {
        return &arm.back.sessions[arm.back.by.get(&t.stream).?];
    }

    /// The tokens of a conversation whose keys and values are on SSD.
    fn older(arm: *Arm, t: *Talk) usize {
        return if (served) arm.session(t).m.kvFrom() else 0;
    }

    fn kept(arm: *const Arm, i: usize) lanes.stream.Reuse {
        return .{ .saved = arm.marks.saved[i], .at = arm.plan.marks[i] };
    }

    /// Runs a prompt, from a kept state when `reuse` has one, up to its first token.
    fn begin(arm: *Arm, t: *Talk, slot: usize, ids: []const u32, reuse: lanes.stream.Reuse) !void {
        const sh = arm.eng.r.shape;
        const rows = arm.plan.o.reply;
        t.reply = try .init(arm.a, sh.vocab * 2, sh.attnWidth() * 2, rows);
        t.stream = try .init(arm.gpa, .{ .id = "parity", .prompt = ids, .max_new = rows + 1, .drafts = false, .reuse = reuse });
        errdefer t.stream.deinit(arm.gpa);
        errdefer if (!t.stream.finished) arm.core.discard(&t.stream);
        try arm.core.addStream(&t.stream);
        if (t.stream.finished or t.stream.reuse_failed or t.stream.cached != reuse.at) return error.PromptNotRun;
        const last = try arm.lastCall(if (reuse.marks.len > 0) reuse.marks[reuse.marks.len - 1] else @intCast(reuse.at), @intCast(ids.len));
        t.reply.add(rowsOf(arm.session(t).m.t.logits, 0, 1, sh.vocab * 2), arm.promptAttention(last - 1, 1));
        Tap.now.talks[slot] = t;
    }

    /// The rows of the last call of a prompt read from `from` to `len`: it left them in the prompt's workspace.
    fn lastCall(arm: *Arm, from: u32, len: u32) !u32 {
        var at = from;
        while (true) {
            const n = arm.back.promptRows(at, len);
            if (at + n == len) return if (n <= LAST) n else error.PromptInParts;
            at += n;
        }
    }

    fn promptAttention(arm: *Arm, row: usize, n: usize) []const u8 {
        return rowsOf(arm.eng.pr.b.aout, row, n, arm.eng.r.shape.attnWidth() * 2);
    }

    /// Rounds until every conversation still in the lanes has `rows` tokens.
    fn until(arm: *Arm, talks: []const *Talk, rows: usize) !void {
        for (0..2 * arm.plan.o.reply) |_| {
            var left = false;
            for (talks) |t| left = left or (!t.stream.finished and t.stream.emitted().len < rows);
            if (!left) return;
            try arm.core.step();
        }
        return error.NoProgress;
    }

    /// Takes a conversation out of the lanes; its reply stays.
    fn end(arm: *Arm, t: *Talk) Reply {
        for (&Tap.now.talks) |*slot| if (slot.* == t) {
            slot.* = null;
        };
        if (!t.stream.finished) arm.core.discard(&t.stream);
        t.reply.tokens.appendSliceAssumeCapacity(t.stream.emitted()[0..@min(t.stream.emitted().len, arm.plan.o.reply)]);
        t.stream.deinit(arm.gpa);
        return t.reply;
    }

    /// A prompt's whole reply, alone in the lanes.
    fn answer(arm: *Arm, ids: []const u32, reuse: lanes.stream.Reuse) !Reply {
        var t: Talk = undefined;
        try arm.begin(&t, 0, ids, reuse);
        errdefer _ = arm.end(&t);
        try arm.until(&.{&t}, arm.plan.o.reply);
        return arm.end(&t);
    }

    /// `a` and `b` in the lanes together, each from its kept state.
    fn beginBoth(arm: *Arm, a: *Talk, b: *Talk) !void {
        try arm.begin(a, 0, arm.plan.a, arm.kept(0));
        errdefer _ = arm.end(a);
        try arm.begin(b, 1, arm.plan.b, arm.kept(1));
    }

    fn endBoth(arm: *Arm, a: *Talk, b: *Talk) [2]Reply {
        return .{ arm.end(a), arm.end(b) };
    }

    fn whole(arm: *Arm, t: *Talk) !Whole {
        try arm.back.settle();
        const saved = try Backend.snapSave(&arm.back, &t.stream, @intCast(arm.session(t).m.pos));
        defer Backend.snapDrop(&arm.back, saved);
        const st: *const snap.State = @ptrCast(@alignCast(saved));
        const sh = arm.eng.r.shape;
        const parts = snap.shapeFor(sh, false);
        const layout: compare.Layout = .{ .linear = sh.linearLayers(), .linear_bytes = parts.deltanet, .full = parts.layers, .heads = sh.kv_heads, .key_row = parts.key_row, .raw_row = parts.raw_row, .tail = parts.tail };
        const from = if (served) st.from else 0;
        return .{ .from = from, .layers = try compare.digests(arm.a, layout, st.buf.contents()[0..st.bytes], st.at, st.hist, from, if (served) st.file else null) };
    }
};

/// What one engine answered: the long prompt, then `a` and `b`, each alone and then both in shared rounds.
const Seen = struct {
    fresh: Reply, // the long prompt read from its first token
    restored: Reply, // and from its later state
    alone: [2]Reply,
    shared: [2]Reply,
    chunk: Digest, // the last layer's attention output at the long prompt's last rows
    states: [3]Whole, // after the fresh reply and after both shared ones
    starts: [2]usize, // the tokens a and b had on SSD before their shared rounds
    rounds: usize, // that both ran in

    const both = [2][]const u8{ "a", "b" };
    const after = [3][]const u8{ "the long prompt", "a", "b" };

    fn of(arm: *Arm) !Seen {
        const p = arm.plan;
        var s: Seen = undefined;
        {
            var long: Talk = undefined;
            try arm.begin(&long, 0, p.long, .{ .marks = &p.marks, .hook = .{ .ptr = &arm.marks, .at = Marks.at } });
            errdefer _ = arm.end(&long);
            if (arm.marks.err) |err| return err;
            if (arm.marks.n != 2) return error.StatesNotKept;
            Hash.hash(arm.promptAttention(0, LAST), &s.chunk, .{});
            try arm.until(&.{&long}, p.o.reply);
            s.states[0] = try arm.whole(&long);
            s.fresh = arm.end(&long);
        }
        s.restored = try arm.answer(p.long, arm.kept(1));
        for (&s.alone, [_][]const u32{ p.a, p.b }, 0..) |*reply, ids, i| reply.* = try arm.answer(ids, arm.kept(i));
        var a: Talk = undefined;
        var b: Talk = undefined;
        try arm.beginBoth(&a, &b);
        errdefer _ = arm.endBoth(&a, &b);
        s.starts = .{ arm.older(&a), arm.older(&b) };
        try arm.until(&.{ &a, &b }, p.o.reply);
        for (s.states[1..], [_]*Talk{ &a, &b }) |*state, t| state.* = try arm.whole(t);
        s.rounds = Tap.now.shared;
        s.shared = arm.endBoth(&a, &b);
        return s;
    }

    /// A line for each thing seen, the same in every tree that gives the same bits.
    fn show(s: *const Seen) void {
        const line = struct {
            fn line(comptime name: []const u8, args: anytype, d: Digest) void {
                print("digest " ++ name ++ ": {x:0>16}\n", args ++ .{std.mem.readInt(u64, d[0..8], .big)});
            }
        }.line;
        line("long prompt, attention at its last rows", .{}, s.chunk);
        line("long prompt, fresh", .{}, s.fresh.digest());
        line("long prompt, restored", .{}, s.restored.digest());
        for (both, s.alone) |name, reply| line("{s} alone", .{name}, reply.digest());
        for (both, s.shared) |name, reply| line("{s} in shared rounds", .{name}, reply.digest());
        for (after, s.states) |name, state| {
            var d: Digest = undefined;
            Hash.hash(std.mem.sliceAsBytes(state.layers), &d, .{});
            line("whole state after {s}", .{name}, d);
        }
    }
};

/// Prints each check as it ends and counts the ones that failed.
const Report = struct {
    rows: usize,
    failed: usize = 0,

    fn line(r: *Report, ok: bool, comptime text: []const u8, args: anytype) void {
        r.failed += @intFromBool(!ok);
        print("{s} " ++ text ++ "\n", .{if (ok) "PASS" else "FAIL"} ++ args);
    }

    fn reply(r: *Report, comptime name: []const u8, args: anytype, want: *const Reply, got: *const Reply) void {
        r.part(name, args, want, got, r.rows);
    }

    /// `got` is `want`'s first `n` rows, a whole reply: as many tokens, logits and attention outputs, no more.
    fn part(r: *Report, comptime name: []const u8, args: anytype, want: *const Reply, got: *const Reply, n: usize) void {
        const d: Diff = .of(want, got);
        r.line(want.has(r.rows) and got.has(n) and d.none(n), name ++ ": {d} rows; differing tokens {d}, logits {d}, attention {d}; not finite {d}; largest KL {d}", args ++ .{ d.rows, d.tokens, d.logits, d.attention, d.odd, d.kl });
    }

    fn state(r: *Report, name: []const u8, want: Whole, got: Whole) void {
        var differ: usize = 0;
        for (want.layers, got.layers) |x, y| differ += @intFromBool(!std.mem.eql(u8, &x, &y));
        r.line(differ == 0 and want.from == 0 and got.from > 0, "whole state after {s}, {d} tokens of keys and values from SSD: differing layers {d} of {d}", .{ name, got.from, differ, want.layers.len });
    }

    /// One engine against itself: a kept state gives the fresh reply, and a shared round the reply given alone.
    fn itself(r: *Report, s: *const Seen, which: []const u8) void {
        r.reply("{s} the flag, long prompt: restored equals fresh", .{which}, &s.fresh, &s.restored);
        for (Seen.both, &s.alone, &s.shared) |name, *alone, *shared| r.reply("{s} the flag, {s}: in shared rounds equals alone", .{ which, name }, alone, shared);
    }
};

/// The same prompts with --horizon-kv: every row against `off`, then what each failure ends and what it leaves.
fn withFlag(init: std.process.Init, plan: *const Plan, r: *Report, off: *const Seen) !void {
    var arm: Arm = undefined;
    try arm.open(init, plan, true);
    defer arm.close();
    const on: Seen = try .of(&arm);
    r.itself(&on, "with");
    r.line(on.starts[0] == 0 and on.states[1].from > 0 and on.starts[1] > 0 and on.rounds + 1 == r.rows, "a spills in the middle of {d} shared rounds, b starts with {d} tokens on SSD", .{ on.rounds, on.starts[1] });
    r.line(std.mem.eql(u8, &off.chunk, &on.chunk), "long prompt, attention at its last {d} rows", .{LAST});
    r.reply("long prompt, fresh", .{}, &off.fresh, &on.fresh);
    r.reply("long prompt, restored", .{}, &off.restored, &on.restored);
    for (Seen.both, &off.alone, &on.alone) |name, *x, *y| r.reply("{s} alone", .{name}, x, y);
    for (Seen.both, &off.shared, &on.shared) |name, *x, *y| r.reply("{s} in shared rounds", .{name}, x, y);
    for (Seen.after, off.states, on.states) |name, x, y| r.state(name, x, y);
    try shortWrite(&arm, r, off);
    try lostRows(&arm, r, off);
    try again(&arm, r, off);
    try planted(&arm, r, off);
}

/// This process's files end at `most` bytes until `lift`: a write past it stops partway, as on a full volume.
const Full = struct {
    limit: std.posix.rlimit,
    signal: std.posix.Sigaction,

    fn at(most: usize) !Full {
        var f: Full = .{ .limit = try std.posix.getrlimit(.FSIZE), .signal = undefined };
        const ignore: std.posix.Sigaction = .{ .handler = .{ .handler = std.posix.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 };
        std.posix.sigaction(.XFSZ, &ignore, &f.signal);
        errdefer std.posix.sigaction(.XFSZ, &f.signal, null);
        try std.posix.setrlimit(.FSIZE, .{ .cur = @intCast(most), .max = f.limit.max });
        return f;
    }

    fn lift(f: *const Full) void {
        std.posix.setrlimit(.FSIZE, f.limit) catch {};
        std.posix.sigaction(.XFSZ, &f.signal, null);
    }
};

/// A limit on file sizes stops `a`'s write in a shared round: `a` ends there and `b` answers as it always does.
fn shortWrite(arm: *Arm, r: *Report, off: *const Seen) !void {
    var a: Talk = undefined;
    var b: Talk = undefined;
    try arm.beginBoth(&a, &b);
    {
        errdefer _ = arm.endBoth(&a, &b);
        const full: Full = try .at(64 << 20); // the first layers' rows fit
        defer full.lift();
        try arm.until(&.{ &a, &b }, r.rows);
    }
    const how = if (a.stream.finished and a.stream.reason == .@"error") a.stream.problem else "no error";
    const got = arm.endBoth(&a, &b);
    r.line(std.mem.eql(u8, how, "HorizonWrite"), "a write stopped by a file size limit in a shared round: a ends with {s}", .{how});
    r.part("a, up to the round whose write stopped", .{}, &off.shared[0], &got[0], SHORT - TAIL + 1);
    r.reply("b, in the rounds where a's write stopped", .{}, &off.shared[1], &got[1]);
}

/// `b`'s file loses its rows between two shared rounds: the next one ends both conversations with HorizonRead.
fn lostRows(arm: *Arm, r: *Report, off: *const Seen) !void {
    const before = 8; // tokens each has by then
    var a: Talk = undefined;
    var b: Talk = undefined;
    try arm.beginBoth(&a, &b);
    const how = how: {
        errdefer _ = arm.endBoth(&a, &b);
        try arm.until(&.{ &a, &b }, before);
        try arm.session(&b).m.horizon.?.page.file.truncate();
        break :how if (arm.core.step()) |_| "no error" else |err| @errorName(err);
    };
    r.line(std.mem.eql(u8, how, "HorizonRead"), "b's rows lost on SSD: the shared round that reads them ends with {s}", .{how});
    for (Seen.both, &off.shared, &arm.endBoth(&a, &b)) |name, *x, *y| r.part("{s}, up to the round that reads the lost rows", .{name}, x, y, before);
}

/// Both conversations once more: the failures before left nothing behind.
fn again(arm: *Arm, r: *Report, off: *const Seen) !void {
    var a: Talk = undefined;
    var b: Talk = undefined;
    try arm.beginBoth(&a, &b);
    {
        errdefer _ = arm.endBoth(&a, &b);
        try arm.until(&.{ &a, &b }, r.rows);
    }
    for (Seen.both, &off.shared, &arm.endBoth(&a, &b)) |name, *x, *y| r.reply("{s} in shared rounds, after both failures", .{name}, x, y);
}

/// The check of the checks: `b` twice from one state, a layer's rows on SSD written as they were, then as zeros.
fn planted(arm: *Arm, r: *Report, off: *const Seen) !void {
    const st: *const snap.State = @ptrCast(@alignCast(arm.marks.saved[1]));
    const file = st.file orelse return error.NothingSpills;
    const sh = arm.eng.r.shape;
    const plane = sh.kv_heads * st.from * sh.head_dim * 2;
    const bytes = try arm.gpa.alloc(u8, 2 * plane);
    defer arm.gpa.free(bytes);
    const blocks = st.from / 4;
    try file.read(0, 0, blocks, .{ .keys = bytes.ptr, .vals = bytes.ptr + plane, .stride = st.from }, 0);
    for ([_][]const u8{ "as they were", "as zeros" }, 0..) |how, zeros| {
        if (zeros == 1) @memset(bytes, 0);
        try file.write(0, 0, blocks, .{ .keys = bytes.ptr, .vals = bytes.ptr + plane, .stride = st.from }, 0);
        const d: Diff = .of(&off.alone[1], &try arm.answer(arm.plan.b, arm.kept(1)));
        const ok = if (zeros == 1) d.all(r.rows) else d.none(r.rows) and !d.all(r.rows);
        r.line(ok, "b alone, one layer's rows on SSD written {s}: of {d} rows, logits differ in {d} and attention in {d}; largest KL {d}", .{ how, d.rows, d.logits, d.attention, d.kl });
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const o = Options.parse(args, limits) catch |err| {
        print("{s}{t}\n", .{ usage, err });
        std.process.exit(2);
    };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const plan: Plan = try .init(init.arena.allocator(), o);
    print("context {d}, window {d}, prompt {d}, {d} tokens a reply, states kept at {d} and {d}, n-gram table on SSD {any}\n", .{ o.context, o.window, o.prompt, o.reply, plan.marks[0], plan.marks[1], o.ple_on_ssd });
    var r: Report = .{ .rows = o.reply };
    const off = off: {
        var arm: Arm = undefined;
        try arm.open(init, &plan, false);
        defer arm.close();
        break :off try Seen.of(&arm);
    };
    off.show();
    r.itself(&off, "without");
    if (served) try withFlag(init, &plan, &r, &off);
    print("{s}: {d} failed\n", .{ if (r.failed == 0) "PASS" else "FAIL", r.failed });
    if (r.failed > 0) std.process.exit(1);
}
