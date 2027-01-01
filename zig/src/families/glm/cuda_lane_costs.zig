//! Rank 0 keeps MTP prices and each drafter's expert forms by window width per build and timing identity.
const std = @import("std");
const sys = @import("sys");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const follow = @import("cuda_follow.zig");
const fw = @import("cuda_forward.zig");
const dflash = @import("dflash.zig");
const rule = lanes.cost_rule;
const cache = lanes.cost_cache;

pub const measurements = @import("cuda_lane_cost_measure.zig");
/// Timed widths, with straight-line prices between adjacent measurements.
pub const widths = measurements.widths;
/// The text's tokens before the timed windows.
const prefix = 16;
/// Rows a scratch sequence runs at most before it begins again, within one KV page or two.
const room = 512;
const max_held = dflash.BLOCK - 1;

comptime {
    std.debug.assert(widths[0] == 1 and widths[widths.len - 1] == fw.window_rows);
}

/// What the lane core prices by: a window's ms at every width and one draft's.
pub const Table = struct { window: [fw.window_rows]lanes.config.Cost, step_ms: f64 };

/// What a load times and a later load of this build reads back.
pub const Kept = measurements.Kept;

/// Every width's ms, straight between the timed ones and never falling as rows grow.
pub fn table(k: Kept) Table {
    var t: Table = .{ .window = undefined, .step_ms = k.step_ms };
    var seg: usize = 0;
    var last: f64 = 0;
    for (&t.window, 1..) |*c, w| {
        while (widths[seg + 1] < w) seg += 1;
        const lo: f64 = @floatFromInt(widths[seg]);
        const hi: f64 = @floatFromInt(widths[seg + 1]);
        const at = (@as(f64, @floatFromInt(w)) - lo) / (hi - lo);
        last = @max(last, k.ms[seg] + at * (k.ms[seg + 1] - k.ms[seg]));
        c.* = .{ .width = @intCast(w), .ms = last };
    }
    return t;
}

/// Whether a table read back holds prices at all.
pub fn usable(k: Kept) bool {
    return measurements.reusable(k, false);
}

/// DFlash2 retains its seed prices; only MTP publishes a measured table to the lane core.
pub fn tableFor(k: Kept, block: bool) ?Table {
    return if (block) null else table(k);
}

/// Rank 0 chooses forms; priced DFlash2 also publishes a measured table, with seed prices on refusal.
pub fn price(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, x: follow.Leader) !?Table {
    const e = x.e;
    const pin = try pinnedForm();
    const block = e.drafter != null;
    const priced = block and e.m.priced_windows;
    if (!wantsTiming(e.mtp, block, priced, e.capacity)) return untimed(x, pin);
    var name: [256]u8 = undefined;
    var shape: [512]u8 = undefined;
    const parts = try keyParts(e, ctx, &name, &shape, pin);
    const key = if (parts) |v| cache.key(gpa, io, &v) catch null else null;
    if (key) |k| if (cache.load(Kept, gpa, io, k)) |kept| if (reuses(kept, block and !priced, pin)) {
        try x.expertForm(measurements.rows(kept.fact));
        try x.idle();
        report(kept, "kept", block and !priced, pin != null);
        return tableForMode(kept, block, priced);
    };
    const path = try std.fs.path.join(gpa, &.{ dir, "tokenizer.json" });
    defer gpa.free(path);
    var tok = try core.tokenizer.loadTokenizer(io, gpa, path);
    defer tok.deinit();
    const ids = try tok.encode(gpa, rule.text);
    defer gpa.free(ids);
    if (ids.len < prefix + fw.window_rows + 1) {
        if (priced) return untimed(x, pin);
        return error.CostTextTooShort;
    }
    var s: Scratch = .{ .x = x, .io = io, .ids = ids, .most = @min(room, e.capacity - fw.window_rows - prefix - 2), .drafting = !block or priced };
    try s.begin();
    const measured = if (priced) try attempt(&s, block, pin) else try measurements.measure(&s, block, pin);
    var kept = measured orelse {
        std.log.warn("glm: window timing failed; using seed prices", .{});
        return fallback(x, pin);
    };
    const reference = if (!block and parts != null) cache.referenceKey(&parts.?) else null;
    if (reference) |key_ref| if (cache.load(Kept, gpa, io, key_ref)) |r| if (rule.drifted(&kept.ms, &r.ms)) try rule.again(Windows{ .s = &s }, &kept.ms);
    try x.release(0);
    try x.idle();
    if (key) |k| cache.save(Kept, gpa, io, k, kept);
    if (reference) |key_ref| cache.save(Kept, gpa, io, key_ref, kept);
    report(kept, "timed", block and !priced, pin != null);
    return tableForMode(kept, block, priced);
}

/// A kept record stands for this load when it holds prices and, under a named form, was kept at that form.
fn reuses(kept: Kept, block: bool, pin: ?bool) bool {
    return measurements.reusable(kept, block) and (pin == null or kept.fact == measurements.every(pin.?));
}

/// TF_GLM_EXPERT_FORM on rank 0, which chooses every rank's form: null races classic and factored, else the one named.
fn pinnedForm() !?bool {
    const i = (try sys.environment.read(?u64, "TF_GLM_EXPERT_FORM", null)) orelse return null;
    return i == 1;
}

/// A load that times nothing still sends a named form to every rank; unnamed, the forms stay classic.
fn untimed(x: anytype, pin: ?bool) !?Table {
    const f = pin orelse return null;
    try x.expertForm(measurements.rows(measurements.every(f)));
    try x.idle();
    std.log.info(untimed_line, .{if (f) "factored" else "classic"});
    return null;
}

/// The startup lines; a named form puts ` (TF_GLM_EXPERT_FORM)` right after the form's word.
const window_line = "glm: windows ({s}): {d:.2} ms at 1 row, {d:.2} at 4, {d:.2} at 32, a draft {d:.2} ms; experts {s}{s}";
const form_line = "glm: expert form ({s}): {s}{s}; DFlash2 keeps its seed window and step prices";
const untimed_line = "glm: expert form (untimed): {s} (TF_GLM_EXPERT_FORM)";

fn report(k: Kept, how: []const u8, block: bool, pinned: bool) void {
    var buf: [64]u8 = undefined;
    const form = words(k.fact, &buf);
    if (block) {
        std.log.info(form_line, .{ how, form, named(pinned) });
        return;
    }
    std.log.info(window_line, .{ how, k.ms[0], k.ms[3], k.ms[widths.len - 1], k.step_ms, form, named(pinned) });
}

fn named(pinned: bool) []const u8 {
    return if (pinned) " (TF_GLM_EXPERT_FORM)" else "";
}

/// One word when every width shares a form, else the more common form and the widths where the other runs.
fn words(fact: u64, buf: []u8) []const u8 {
    if (fact == 0) return "classic";
    if (fact == measurements.all) return "factored";
    const most = @as(usize, @popCount(fact)) * 2 > widths.len;
    const other = if (most) measurements.all & ~fact else fact;
    const head = std.fmt.bufPrint(buf, "{s}, {s} at", .{ if (most) "factored" else "classic", if (most) "classic" else "factored" }) catch return "by width";
    var len = head.len;
    var left: usize = @popCount(other);
    for (widths, 0..) |w, i| {
        if ((other >> @intCast(i)) & 1 == 0) continue;
        left -= 1;
        const sep: []const u8 = if (len == head.len) " " else if (left == 0) " and " else ", ";
        len += (std.fmt.bufPrint(buf[len..], "{s}{d}", .{ sep, w }) catch return "by width").len;
    }
    len += (std.fmt.bufPrint(buf[len..], " {s}", .{if (other == 1) "row" else "rows"}) catch return "by width").len;
    return buf[0..len];
}

/// Cache identity: the GPU and driver, this checkpoint and drafter, the settings a window's time follows, a named form.
pub fn keyParts(e: *const engine.Engine, ctx: *const cuda.Context, name: []u8, shape: []u8, pin: ?bool) !?[3][]const u8 {
    const at = cacheShape(e, try ctx.capability(), try ctx.d.version(), shape, pin) orelse return null;
    return .{ if (e.drafter != null) "glm-cuda-form" else "glm-cuda", ctx.name(name) catch "gpu", at };
}

/// An oversized identity disables caching; it does not reject a valid model or truncate a key.
fn cacheShape(e: *const engine.Engine, sm: usize, driver: c_int, shape: []u8, pin: ?bool) ?[]const u8 {
    return keyShape(e, sm, driver, shape, pin) catch {
        std.log.warn("glm: lane cost identity exceeds its buffer; skipping the lane cost cache", .{});
        return null;
    };
}

/// A named form ends the identity, so a race's kept prices and a named form's never stand in for each other.
fn keyShape(e: *const engine.Engine, sm: usize, driver: c_int, shape: []u8, pin: ?bool) ![]const u8 {
    const set = e.settings;
    const hex = std.fmt.bytesToHex(e.checkpoint_digest, .lower);
    const draft_hex = std.fmt.bytesToHex(if (e.drafter) |dr| dr.checkpoint_digest else @as([32]u8, @splat(0)), .lower);
    const tail: []const u8 = if (pin) |f| (if (f) " form factored" else " form classic") else "";
    const head = try std.fmt.bufPrint(shape, "sm{d} cuda{d} ranks{d} {s} drafter{d}/{d}/{s} layers{d} l2{d}/{d}/{d}/{d}/{d} warps{d} kda{d} mm{d} bits{d}/{d} kv8{d} pages{d} host{d} roce{d} p2p{s}/{s}/{s} pad{d} pdl{d} dsel{d} wide{d} decode{d}{s}", .{
        sm,                                                 driver,                       e.share.world,                          hex[0..],                                   @intFromBool(e.drafter != null),
        if (e.drafter) |dr| dr.bits else @as(u8, 0),        draft_hex[0..],               set.layers,                             @intFromBool(set.l2pf.on),                  @intFromBool(set.l2pf.named),
        set.l2pf.mb,                                        set.l2pf.ctas,                set.l2pf.pace_gbps,                     e.m.experts.nvfp4.warps,                    @intFromBool(set.kda_wide),
        @intFromBool(set.tiled),                            set.dense_bits,               set.head_bits,                          @intFromBool(set.kv8),                      @intFromBool(set.pages),
        set.kv_host,                                        @intFromBool(set.roce_multi), sys.getenv("NCCL_P2P_LEVEL") orelse "", sys.getenv("NCCL_MIN_NCHANNELS") orelse "", sys.getenv("NCCL_MAX_NCHANNELS") orelse "",
        @intFromBool(set.kda_pad),                          @intFromBool(e.m.mm.pdl),     @intFromBool(e.m.dsel),                 @intFromBool(set.roce_wide),                @as(u8, @intFromBool(set.gather_post)) | (@as(u8, @intFromBool(set.shared_expert)) << 1),
        if (e.m.experts.wide_tile) " expertTile64" else "",
    });
    // TF_GLM_KV_SPLIT on a call of its own (the key above is at a format call's 32-argument limit), before the pin
    const split = try std.fmt.bufPrint(shape[head.len..], " split{d}{s}{s}{s}{s}{s}", .{ @intFromBool(set.kv_split), if (e.drafter != null and e.m.priced_windows) " pricedWindows" else "", if (set.mtp_chain) " mtpChainChecked" else "", if (set.kv_ranks) " kvRanks" else "", if (e.w.table != null) " sentRows" else "", tail });
    return shape[0 .. head.len + split.len];
}

const Windows = struct {
    s: *Scratch,
    pub fn time(w: Windows, i: usize) !f64 {
        return (try w.s.round(widths[i], 0)).window;
    }
};

/// Slot 0's scratch stream: rounds as a served stream runs them, begun again before it passes `most` rows.
const Scratch = struct {
    x: follow.Leader,
    io: std.Io,
    ids: []const u32,
    most: usize,
    drafting: bool = true,
    at: usize = prefix, // the next window's pending token in the text, which repeats
    out: [fw.window_rows]u32 = undefined,
    held: [@max(max_held, engine.max_drafts)]u32 = undefined,
    chances: [@max(max_held, engine.max_drafts)]f64 = undefined,

    pub fn form(s: *Scratch, fact: u64) !void {
        try s.x.expertForm(measurements.rows(fact));
    }

    pub fn window(s: *Scratch, i: usize) !f64 {
        return (try s.round(widths[i], 0)).window;
    }

    pub fn draft(s: *Scratch, depth: usize) !f64 {
        return (try s.round(1, depth)).draft;
    }

    fn token(s: *const Scratch, r: usize) u32 {
        return s.ids[(s.at + r) % s.ids.len];
    }

    fn begin(s: *Scratch) !void {
        const e = s.x.e;
        try s.x.bind(0);
        const pages: []const u32 = if (e.pages) |p| try p.open(0, prefix, s.most) else &.{};
        try s.x.beginOn(null, pages, 0);
        _ = try s.x.prefill(s.ids[0..prefix], null, null, null);
        s.at = prefix;
        if (s.drafting) try s.absorb(true, s.token(0), 0);
    }

    /// A window of `rows` from its step to its picks, then one row kept and `depth` drafts from its next token.
    fn round(s: *Scratch, rows: usize, depth: usize) !struct { window: f64, draft: f64 } {
        const e = s.x.e;
        if (e.pos() + fw.window_rows + 2 >= prefix + s.most) {
            try s.x.release(0);
            try s.begin();
        }
        var ids: [fw.window_rows]u32 = undefined;
        for (ids[0..rows], 0..) |*t, r| t.* = s.token(r);
        try e.stream.synchronize(); // the last round's work is not this window's
        var clock: lanes.backend.WallClock = .{ .io = s.io };
        clock.clock().start();
        try s.x.verify(ids[0..rows], s.out[0..rows], 0);
        const window_ms = clock.clock().elapsedMs(.cost);
        try s.x.keep(1);
        s.at += 1;
        try e.stream.synchronize();
        clock.clock().start();
        if (s.drafting) try s.absorb(false, s.token(0), depth);
        return .{ .window = window_ms, .draft = clock.clock().elapsedMs(.cost) };
    }

    /// The head, or the drafter's block, takes the kept row and proposes `depth` drafts after `next`.
    fn absorb(s: *Scratch, from_prompt: bool, next: u32, depth: usize) !void {
        if (s.x.e.drafter != null) {
            var reqs = [_]dflash.Req{.{ .slot = 0, .pos = 0, .n = @intFromBool(!from_prompt), .anchor = next, .propose = depth > 0, .out = &s.held, .probs = &s.chances }};
            return s.x.block(&reqs);
        }
        try s.x.draft(from_prompt, &.{next}, depth, &s.held, null);
    }
};

test "GLM cost identity: the consumed key includes drafter precision and all timing knobs" {
    var e: engine.Engine = undefined;
    e.settings = .{};
    e.checkpoint_digest = @splat(1);
    e.share.world = 2;
    e.m.experts.nvfp4.warps = 4;
    e.m.mm.pdl = true;
    e.m.dsel = true;
    e.m.experts.wide_tile = false;
    e.m.priced_windows = false;
    e.w.table = null;
    var dr: dflash.Drafter = undefined;
    dr.bits = 4;
    dr.checkpoint_digest = @splat(2);
    e.drafter = &dr;
    var base: [512]u8 = undefined;
    const before = try keyShape(&e, 121, 13000, &base, null);
    for (0..23) |which| {
        const original = e.settings;
        switch (which) {
            0 => dr.bits = 0,
            1 => dr.checkpoint_digest[31] ^= 1,
            2 => e.settings.layers = 1,
            3 => e.settings.l2pf.on = false,
            4 => e.settings.l2pf.named = true,
            5 => e.settings.l2pf.mb += 1,
            6 => e.settings.l2pf.ctas += 1,
            7 => e.settings.l2pf.pace_gbps += 1,
            8 => e.m.experts.nvfp4.warps = 1,
            9 => e.drafter = null,
            10 => e.checkpoint_digest[31] ^= 1,
            11 => e.settings.kda_pad = true,
            12 => e.m.mm.pdl = false,
            13 => e.m.dsel = false,
            14 => e.settings.roce_wide = true,
            15 => e.m.experts.wide_tile = true,
            16 => e.settings.gather_post = false,
            17 => e.settings.shared_expert = false,
            18 => e.m.priced_windows = true,
            19 => e.settings.kv_split = true, // the timing stream books its pages from one owner's class
            20 => e.settings.mtp_chain = true,
            21 => e.settings.kv_ranks = true, // a window then gathers its latent rows
            22 => e.w.table = .{ .map = &.{}, .rows = &.{}, .row = 0 }, // the host then sends each window's token rows
            else => unreachable,
        }
        var changed: [512]u8 = undefined;
        const after = try keyShape(&e, 121, 13000, &changed, null);
        try std.testing.expect(!std.mem.eql(u8, before, after));
        if (which == 20) try std.testing.expect(std.mem.indexOf(u8, after, " mtpChainChecked") != null);
        e.settings = original;
        e.drafter = &dr;
        dr.bits = 4;
        dr.checkpoint_digest = @splat(2);
        e.checkpoint_digest = @splat(1);
        e.m.experts.nvfp4.warps = 4;
        e.m.mm.pdl = true;
        e.m.dsel = true;
        e.m.experts.wide_tile = false;
        e.m.priced_windows = false;
        e.w.table = null;
    }
    // a named form only ends the identity, so the race's key stays as it was
    var classic: [512]u8 = undefined;
    var factored: [512]u8 = undefined;
    const pinned = try keyShape(&e, 121, 13000, &classic, false);
    try std.testing.expect(std.mem.startsWith(u8, pinned, before) and pinned.len > before.len);
    try std.testing.expect(!std.mem.eql(u8, pinned, try keyShape(&e, 121, 13000, &factored, true)));
}

test "GLM cost identity: a named form's startup line ends at (TF_GLM_EXPERT_FORM), and a raced one as it did" {
    var buf: [256]u8 = undefined;
    const raced = try std.fmt.bufPrint(&buf, window_line, .{ "timed", 29.73, 44.02, 130.65, 1.53, "classic", named(false) });
    try std.testing.expect(std.mem.endsWith(u8, raced, "130.65 at 32, a draft 1.53 ms; experts classic"));
    const kept = try std.fmt.bufPrint(&buf, window_line, .{ "kept", 29.73, 44.02, 130.65, 1.53, "factored", named(true) });
    try std.testing.expect(std.mem.endsWith(u8, kept, "a draft 1.53 ms; experts factored (TF_GLM_EXPERT_FORM)"));
    const form = try std.fmt.bufPrint(&buf, form_line, .{ "timed", "classic", named(true) });
    try std.testing.expect(std.mem.startsWith(u8, form, "glm: expert form (timed): classic (TF_GLM_EXPERT_FORM); DFlash2"));
    try std.testing.expectEqualStrings("glm: expert form (untimed): factored (TF_GLM_EXPERT_FORM)", try std.fmt.bufPrint(&buf, untimed_line, .{"factored"}));
}

test "GLM cost identity: a load that times nothing sends a named form to every rank once, and nothing unnamed" {
    const Leader = struct {
        form: ?u64 = null,
        sent: usize = 0,
        idles: usize = 0,
        pub fn expertForm(l: *@This(), forms: u64) !void {
            l.form = forms;
            l.sent += 1;
        }
        pub fn idle(l: *@This()) !void {
            l.idles += 1;
        }
    };
    for ([_]?bool{ null, false, true }) |pin| {
        var l: Leader = .{};
        try std.testing.expect((try untimed(&l, pin)) == null);
        try std.testing.expectEqual(if (pin) |f| @as(?u64, measurements.rows(measurements.every(f))) else null, l.form);
        try std.testing.expectEqual(@as(usize, @intFromBool(pin != null)), l.sent);
        try std.testing.expectEqual(l.sent, l.idles);
    }
}

test "GLM cost identity: a record kept at one named form is not reused at the other" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var e: engine.Engine = undefined;
    e.settings = .{};
    e.checkpoint_digest = @splat(1);
    e.share.world = 2;
    e.m.experts.nvfp4.warps = 4;
    e.m.mm.pdl = true;
    e.m.dsel = true;
    e.m.experts.wide_tile = false;
    e.m.priced_windows = false;
    e.w.table = null;
    e.drafter = null;
    var shapes: [2][512]u8 = undefined;
    var keys: [2][32]u8 = undefined;
    for ([_]bool{ false, true }, 0..) |fact, i| {
        const parts = [_][]const u8{ "glm-cuda", "gpu", try keyShape(&e, 121, 13000, &shapes[i], fact) };
        keys[i] = cache.buildKey("engine", &parts);
    }
    var ms: [widths.len]f64 = undefined;
    for (&ms, widths) |*m, w| m.* = 20 + @as(f64, @floatFromInt(w));
    cache.saveAt(Kept, a, io, keys[0], .{ .ms = ms, .step_ms = 1.5, .fact = 0 }, root);
    // a load that names factored looks under its own key and finds nothing to reuse
    try std.testing.expect(cache.loadAt(Kept, a, io, keys[1], root) == null);
    // the classic load reads the record back and reuses it, as the race does; factored would refuse even this record
    const classic = cache.loadAt(Kept, a, io, keys[0], root).?;
    try std.testing.expect(reuses(classic, false, false) and reuses(classic, false, null));
    try std.testing.expect(!reuses(classic, false, true));
    var factored = classic;
    factored.fact = measurements.every(true);
    try std.testing.expect(reuses(factored, false, true) and !reuses(factored, false, false));
    // a record raced by width stands for the race alone, not for either named form
    var mixed = classic;
    mixed.fact = 1;
    try std.testing.expect(reuses(mixed, false, null) and !reuses(mixed, false, true) and !reuses(mixed, false, false));
}

test "GLM cost identity: a raced line names the more common form and the widths where the other runs" {
    var buf: [64]u8 = undefined;
    const all = measurements.all;
    try std.testing.expectEqualStrings("classic", words(0, &buf));
    try std.testing.expectEqualStrings("factored", words(all, &buf));
    try std.testing.expectEqualStrings("factored, classic at 4 and 6 rows", words(all & ~@as(u64, 0b11000), &buf));
    try std.testing.expectEqualStrings("factored, classic at 32 rows", words(all >> 1, &buf));
    try std.testing.expectEqualStrings("classic, factored at 1 row", words(1, &buf));
    try std.testing.expectEqualStrings("classic, factored at 1, 2 and 32 rows", words(0b10_0000_0011, &buf));
    try std.testing.expectEqualStrings("classic, factored at 8, 12, 16, 24 and 32 rows", words(0b11_1110_0000, &buf));
}

/// Strict opt-in read once by Modules.load; startup's GLM scope validates it before device work.
pub fn pricedWindows() !bool {
    return sys.environment.read(bool, "TF_GLM_PRICED_WINDOWS", false);
}

pub fn tableForMode(k: Kept, block: bool, priced: bool) ?Table {
    if (block and !priced) return null;
    if (priced and !measurements.reusable(k, false)) return null;
    return table(k);
}

/// A failed priced race can use seeds; allocation failure and failed caller cleanup remain fatal.
pub fn attempt(timer: anytype, block: bool, pin: ?bool) !?Kept {
    const kept = measurements.measureMode(timer, block, pin, true) catch |err| {
        const failure: anyerror = err;
        if (failure == error.OutOfMemory) return failure;
        return null;
    };
    return if (measurements.reusable(kept, false)) kept else null;
}

/// A block drafter can price the target without an MTP head; scratch still needs two full windows after its prefix.
pub fn wantsTiming(mtp: bool, block: bool, priced: bool, capacity: usize) bool {
    return (mtp or (block and priced)) and capacity >= prefix + 2 * fw.window_rows + 2;
}

/// An interrupted race cannot leave its last form selected or scratch stream live before serving on seed prices.
pub fn fallback(x: anytype, pin: ?bool) !?Table {
    try x.release(0);
    try x.expertForm(measurements.rows(measurements.every(pin orelse false)));
    try x.idle();
    return null;
}
