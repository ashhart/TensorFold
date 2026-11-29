//! Kolibri-1's EAGLE-3 drafter on a prompt-cache hit: the pass re-runs the kept rows it reads, its state as cold.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const layer_tests = @import("kolibri_layer_tests.zig");
const Gpu = check.Gpu;

const Rig = layer_tests.Rig;
const count = 64; // reply tokens

/// A finished stream's reply and the drafts it landed.
const Ran = struct { reply: []u32, accepted: u64 };

const Kit = struct {
    gpu: Gpu,
    kb: *kolibri1.backend.Kolibri,
    d: *kolibri1.drafter.Drafter,
    x: *lanes.drafted.Drafted,

    /// One drafted stream to its end (a lone stream opens drafter slot 0, the lowest free).
    fn run(k: Kit, s: *lanes.Stream) !Ran {
        const gpa = k.gpu.gpa;
        var cfg = try lanes.Config.init(gpa, k.x.facts(k.kb.facts()), kolibri1.backend.max_window, kolibri1.backend.max_window - 1);
        defer cfg.deinit(gpa);
        var clock: lanes.fake.FixedClock = .{};
        var engine = lanes.Engine.init(gpa, &cfg, k.x.backend(), clock.clock());
        defer engine.deinit();
        try engine.addStream(s);
        while (engine.activeCount() > 0) try engine.step();
        return .{ .reply = try gpa.dupe(u32, s.emitted()), .accepted = s.accepted };
    }

    /// Slot 0's last output row, then its K and V rows of positions [lo, hi) (each at its place in the ring).
    fn slot(k: Kit, lo: usize, hi: usize) ![]u8 {
        try k.kb.s.synchronize();
        const e = &k.d.e;
        const att = e.dims.heads * e.dims.head_dim * 2;
        const head = e.dims.hidden * 2;
        const bytes = try k.gpu.gpa.alloc(u8, head + 2 * (hi - lo) * att);
        errdefer k.gpu.gpa.free(bytes);
        try cuda.memory.download(k.gpu.d, e.out, bytes[0..head]);
        var at_: usize = head;
        for ([_]u64{ e.kc, e.vc }) |cache| for (lo..hi) |p| {
            try cuda.memory.download(k.gpu.d, cache + (p % e.dims.ring()) * att, bytes[at_..][0..att]);
            at_ += att;
        };
        return bytes;
    }
};

fn hash(b: []const u8) u64 {
    return std.hash.Wyhash.hash(0, b);
}

/// The state kept at `at` by a plain stream of `p`, through the target's own path.
fn keep(gpa: std.mem.Allocator, kb: *kolibri1.backend.Kolibri, p: []const u32, at: u32) !*kolibri1.snap.Saved {
    const Keep = struct {
        kb: *kolibri1.backend.Kolibri,
        saved: ?*kolibri1.snap.Saved = null,
        fn hook(ptr: *anyopaque, s: *lanes.Stream, mark: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.saved = self.kb.saveState(s, mark) catch null;
        }
    };
    var kept: Keep = .{ .kb = kb };
    var marks = [_]u32{at};
    var ks = try lanes.Stream.init(gpa, .{ .id = "keep", .prompt = p[0..@min(p.len, at + 100)], .max_new = 1, .drafts = false, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &kept, .at = Keep.hook } } });
    defer ks.deinit(gpa);
    try kb.backend().prefill(&ks);
    kb.backend().release(&ks);
    return kept.saved orelse error.NothingKept;
}

/// `p` drafted to its end from `saved` at `at` (null: cold) after another prompt filled slot 0: its slot from `lo`.
fn resumedRun(k: Kit, ids: []const u32, p: []const u32, saved: ?*kolibri1.snap.Saved, at: u32, sampling: ?lanes.Sampling, lo: usize) !struct { ran: Ran, slot: []u8, rebuilt: ?u32 } {
    const gpa = k.gpu.gpa;
    var fs = try lanes.Stream.init(gpa, .{ .id = "fill", .prompt = ids[12000..][0..p.len], .max_new = 8, .drafts = true });
    defer fs.deinit(gpa);
    const filled = try k.run(&fs);
    gpa.free(filled.reply);
    var reuse: lanes.stream.Reuse = .{};
    if (saved) |v| reuse = .{ .saved = v, .at = at };
    var s = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = p, .max_new = count, .sampling = sampling, .drafts = true, .reuse = reuse });
    defer s.deinit(gpa);
    const ran = try k.run(&s);
    errdefer gpa.free(ran.reply);
    if (saved != null and (s.cached != at or s.reuse_failed)) return error.NotResumed;
    return .{ .ran = ran, .slot = try k.slot(lo, p.len + count - 1), .rebuilt = s.rebuilt };
}

/// Restored before the reach or inside it: state, drafts and reply == a cold prefill's, greedy and seeded.
pub fn resumed(gpu: Gpu, model: []const u8, dir: []const u8, ids_file: []const u8, count_text: []const u8) !void {
    const gpa = gpu.gpa;
    _ = count_text;
    const ids = try layer_tests.readIds(gpu, ids_file);
    defer gpa.free(ids);
    if (ids.len < 20000) return error.TooFewIds;
    var rig: Rig = undefined;
    try rig.init(gpu, model, null, 8192, 4, kolibri1.forward.prompt_rows);
    defer rig.deinit();
    var kb = try kolibri1.backend.Kolibri.init(gpa, gpu.d, &rig.m, &rig.k, rig.s);
    defer kb.deinit();
    const tap_rows = kolibri1.taps.heldRows(rig.m.max_rows, kolibri1.paging.slotCap(&rig.m));
    const d = try kolibri1.drafter.Drafter.open(gpa, gpu.io, &kb, &rig.k, dir, .{ .slots = 4, .now = 2, .left = null, .tap_rows = tap_rows });
    defer d.deinit();
    var x = try lanes.drafted.Drafted.init(gpa, kb.backend(), d.drafter()); // the target's tap rows, as the server
    defer x.deinit();
    try d.reserve(4); // after them: its absorb timing reads the tap rows
    const k: Kit = .{ .gpu = gpu, .kb = &kb, .d = d, .x = &x };
    const reach = d.e.dims.reach();
    var bad: usize = 0;
    const Case = struct { name: []const u8, len: usize, at: u32, rebuilt: ?u32 };
    const cases = [_]Case{
        .{ .name = "before the reach", .len = 3001 + reach + 60, .at = 3001, .rebuilt = null },
        .{ .name = "inside the reach", .len = 4001, .at = 3001, .rebuilt = null }, // fillers
        .{ .name = "a short prompt", .len = 131, .at = 45, .rebuilt = 0 }, // the served benchmark's shape
    };
    for (cases) |c| {
        const p = ids[0..c.len];
        const saved = try keep(gpa, &kb, p, c.at);
        defer kb.dropState(saved);
        const lo = (p.len - 1) -| reach;
        for ([_]?lanes.Sampling{ null, .{ .seed = 7, .temperature = 0.8, .top_k = 20, .top_p = 0.95 } }) |sampling| {
            const cold = try resumedRun(k, ids, p, null, 0, sampling, lo);
            defer gpa.free(cold.ran.reply);
            defer gpa.free(cold.slot);
            const warm = try resumedRun(k, ids, p, saved, c.at, sampling, lo);
            defer gpa.free(warm.ran.reply);
            defer gpa.free(warm.slot);
            const reply = std.mem.eql(u32, cold.ran.reply, warm.ran.reply);
            const fills = lo > 0 and c.at > lo; // the fallback: no drafts, the reply a cold one's
            const same = if (fills) reply and warm.ran.accepted == 0 else std.mem.eql(u8, cold.slot, warm.slot) and cold.ran.accepted == warm.ran.accepted and reply;
            const re = std.meta.eql(warm.rebuilt, c.rebuilt);
            std.debug.print("RESULT kolibri1 drafter {s} ({s}): cold slot {x}, {d} drafts landed; resumed slot {x}, {d} drafts landed, rebuilt from {?d}; equal: {}\n", .{ c.name, if (sampling == null) "greedy" else "seeded", hash(cold.slot), cold.ran.accepted, hash(warm.slot), warm.ran.accepted, warm.rebuilt, same and re });
            if (!same or !re or cold.ran.accepted == 0) bad += 1;
        }
    }
    try check.expect(bad == 0, "kolibri1 drafter resume: {d} checks failed", .{bad});
    check.pass("kolibri1 drafter resume: rebuilt == cold (state, drafts, reply; greedy and seeded); inside the reach fillers, reply == cold", .{});
}
