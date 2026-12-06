//! Inkling 2's HIP conv rewind (tf_ink2_conv_rewind in zig/kernels/hip/inkling2/conv.hip) under the contract.
const std = @import("std");
const core = @import("core");
const K = @import("inkling2_conv_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_conv_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

fn ints(v: f32) u32 {
    return @bitCast(v);
}

const rewind_full = [_]c.Shape{ .{ .rows = 0, .n = 0, .k = 0 }, .{ .rows = 1, .n = 0, .k = 0 }, .{ .rows = 2, .n = 0, .k = 0 }, .{ .rows = 3, .n = 0, .k = 0 }, .{ .rows = 15, .n = 0, .k = 0 }, .{ .rows = 16, .n = 0, .k = 0 } };
const rewind_smoke = [_]c.Shape{ .{ .rows = 0, .n = 0, .k = 0 }, .{ .rows = 3, .n = 0, .k = 0 }, .{ .rows = 16, .n = 0, .k = 0 } };

fn rewindShapes(comptime list: []const c.Shape) [ref.geometries.len][list.len]c.Shape {
    var out: [ref.geometries.len][list.len]c.Shape = undefined;
    for (ref.geometries, &out) |geo, *x| for (x, list) |*s, l| {
        s.* = l;
        s.n = geo.visits * 4;
    };
    return out;
}

const rewind_full_at = rewindShapes(&rewind_full);
const rewind_smoke_at = rewindShapes(&rewind_smoke);

fn none(_: c.Shape) usize {
    return 0;
}

const rewind_rule = "every state word is the backup's or a kept hist row's word, its bits kept";

/// One rewind registration: a slot's every visit's four sites, kept rows 0 to 16, as the engine lays them.
pub const Rewind = struct {
    rig: Rig,
    k: *const K.Kernels,
    geo: usize,
    which: K.RewindPlant = .served,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    widths: []usize = &.{},
    backup: []f32 = &.{},
    hist: []f32 = &.{},
    want: []f32 = &.{},
    dev: struct { state: u64 = 0, sites: u64 = 0, backup: u64 = 0, hist: u64 = 0 } = .{},
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Rewind) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Rewind) void {
        const a = self.rig.a;
        a.free(self.widths);
        a.free(self.backup);
        a.free(self.hist);
        a.free(self.want);
        self.widths = &.{};
        self.backup = &.{};
        self.hist = &.{};
        self.want = &.{};
    }

    pub fn kernel(self: *Rewind) g.Kernel {
        const label = if (self.which == .served) [2][]const u8{
            "inkling2_conv hip tf_ink2_conv_rewind (Mini's slot: 48 visits' 192 sites keep 0 to 16 rows)",
            "inkling2_conv hip tf_ink2_conv_rewind (tiny-inkling2-mini's slot: 30 visits' 120 sites keep 0 to 16 rows)",
        } else [2][]const u8{
            "control: inkling2_conv hip rewind at Mini reading the rows one past the kept ones",
            "control: inkling2_conv hip rewind at tiny-inkling2-mini reading the rows one past the kept ones",
        };
        const s: c.Spec = .{
            .name = label[self.geo],
            .accum = .none,
            .depth = none,
            .out = .f32,
            .served = if (self.profile == .full) &rewind_full_at[self.geo] else &rewind_smoke_at[self.geo],
            .nan = .{ .stated = rewind_rule },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Rewind);

    /// Hist rows a site holds: the window and one more, so the late control reads inside the allocation.
    const hist_rows = K.max_window + 1;

    pub fn count(self: *const Rewind) usize {
        return self.want.len;
    }

    pub fn prepare(self: *Rewind, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        const geo = ref.geometries[self.geo];
        if (shape.rows > K.max_window or shape.n != geo.visits * 4) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        self.widths = try a.alloc(usize, shape.n);
        var states: usize = 0;
        for (self.widths, 0..) |*w, i| {
            w.* = if (i % 4 < 2) geo.kv(false) else geo.hidden;
            states += 3 * w.*;
        }
        self.backup = try a.alloc(f32, states);
        self.hist = try a.alloc(f32, states / 3 * hist_rows);
        self.want = try a.alloc(f32, states);
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (self.backup) |*v| v.* = @bitCast(r.int(u32)); // any word, NaNs with payloads included: a copy keeps bits
        for (self.hist) |*v| v.* = @bitCast(r.int(u32));
        const table = try a.alloc(K.RewindSite, shape.n);
        defer a.free(table);
        self.dev.backup = try self.rig.input(std.mem.sliceAsBytes(self.backup));
        self.dev.hist = try self.rig.input(std.mem.sliceAsBytes(self.hist));
        self.dev.state = try self.rig.output(4 * states);
        var at: usize = 0;
        for (self.widths, table) |w, *e| {
            const hb = at / 3 * hist_rows;
            ref.rewind(.served, w, self.backup[at..][0 .. 3 * w], self.hist[hb..][0 .. hist_rows * w], shape.rows, self.want[at..][0 .. 3 * w]);
            e.* = .{ .state = self.dev.state + 4 * at, .hist = @intCast(4 * hb), .backup = @intCast(4 * at), .c = @intCast(w) };
            at += 3 * w;
        }
        self.dev.sites = try self.rig.input(std.mem.sliceAsBytes(table));
        return true;
    }

    pub fn run(self: *Rewind) !void {
        const geo = ref.geometries[self.geo];
        const call: K.Rewind = .{ .sites = self.dev.sites, .n_sites = @intCast(self.shape.n), .widest = @max(geo.hidden, geo.kv(false)), .backup = self.dev.backup, .hist = self.dev.hist, .kept = @intCast(self.shape.rows) };
        try K.rewindAs(self.k, self.rig.s, self.which, call);
        try self.rig.s.synchronize();
    }

    pub fn reference(_: *Rewind, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Every state word against the host model's copy, bit for bit.
    pub fn check(self: *Rewind, _: g.Gate) !?[]const u8 {
        const got = try self.rig.bytes(self.dev.state, 4 * self.want.len);
        for (self.want, 0..) |w, e| {
            const v = std.mem.readInt(u32, got[4 * e ..][0..4], .little);
            if (v != ints(w)) {
                const fmt = "keeping {d} rows, state word {d} is 0x{x:0>8} where the kept rows give 0x{x:0>8}";
                return std.fmt.bufPrint(&self.msg, fmt, .{ self.shape.rows, e, v, ints(w) }) catch "a state word differs";
            }
        }
        return null;
    }
};
