//! Inkling 2's HIP conv group (zig/kernels/hip/inkling2/conv.hip) under the contract: its convs and every registration.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const K = @import("inkling2_conv_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_conv_ref.zig");
const rewinds = @import("contract_inkling2_conv_rewind.zig");
const routes = @import("contract_inkling2_conv_route.zig");
const bf = @import("bf16_round");

const c = core.contract.spec;
const g = core.contract.gates;

/// The `inkling2_conv` contract entry (contract_families.zig): each kernel at both geometries, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var k = try K.Kernels.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.inkling2_conv)]);
    defer k.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try a.create(Set);
    defer a.destroy(set);
    set.* = .{};
    defer set.deinit();
    try set.init(a, &r, s, &k, profile, &list);
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6376, &t);
    return t;
}

/// A conv registration's sites, as a layer's launches call them.
pub const Kind = enum {
    /// A sliding layer's k and v: static, mode y.
    kv_local,
    /// A global layer's k and v: dynamic, mode y.
    kv_global,
    /// The attention conv, mode t: one site past a block boundary (its p), one at a boundary.
    attention,
    /// The MLP conv, mode p.
    mlp,

    fn sites(kind: Kind) usize {
        return if (kind == .mlp) 1 else 2;
    }

    fn mode(kind: Kind) K.Mode {
        return switch (kind) {
            .kv_local, .kv_global => .y,
            .attention => .t,
            .mlp => .p,
        };
    }

    fn channels(kind: Kind, geo: K.Geometry) usize {
        return switch (kind) {
            .kv_local => geo.kv(false),
            .kv_global => geo.kv(true),
            .attention, .mlp => geo.hidden,
        };
    }
};

const nan_rule = "each output is NaN where the host model's is, every other output and every state and hist word has its bits";

const full_rows = [_]usize{ 1, 3, 16, 64, 2048 };
const smoke_rows = [_]usize{ 1, 16 };
const kinds = std.enums.values(Kind);

fn convShapes(comptime rows: []const usize) [ref.geometries.len][kinds.len][rows.len]c.Shape {
    var out: [ref.geometries.len][kinds.len][rows.len]c.Shape = undefined;
    for (ref.geometries, &out) |geo, *per| for (kinds, per) |kind, *list| for (list, rows) |*x, n| {
        x.* = .{ .rows = n, .n = kind.channels(geo), .k = 4 };
    };
    return out;
}

const conv_full = convShapes(&full_rows);
const conv_smoke = convShapes(&smoke_rows);

fn convLabel(geo: usize, kind: Kind, which: K.Plant) []const u8 {
    const served = [2][4][]const u8{
        .{
            "inkling2_conv hip tf_ink2_conv (Mini's sliding k and v: HIP-CONV-S4, mode y, 1,024 channels)",
            "inkling2_conv hip tf_ink2_conv (Mini's global k and v: HIP-CONV-D4 over 8 heads' taps, mode y, 1,024 channels)",
            "inkling2_conv hip tf_ink2_conv (Mini's attention conv: HIP-CONV-S4, mode t, off and at a boundary, 2,304 channels)",
            "inkling2_conv hip tf_ink2_conv (Mini's MLP conv: HIP-CONV-S4, mode p, 2,304 channels)",
        },
        .{
            "inkling2_conv hip tf_ink2_conv (tiny-inkling2-mini's sliding k and v: HIP-CONV-S4, mode y, 256 channels)",
            "inkling2_conv hip tf_ink2_conv (tiny-inkling2-mini's global k and v: HIP-CONV-D4 over 2 heads' taps, mode y, 256 channels)",
            "inkling2_conv hip tf_ink2_conv (tiny-inkling2-mini's attention conv: HIP-CONV-S4, mode t, off and at a boundary, 256 channels)",
            "inkling2_conv hip tf_ink2_conv (tiny-inkling2-mini's MLP conv: HIP-CONV-S4, mode p, 256 channels)",
        },
    };
    const controls = [2][8][]const u8{
        .{
            "control: inkling2_conv hip conv at Mini's sliding k and v with x added first",
            "control: inkling2_conv hip conv at Mini's global k and v with the taps in reverse order",
            "control: inkling2_conv hip conv at Mini's sliding k and v dividing as x * (1 / sqrt 5)",
            "control: inkling2_conv hip conv at Mini's global k and v with each product rounded before its add",
            "control: inkling2_conv hip conv at Mini's global k and v with each weight rounded to bf16",
            "control: inkling2_conv hip conv at Mini's attention conv adding y unrounded",
            "control: inkling2_conv hip conv at Mini's attention conv adding +0 at a boundary",
            "control: inkling2_conv hip conv at Mini's MLP conv keeping the state one row behind",
        },
        .{
            "control: inkling2_conv hip conv at tiny-inkling2-mini's sliding k and v with x added first",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's global k and v with the taps in reverse order",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's sliding k and v dividing as x * (1 / sqrt 5)",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's global k and v with each product rounded before its add",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's global k and v with each weight rounded to bf16",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's attention conv adding y unrounded",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's attention conv adding +0 at a boundary",
            "control: inkling2_conv hip conv at tiny-inkling2-mini's MLP conv keeping the state one row behind",
        },
    };
    if (which == .served) return served[geo][@backingInt(kind)];
    return controls[geo][@backingInt(which) - 1];
}

/// Where each control's cells sit: S4's in a static site, D4's in a global layer's, HIP-RESID's by mode.
pub fn controlKind(which: K.Plant) Kind {
    return switch (which) {
        .served, .x_first, .recip => .kv_local,
        .reversed, .unfused, .wsum_bf16 => .kv_global,
        .raw_y, .zero_base => .attention,
        .state_late => .mlp,
    };
}

/// A row's chain: four taps and x, the longest chain of roundings in a conv's sum.
fn depth(_: c.Shape) usize {
    return 5;
}

fn ints(v: f32) u32 {
    return @bitCast(v);
}

/// One site's host inputs, the host model's outputs and the device buffers they live in.
const SiteData = struct {
    x: []u16 = &.{},
    state: []f32 = &.{},
    w: []u16 = &.{},
    dyn: []u16 = &.{},
    base: []u16 = &.{},
    resid: []f32 = &.{},
    want_out: []u16 = &.{},
    want_t: []f32 = &.{},
    want_state: []f32 = &.{},
    want_hist: []f32 = &.{},
    dev: K.Site = std.mem.zeroes(K.Site),

    fn free(d: *SiteData, a: std.mem.Allocator) void {
        inline for (.{ "x", "w", "dyn", "base", "want_out" }) |f| a.free(@field(d, f));
        inline for (.{ "state", "resid", "want_t", "want_state", "want_hist" }) |f| a.free(@field(d, f));
        d.* = .{};
    }
};

/// One conv registration: a kind's sites at a geometry, served or a control, with the buffers it owns.
pub const Conv = struct {
    rig: Rig,
    k: *const K.Kernels,
    geo: usize,
    kind: Kind,
    which: K.Plant = .served,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    sites: [K.max_sites]SiteData = .{ .{}, .{} },
    msg: [240]u8 = undefined,

    pub fn deinit(self: *Conv) void {
        for (&self.sites) |*d| d.free(self.rig.a);
        self.rig.deinit();
    }

    fn geometry(self: *const Conv) K.Geometry {
        return ref.geometries[self.geo];
    }

    fn heads(self: *const Conv) usize {
        return if (self.kind == .kv_global) self.geometry().global_heads else 0;
    }

    fn siteCount(self: *const Conv) usize {
        return self.kind.sites();
    }

    fn mode(self: *const Conv) K.Mode {
        return if (self.fill == .stress) .t else self.kind.mode();
    }

    /// The host model's view of site i: no base at a boundary (the attention conv's second site, and gate 4's).
    fn hostSite(self: *const Conv, i: usize) ref.Site {
        const d = &self.sites[i];
        const boundary = self.fill == .stress or i == 1;
        return .{
            .c = self.shape.n,
            .mode = self.mode(),
            .x = d.x,
            .state = d.state,
            .w = d.w,
            .dyn = if (self.kind == .kv_global) d.dyn else null,
            .heads = self.heads(),
            .base = if (self.mode() == .t and !boundary) d.base else null,
            .resid = if (self.mode() == .p) d.resid else null,
        };
    }

    fn recorded(self: *const Conv) bool {
        return self.fill != .stress and self.shape.rows <= K.max_window;
    }

    pub fn kernel(self: *Conv) g.Kernel {
        const served = if (self.profile == .full) &conv_full[self.geo][@backingInt(self.kind)] else &conv_smoke[self.geo][@backingInt(self.kind)];
        const s: c.Spec = .{
            .name = convLabel(self.geo, self.kind, self.which),
            .accum = .f32,
            .depth = depth,
            .ops = 1,
            .out = .f32,
            .store = .bf16,
            .served = served,
            .nan = .{ .stated = nan_rule },
            .tiles = .{ .{ .size = K.block_rows }, .{ .size = K.threads }, .{} },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Conv);

    /// Gate 4 reads every output as f32: a stress call is mode t at a boundary, t and the state per site.
    pub fn count(self: *const Conv) usize {
        return self.siteCount() * (self.shape.rows + 3) * self.shape.n;
    }

    pub fn prepare(self: *Conv, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const geo = self.geometry();
        const top = self.kind.channels(geo);
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.n == 0 or shape.n > top or shape.k != 4) return false;
        if (self.kind == .kv_global and shape.n % geo.global_heads != 0) return false;
        if (fill == .stress and shape.rows != 1) return error.StressTakesOneRow;
        const a = self.rig.a;
        for (&self.sites) |*d| d.free(a);
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (0..self.siteCount()) |i| try self.make(i, r);
        return true;
    }

    fn make(self: *Conv, i: usize, r: std.Random) !void {
        const a = self.rig.a;
        const d = &self.sites[i];
        const rows = self.shape.rows;
        const C = self.shape.n;
        const nh = self.heads();
        d.x = try a.alloc(u16, rows * C);
        d.state = try a.alloc(f32, 3 * C);
        d.w = try a.alloc(u16, 4 * C);
        d.dyn = try a.alloc(u16, if (nh > 0) rows * nh * 4 else 0);
        d.base = try a.alloc(u16, rows * C);
        d.resid = try a.alloc(f32, rows * C);
        for (d.x, 0..) |*v, e| v.* = if (e % 89 == 5) 0x8000 else bf.bits(r.floatNorm(f32) * @as(f32, if (e % 97 == 0) 40 else 2));
        for (d.state) |*v| v.* = bf.value(bf.bits(r.floatNorm(f32) * 2));
        for (d.w) |*v| v.* = bf.bits(r.floatNorm(f32) * 0.5);
        for (d.dyn) |*v| v.* = bf.bits(r.floatNorm(f32) * 0.25);
        for (d.base) |*v| v.* = bf.bits(r.floatNorm(f32) * 2);
        for (d.resid) |*v| v.* = r.floatNorm(f32) * 2;
        if (self.fill == .stress) self.stress(d) else self.cells(d);
        if (self.fill == .nonfinite) plantNonfinite(d, rows, C);
        try self.expect(i);
        try self.upload(i);
    }

    /// Row 0's cells from the state: S4's in channels 0 to 3, D4's in head 0's and head 1's first channels.
    fn cells(self: *Conv, d: *SiteData) void {
        const C = self.shape.n;
        const put = struct {
            fn at(dd: *SiteData, cc: usize, ch: usize, cell: ref.Cell, dynamic: bool) void {
                for (0..3) |k| dd.state[k * cc + ch] = cell.h[k];
                for (0..4) |k| dd.w[if (dynamic) k * cc + ch else ch * 4 + k] = bf.bits(cell.w[k]);
                dd.x[ch] = bf.bits(cell.x);
                dd.base[ch] = 0;
                dd.resid[ch] = 0;
            }
        }.at;
        if (self.kind == .kv_global) {
            const nh = self.heads();
            const per = C / nh;
            put(d, C, 0, ref.d4_cells[0], true);
            for (0..4) |k| d.dyn[k] = bf.bits(ref.d4_cells[0].taps[k]);
            if (nh < 2 or per < 2) return;
            @memset(d.dyn[4..8], 0);
            put(d, C, per, ref.d4_cells[1], true);
            put(d, C, per + 1, ref.d4_cells[2], true);
            return;
        }
        for (ref.s4_cells, 0..) |cell, ch| if (ch < C) put(d, C, ch, cell, false);
        d.resid[0] = ref.p_cell_t; // mode p's cell rides on the chain cell's y
    }

    /// Gate 4's row in every channel: the stress cell, the dynamic taps 0.
    fn stress(self: *Conv, d: *SiteData) void {
        const C = self.shape.n;
        const dynamic = self.kind == .kv_global;
        const cell = if (dynamic) ref.stress_d4 else ref.stress_s4;
        for (0..C) |ch| {
            for (0..3) |k| d.state[k * C + ch] = cell.h[k];
            for (0..4) |k| d.w[if (dynamic) k * C + ch else ch * 4 + k] = bf.bits(cell.w[k]);
            d.x[ch] = bf.bits(cell.x);
        }
        @memset(d.dyn, 0);
    }

    fn plantNonfinite(d: *SiteData, rows: usize, C: usize) void {
        const nan = bf.bits(std.math.nan(f32));
        if (C > 6) d.state[6] = std.math.nan(f32); // channel 6's oldest input
        if (rows >= 4 and C > 9) {
            d.x[1 * C + 5] = nan;
            d.x[2 * C + 7] = bf.bits(std.math.inf(f32));
            d.x[3 * C + 9] = bf.bits(-std.math.inf(f32));
            d.base[3 * C + 2] = nan;
            d.resid[2 * C + 3] = std.math.inf(f32);
        }
    }

    fn expect(self: *Conv, i: usize) !void {
        const a = self.rig.a;
        const d = &self.sites[i];
        const n = self.shape.rows * self.shape.n;
        d.want_out = try a.alloc(u16, n);
        d.want_t = try a.alloc(f32, n);
        d.want_state = try a.alloc(f32, 3 * self.shape.n);
        d.want_hist = try a.alloc(f32, if (self.recorded()) n else 0);
        ref.conv(.served, self.hostSite(i), self.shape.rows, .{ .out = d.want_out, .t = d.want_t, .state = d.want_state, .hist = if (self.recorded()) d.want_hist else null });
    }

    /// Inputs first, then each site's outputs in order: out or t, the state, the hist.
    fn upload(self: *Conv, i: usize) !void {
        const d = &self.sites[i];
        const h = self.hostSite(i);
        const n = self.shape.rows * self.shape.n;
        var s: K.Site = .{ .x = try self.rig.input(std.mem.sliceAsBytes(d.x)), .state = 0, .w = try self.rig.input(std.mem.sliceAsBytes(d.w)), .c = @intCast(self.shape.n), .mode = @backingInt(h.mode) };
        if (h.dyn != null) {
            s.dyn = try self.rig.input(std.mem.sliceAsBytes(d.dyn));
            s.heads = @intCast(h.heads);
        }
        if (h.base != null) s.base = try self.rig.input(std.mem.sliceAsBytes(d.base));
        switch (h.mode) {
            .y => s.out = try self.rig.output(2 * n),
            .t => s.resid = try self.rig.output(4 * n),
            .p => {
                s.resid = try self.rig.input(std.mem.sliceAsBytes(d.resid));
                s.out = try self.rig.output(2 * n);
            },
        }
        s.state = try self.rig.output(4 * 3 * self.shape.n);
        if (self.recorded()) s.hist = try self.rig.output(4 * n);
        d.dev = s;
    }

    pub fn run(self: *Conv) !void {
        var sites: [K.max_sites]K.Site = undefined;
        for (0..self.siteCount()) |i| {
            const d = &self.sites[i];
            try self.rig.put(d.dev.state, std.mem.sliceAsBytes(d.state)); // the state is updated in place
            sites[i] = d.dev;
        }
        try K.convAs(self.k, self.rig.s, self.which, sites[0..self.siteCount()], @intCast(self.shape.rows));
        try self.rig.s.synchronize();
    }

    /// Gate 4's want: each site's t, then its state, as f64.
    pub fn reference(self: *Conv, out: []f64, mag: []f64) !void {
        var at: usize = 0;
        for (self.sites[0..self.siteCount()]) |*d| {
            for (d.want_t) |v| {
                out[at] = v;
                at += 1;
            }
            for (d.want_state) |v| {
                out[at] = v;
                at += 1;
            }
        }
        for (out, mag) |o, *m| m.* = @abs(o);
    }

    /// Gate 4: each t with its taps' products exact in float64, the adds in `acc` and `order`; the state copied.
    pub fn simulate(self: *Conv, acc: c.Accum, order: g.Order, out: []f64) !void {
        var at: usize = 0;
        var terms: [5]f64 = undefined;
        for (0..self.siteCount()) |i| {
            const h = self.hostSite(i);
            const C = self.shape.n;
            for (0..C) |ch| {
                const st = [3]f32{ h.state[ch], h.state[C + ch], h.state[2 * C + ch] };
                const x = bf.value(h.x[ch]);
                out[at + ch] = ref.simulate(acc, order, ref.taps(.served, h, ch, 0, st, x), x, &terms);
            }
            at += C;
            for (self.sites[i].want_state) |v| {
                out[at] = v;
                at += 1;
            }
        }
    }

    /// Every output's bits against the host model's, NaN as a class for t; the state and hist word for word.
    pub fn check(self: *Conv, at: g.Gate) !?[]const u8 {
        var nans: usize = 0;
        var outs: usize = 0;
        for (0..self.siteCount()) |i| {
            const d = &self.sites[i];
            const h = self.hostSite(i);
            const n = self.shape.rows * self.shape.n;
            if (h.mode != .t) {
                const got = try self.rig.bytes(d.dev.out, 2 * n);
                for (d.want_out, 0..) |w, e| {
                    const v = std.mem.readInt(u16, got[2 * e ..][0..2], .little);
                    if (v != w) return self.say("out", i, e, v, w);
                    nans += @intFromBool(std.math.isNan(bf.value(w)));
                }
            } else {
                const got = try self.rig.bytes(d.dev.resid, 4 * n);
                for (d.want_t, 0..) |w, e| {
                    const v: f32 = @bitCast(std.mem.readInt(u32, got[4 * e ..][0..4], .little));
                    if (!same32(v, w)) return self.say("t", i, e, ints(v), ints(w));
                    nans += @intFromBool(std.math.isNan(w));
                }
            }
            outs += n;
            if (try self.words("state", i, d.dev.state, d.want_state)) |why| return why;
            if (self.recorded()) if (try self.words("hist", i, d.dev.hist, d.want_hist)) |why| return why;
        }
        if (at == .nonfinite and (nans == 0 or nans == outs)) return "the planted values give no mix of NaN and finite outputs: no proof";
        return null;
    }

    fn words(self: *Conv, what: []const u8, i: usize, ptr: u64, want: []const f32) !?[]const u8 {
        const got = try self.rig.bytes(ptr, 4 * want.len);
        for (want, 0..) |w, e| {
            const v = std.mem.readInt(u32, got[4 * e ..][0..4], .little);
            if (v != ints(w)) return self.say(what, i, e, v, ints(w));
        }
        return null;
    }

    fn say(self: *Conv, what: []const u8, site: usize, e: usize, got: anytype, want: @TypeOf(got)) []const u8 {
        const fmt = "at {d} rows, site {d}'s {s} [{d}][{d}] is 0x{x} where HIP-CONV-S4/D4 and HIP-RESID give 0x{x}";
        return std.fmt.bufPrint(&self.msg, fmt, .{ self.shape.rows, site, what, e / self.shape.n, e % self.shape.n, got, want }) catch "an output differs";
    }
};

fn same32(x: f32, y: f32) bool {
    return (std.math.isNan(x) and std.math.isNan(y)) or ints(x) == ints(y);
}

/// Every registration, each with its own buffers: the served kernels first, then the controls.
pub const Set = struct {
    convs: [ref.geometries.len][kinds.len]Conv = undefined,
    conv_controls: [ref.geometries.len][8]Conv = undefined,
    rewinds: [ref.geometries.len]rewinds.Rewind = undefined,
    rewind_controls: [ref.geometries.len]rewinds.Rewind = undefined,
    route: routes.Set = .{},
    made: bool = false,

    pub fn init(set: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, k: *const K.Kernels, profile: Profile, list: *std.ArrayList(g.Kernel)) !void {
        const rig: Rig = .{ .a = a, .r = r, .s = s };
        for (&set.convs, 0..) |*row, gi| for (row, kinds) |*x, kind| {
            x.* = .{ .rig = rig, .k = k, .geo = gi, .kind = kind, .profile = profile };
        };
        for (&set.conv_controls, 0..) |*row, gi| for (row, 1..) |*x, p| {
            const which: K.Plant = @fromBackingInt(@intCast(p));
            x.* = .{ .rig = rig, .k = k, .geo = gi, .kind = controlKind(which), .which = which, .profile = profile };
        };
        for (&set.rewinds, &set.rewind_controls, 0..) |*x, *y, gi| {
            x.* = .{ .rig = rig, .k = k, .geo = gi, .profile = profile };
            y.* = .{ .rig = rig, .k = k, .geo = gi, .which = .late, .profile = profile };
        }
        set.route.make(rig, k, profile);
        set.made = true;
        for (&set.convs) |*row| for (row) |*x| try list.append(a, x.kernel());
        for (&set.rewinds) |*x| try list.append(a, x.kernel());
        try set.route.served(a, list);
        for (&set.conv_controls) |*row| for (row) |*x| try list.append(a, x.kernel());
        for (&set.rewind_controls) |*x| try list.append(a, x.kernel());
        try set.route.controls(a, list);
    }

    pub fn deinit(set: *Set) void {
        if (!set.made) return;
        for (&set.convs) |*row| for (row) |*x| x.deinit();
        for (&set.conv_controls) |*row| for (row) |*x| x.deinit();
        for (&set.rewinds) |*x| x.deinit();
        for (&set.rewind_controls) |*x| x.deinit();
        set.route.deinit();
        set.made = false;
    }
};

test {
    _ = @import("contract_inkling2_conv_ref.zig");
}
