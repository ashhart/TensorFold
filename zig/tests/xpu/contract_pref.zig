//! XPU_ATTN_PREF decode attention as one opt-in operator: attn_pref (attn_pref8), attn_tail and attn_merge2, controls.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.spec;
const g = core.gates;
const ref = core.xpu_ref.attention;
const pref = core.xpu_ref.prefix;

/// The registration, or a control: the round's last prefix chunk not launched, or attn_tail without its prefix base.
pub const Plant = enum { none, drop_chunk, tail_from_zero };

/// Q rows, a bf16 or int8 K/V cache and a tree table to bf16 attention rows over the prefix and tail; no input written.
pub const Pref = struct {
    rig: rig_.Rig,
    chunks: xpu.Kernel,
    tail: xpu.Kernel,
    merge: xpu.Kernel,
    cache: pref.Cache,
    plant: Plant,
    arena: std.heap.ArenaAllocator,
    f: ref.Fixture = undefined,
    p: pref.Plan = undefined,
    cap: usize = 0, // int8: the cache rows, where the scales start
    npc: usize = 0, // the prefix partials' stride in chunks
    q: ?*anyopaque = null,
    kc: ?*anyopaque = null,
    vc: ?*anyopaque = null,
    tree: ?*anyopaque = null,
    pm: ?*anyopaque = null,
    pl: ?*anyopaque = null,
    po: ?*anyopaque = null,
    pmp: ?*anyopaque = null,
    plp: ?*anyopaque = null,
    pop: ?*anyopaque = null,
    out: ?*anyopaque = null,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, cache: pref.Cache, plant: Plant) !Pref {
        var chunks = try dev.kernelFor(.decode, if (cache == .bf16) "attn_pref" else "attn_pref8", a);
        errdefer chunks.deinit();
        var tail = try dev.kernelFor(.decode, "attn_tail", a);
        errdefer tail.deinit();
        const merge = try dev.kernelFor(.decode, "attn_merge2", a);
        return .{ .rig = .{ .a = a, .dev = dev }, .chunks = chunks, .tail = tail, .merge = merge, .cache = cache, .plant = plant, .arena = .init(a) };
    }

    pub fn deinit(self: *Pref) void {
        self.merge.deinit();
        self.tail.deinit();
        self.chunks.deinit();
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Pref) g.Kernel {
        var s = pref.spec(self.cache);
        switch (self.plant) {
            .none => {},
            .drop_chunk => s.name = "control: xpu prefix attention dropping its last chunk",
            .tail_from_zero => s.name = "control: xpu attn_tail from key 0, without its prefix base",
        }
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.plant == .none) null else .shapes };
    }

    const vt = g.hooks(Pref);

    pub fn prepare(self: *Pref, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!pref.valid(shape)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const ar = self.arena.allocator();
        self.f = try ref.Fixture.init(ar, shape);
        self.f.fill(fill, seed);
        self.p = pref.plan(shape.k - 1, pref.chunk, self.plant == .drop_chunk, self.plant == .tail_from_zero);
        self.npc = self.p.nch + 1;
        self.cap = 0;
        if (self.cache == .int8) {
            const q8 = try pref.int8Cache(ar, &self.f, fill, seed);
            self.cap = q8.cap;
            self.kc = try self.rig.input(q8.kc);
            self.vc = try self.rig.input(q8.vc);
        } else {
            self.kc = try self.rig.input(std.mem.sliceAsBytes(self.f.k));
            self.vc = try self.rig.input(std.mem.sliceAsBytes(self.f.v));
        }
        self.q = try self.rig.input(std.mem.sliceAsBytes(self.f.q));
        self.tree = try self.rig.input(std.mem.sliceAsBytes(self.f.tree));
        const heads = shape.rows * ref.q_heads;
        self.pm = try self.rig.scratch(heads * self.p.nst * 4);
        self.pl = try self.rig.scratch(heads * self.p.nst * 4);
        self.po = try self.rig.scratch(heads * self.p.nst * ref.head_dim * 4);
        self.pmp = try self.rig.scratch(heads * self.npc * 4);
        self.plp = try self.rig.scratch(heads * self.npc * 4);
        self.pop = try self.rig.scratch(heads * self.npc * ref.head_dim * 4);
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    /// forward.zig's three launches for one stream (MT and POS null), with the plan's chunks, slices and tail base.
    pub fn run(self: *Pref) !void {
        const t: u32 = @intCast(self.f.shape.rows);
        const nil: ?*anyopaque = null;
        const p0: i32 = @intCast(self.f.shape.k - 1);
        const npc: i32 = @intCast(self.npc);
        const ch: i32 = @intCast(self.p.ch);
        const nst: u32 = @intCast(self.p.nst);
        const scale: f32 = @floatCast(ref.scale);
        const pg: [3]u32 = .{ (t * 6 + 7) / 8, ref.kv_heads, @intCast(self.p.nch) };
        if (self.cache == .int8)
            try self.rig.launch(self.chunks, pg, .{ self.q, self.kc, self.vc, self.pmp, self.plp, self.pop, @as(i32, @intCast(t)), npc, ch, scale, nil, nil, @as(i32, @intCast(self.cap)) })
        else
            try self.rig.launch(self.chunks, pg, .{ self.q, self.kc, self.vc, self.pmp, self.plp, self.pop, @as(i32, @intCast(t)), npc, ch, scale, nil, nil });
        try self.rig.launch(self.tail, .{ t, ref.kv_heads, nst }, .{
            self.q,                       self.kc,                             self.vc, self.pm, self.pl, self.po, p0, @as(i32, @intCast(nst)), scale, self.tree, nil, nil,
            @as(i32, @intCast(self.cap)), @as(i32, @intCast(self.p.tail_pre)),
        });
        try self.rig.launch(self.merge, .{ ref.q_heads, t, 1 }, .{
            self.pmp, self.plp, self.pop, self.pm, self.pl, self.po, self.out, p0, npc, ch, @as(i32, @intCast(nst)), self.tree, nil,
        });
    }

    pub fn count(self: *Pref) usize {
        return self.f.shape.rows * ref.width;
    }

    pub fn reference(self: *Pref, want: []f64, mag: []f64) !void {
        try self.f.reference(want, mag);
    }

    pub fn simulate(self: *Pref, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.f.simulate(acc, order, out);
    }
};
