//! Muse Glimmer's lossless BF16 gfx12 attention under the contract: prefill, decode, verify, merge/merge128, kv_write.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const controls = @import("hip_controls");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_mg_attn_ref.zig");
const qk_ext = @import("contract_mg_attn_qk.zig");
const witness_ext = @import("contract_mg_attn_witness.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mg = hip.mg_attention;

pub const Path = enum { prefill, decode, verify };
/// The launch of a path a planted control takes the place of: the attention kernel or the merge.
pub const Slot = enum { attend, merge };
pub const Plant = struct { symbol: [:0]const u8, slot: Slot, gate: g.Gate };
pub const Case = struct { name: []const u8, path: Path, window: u32, gated: bool, fast_merge: bool = false, plant: ?Plant = null };

/// Each BF16 path at full and 2,048-key windows, then the controls: each turns on one Exact fault.
pub const cases = [_]Case{
    .{ .name = "hip mg_attn prefill (full)", .path = .prefill, .window = 0, .gated = false },
    .{ .name = "hip mg_attn prefill (full, gate)", .path = .prefill, .window = 0, .gated = true },
    .{ .name = "hip mg_attn prefill (window 2048)", .path = .prefill, .window = 2048, .gated = false },
    .{ .name = "hip mg_attn prefill (window 2048, gate)", .path = .prefill, .window = 2048, .gated = true },
    .{ .name = "hip mg_attn decode then merge (full, gate)", .path = .decode, .window = 0, .gated = true },
    .{ .name = "hip mg_attn decode then merge (window 2048)", .path = .decode, .window = 2048, .gated = false },
    .{ .name = "hip mg_attn decode then merge128 (full, gate)", .path = .decode, .window = 0, .gated = true, .fast_merge = true },
    .{ .name = "hip mg_attn verify then merge (full, gate)", .path = .verify, .window = 0, .gated = true },
    .{ .name = "hip mg_attn verify then merge (window 2048)", .path = .verify, .window = 2048, .gated = false },
    .{ .name = "control: mg_attn prefill keeps masked keys' V", .path = .prefill, .window = 2048, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_prefill_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn prefill drops each row's last tile", .path = .prefill, .window = 0, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_prefill_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn decode keeps masked keys' V", .path = .decode, .window = 2048, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_decode_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn decode drops each row's last tile", .path = .decode, .window = 0, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_decode_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn verify keeps masked keys' V", .path = .verify, .window = 0, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_verify_keep_masked_v", .slot = .attend, .gate = .nonfinite } },
    .{ .name = "control: mg_attn verify drops each row's last tile", .path = .verify, .window = 2048, .gated = false, .plant = .{ .symbol = "tf_ctl_mg_verify_drop_last_tile", .slot = .attend, .gate = .shapes } },
    .{ .name = "control: mg_attn merge drops each row's last chunk", .path = .decode, .window = 0, .gated = true, .plant = .{ .symbol = "tf_ctl_mg_merge_drop_last", .slot = .merge, .gate = .shapes } },
};

/// Prompt chunks (rows from position k, n the query heads): from 0, after several pages, and across the window.
const prefill_full = [_]c.Shape{
    .{ .rows = 64, .n = 32, .k = 0 },
    .{ .rows = 320, .n = 32, .k = 0 },
    .{ .rows = 512, .n = 32, .k = 0 },
    .{ .rows = 200, .n = 32, .k = 320 },
    .{ .rows = 300, .n = 32, .k = 1000 },
    .{ .rows = 512, .n = 32, .k = 1536 },
};
const prefill_window = [_]c.Shape{
    .{ .rows = 64, .n = 32, .k = 2300 },
    .{ .rows = 512, .n = 32, .k = 0 },
    .{ .rows = 256, .n = 32, .k = 1900 },
    .{ .rows = 512, .n = 32, .k = 3000 },
};
/// Decode and draft rows: rows in all, n consecutive rows a sequence, sequence s's last at k - 37 s.
const decode_full = [_]c.Shape{
    .{ .rows = 16, .n = 16, .k = 2100 },
    .{ .rows = 1, .n = 1, .k = 3000 },
    .{ .rows = 4, .n = 4, .k = 777 },
    .{ .rows = 5, .n = 1, .k = 1500 },
    .{ .rows = 128, .n = 16, .k = 1300 },
    .{ .rows = 13, .n = 13, .k = 65545 },
};
const decode_window = [_]c.Shape{
    .{ .rows = 16, .n = 16, .k = 2100 },
    .{ .rows = 1, .n = 1, .k = 3000 },
    .{ .rows = 6, .n = 6, .k = 400 },
    .{ .rows = 5, .n = 1, .k = 1500 },
    .{ .rows = 128, .n = 16, .k = 5000 },
    .{ .rows = 7, .n = 7, .k = 200000 },
};

fn served(p: Path, window: u32) []const c.Shape {
    if (p == .prefill) return if (window == 0) &prefill_full else &prefill_window;
    return if (window == 0) &decode_full else &decode_window;
}

/// The default allowance's depth; `bounds` derives each output's own.
fn depth(s: c.Shape) usize {
    return 32 + 5 * ((s.k + s.rows) / mg.page + 2);
}

pub fn spec(case: Case) c.Spec {
    return .{
        .name = case.name,
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .out = .bf16,
        .replaces = if (case.path == .verify) "tf_mg_attn_decode_bf16 then tf_mg_attn_merge" else null,
        .served = served(case.path, case.window),
    };
}

/// One case's rows over their BF16 pages; prefill writes out itself, decode and verify through workspace and merge.
pub const Attn = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    case: Case,
    planted: ?hip.Function = null,
    arena: std.heap.ArenaAllocator,
    f: ref.Fixture = undefined,
    allow: []f64 = &.{},
    pool: mg.Pool = undefined,
    chunk: mg.Chunk = undefined,
    rows: mg.Rows = undefined,
    to: mg.Merge = undefined,
    groups: u64 = 0,
    group_count: u32 = 0,
    supers: u32 = 0,
    max_group: u32 = mg.group_rows,
    base: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, case: Case) Attn {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .case = case, .arena = .init(a) };
    }

    pub fn deinit(self: *Attn) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Attn) g.Kernel {
        return .{ .spec = spec(self.case), .ctx = self, .vt = &vt, .control = if (self.case.plant) |p| p.gate else null };
    }

    const vt = g.hooks(Attn);

    fn input(self: *Attn, data: anytype) !u64 {
        return self.rig.input(std.mem.sliceAsBytes(data));
    }

    pub fn prepare(self: *Attn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const p = self.case.path;
        if (shape.rows == 0 or shape.rows > 65535) return false;
        if (p == .prefill and shape.n != mg.heads) return false;
        if (p != .prefill and (shape.n == 0 or shape.n > mg.group_rows or shape.k + 1 < 37 * ((shape.rows - 1) / shape.n) + shape.n)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const meta = if (p == .prefill) try ref.prefillRows(a, shape.rows, shape.k) else try ref.decodeRows(a, shape.rows, shape.n, shape.k);
        self.f = try ref.build(a, meta, self.case.window, self.case.gated, fill, seed);
        const f = &self.f;
        self.allow = try a.alloc(f64, self.count());
        self.pool = .{ .k = try self.input(f.kpool), .v = try self.input(f.vpool), .count = f.count, .wrap = f.wrap };
        const q = try self.input(f.q);
        const gate = if (f.gate.len > 0) try self.input(f.gate) else 0;
        const tables = try self.input(f.tables);
        const out_bytes = meta.len * mg.q_width * 2;
        const out = try self.rig.output(out_bytes);
        self.to = .{ .gate = gate, .out = out };
        if (p == .prefill) {
            self.chunk = .{ .q = q, .gate = gate, .out = out, .table = tables, .rows = @intCast(meta.len), .p0 = @intCast(shape.k), .window = self.case.window };
            return true;
        }
        const chunks = mg.maxChunks(meta, self.case.window);
        self.rows = .{
            .q = q,
            .meta = try self.input(meta),
            .tables = tables,
            .table_ld = f.table_ld,
            .rows = @intCast(meta.len),
            .window = self.case.window,
            .max_chunks = chunks,
            .part_o = try self.rig.scratch(mg.partOBytes(meta.len, chunks)),
            .part_ml = try self.rig.scratch(mg.partMlBytes(meta.len, chunks)),
        };
        if (p == .verify) {
            const groups = try a.alloc(mg.Group, meta.len);
            self.group_count = @intCast(try mg.buildGroups(meta, groups));
            self.groups = try self.input(groups[0..self.group_count]);
            self.supers = mg.verifySupersForGroups(meta, groups[0..self.group_count], self.case.window);
            self.max_group = mg.maxGroupRows(groups[0..self.group_count]);
            self.base = try self.rig.scratch(out_bytes);
        }
        return true;
    }

    fn pick(self: *const Attn, slot: Slot, served_fn: hip.Function) hip.Function {
        const p = self.case.plant orelse return served_fn;
        return if (p.slot == slot) self.planted.? else served_fn;
    }

    pub fn run(self: *Attn) !void {
        const k = self.l.mg_attention;
        const st = self.rig.s.handle;
        switch (self.case.path) {
            .prefill => try mg.prefillWith(self.l, self.pick(.attend, k.prefill), self.pool, self.chunk, ref.scale, st),
            .decode => try mg.decodeWith(self.l, self.pick(.attend, k.decode), self.pool, self.rows, ref.scale, st),
            .verify => if (self.case.plant != null)
                try mg.verifyWith(self.l, self.pick(.attend, k.verify), self.pool, self.rows, self.groups, self.group_count, self.supers, ref.scale, st)
            else
                try mg.verifyFor(self.l, self.pool, self.rows, self.groups, self.group_count, self.supers, self.max_group, ref.scale, st),
        }
        if (self.case.path != .prefill) {
            if (self.case.fast_merge)
                try mg.mergeFast(self.l, self.rows, self.to, st)
            else
                try mg.mergeWith(self.l, self.pick(.merge, k.merge), self.rows, self.to, st);
        }
        try self.rig.s.synchronize();
    }

    /// Verify's baseline: the served decode and merge on the same inputs, into their own output.
    pub fn replaced(self: *Attn) ![]const u8 {
        const k = self.l.mg_attention;
        const st = self.rig.s.handle;
        var to = self.to;
        to.out = self.base;
        try mg.decodeWith(self.l, k.decode, self.pool, self.rows, ref.scale, st);
        try mg.mergeWith(self.l, k.merge, self.rows, to, st);
        return self.rig.bytes(self.base, self.count() * 2);
    }

    pub fn count(self: *Attn) usize {
        return self.f.meta.len * mg.q_width;
    }

    pub fn reference(self: *Attn, want: []f64, mag: []f64) !void {
        try ref.reference(self.rig.a, &self.f, want, mag, self.allow);
    }

    /// Each output's derived allowance (bf16 P, fp32 scores and sums, the gate); exact sums on stress inputs.
    pub fn bounds(self: *Attn, want: []const f64, _: []const f64, allow: []f64) !void {
        if (self.f.fill == .stress) {
            for (want, allow) |w, *x| x.* = c.boundExact(spec(self.case), w);
        } else @memcpy(allow, self.allow);
    }

    pub fn simulate(self: *Attn, acc: c.Accum, order: g.Order, out: []f64) !void {
        try ref.simulate(self.rig.a, &self.f, acc, order, out);
    }
};

fn none(_: c.Shape) usize {
    return 0;
}

pub fn kvSpec(planted: bool) c.Spec {
    return .{
        .name = if (planted) "control: mg_kv_write stores V key-major" else "hip mg_kv_write_bf16",
        .accum = .none,
        .depth = none,
        .out = .bf16,
        .nan = .{ .stated = "copies each value's bits, NaN and infinities included, and nothing else" },
        .served = &.{ .{ .rows = 1, .n = 1, .k = 3000 }, .{ .rows = 16, .n = 16, .k = 100 }, .{ .rows = 128, .n = 16, .k = 700 }, .{ .rows = 16, .n = 16, .k = 5000 } },
    };
}

/// Rows of K and V [rows][256] bf16 into poisoned pools at their slots (fragment order); nothing else.
pub const KvWrite = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    planted: ?hip.Function = null,
    arena: std.heap.ArenaAllocator,
    want: []u8 = &.{},
    pool: mg.Pool = undefined,
    w: mg.Write = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher) KvWrite {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .arena = .init(a) };
    }

    pub fn deinit(self: *KvWrite) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *KvWrite) g.Kernel {
        const planted = self.planted != null;
        return .{ .spec = kvSpec(planted), .ctx = self, .vt = &kv_vt, .control = if (planted) .shapes else null };
    }

    const kv_vt = g.hooks(KvWrite);

    pub fn prepare(self: *KvWrite, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > mg.group_rows or shape.k + 1 < 37 * ((shape.rows - 1) / shape.n) + shape.n) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        const meta = try ref.decodeRows(a, shape.rows, shape.n, shape.k);
        const f = try ref.build(a, meta, if (shape.k >= 4096) 2048 else 0, false, .random, seed);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6b76);
        const rng = prng.random();
        const n = meta.len * mg.kv_width;
        const k = try a.alloc(u16, n);
        const v = try a.alloc(u16, n);
        for (k, v) |*x, *y| {
            x.* = c.toBf16(@floatCast(rng.floatNorm(f64)));
            y.* = c.toBf16(@floatCast(rng.floatNorm(f64)));
        }
        if (fill == .nonfinite) for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }, 0..) |bad, i| {
            k[(i * 37) % n] = bad;
            v[(i * 53 + 1) % n] = bad;
        };
        const elems = @as(usize, f.count) * mg.kv_heads * mg.page_elems;
        self.w = .{
            .k = try self.rig.input(std.mem.sliceAsBytes(k)),
            .v = try self.rig.input(std.mem.sliceAsBytes(v)),
            .meta = try self.rig.input(std.mem.sliceAsBytes(meta)),
            .tables = try self.rig.input(std.mem.sliceAsBytes(f.tables)),
            .table_ld = f.table_ld,
            .rows = @intCast(meta.len),
        };
        const want = try a.alloc(u16, 2 * elems);
        @memset(want, 0xffff);
        for (meta, 0..) |m, r| {
            const p: usize = @intCast(m.pos);
            const pg = f.pageOf(@intCast(m.seq), p);
            for (0..mg.kv_heads) |h| for (0..mg.d) |e| {
                const base = (h * f.count + pg) * mg.page_elems;
                want[base + mg.kAt(p % mg.page, e)] = k[r * mg.kv_width + h * mg.d + e];
                want[elems + base + mg.vAt(p % mg.page, e)] = v[r * mg.kv_width + h * mg.d + e];
            };
        }
        self.want = std.mem.sliceAsBytes(want);
        self.pool = .{ .k = try self.rig.output(elems * 2), .v = try self.rig.output(elems * 2), .count = f.count, .wrap = f.wrap };
        return true;
    }

    pub fn run(self: *KvWrite) !void {
        try mg.kvWriteWith(self.l, self.planted orelse self.l.mg_attention.kv_write, self.pool, self.w, self.rig.s.handle);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *KvWrite) usize {
        return self.want.len / 2;
    }

    pub fn reference(self: *KvWrite, want: []f64, mag: []f64) !void {
        for (want, 0..) |*x, i| x.* = c.fromBf16(std.mem.readInt(u16, self.want[2 * i ..][0..2], .little));
        @memset(mag, 0);
    }

    pub fn check(self: *KvWrite, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (std.mem.eql(u8, got, self.want)) return null;
        return "a pool byte differs from the row's at its slot, or a slot no row owns changed";
    }
};

const kv_plants = [_]?[:0]const u8{ null, "tf_ctl_mg_kv_write_plain_v" };

/// Every case, fused-QK case, merge128 edge case and kv_write registration, bound to the controls they plant.
pub const Suite = struct {
    attn: [cases.len]Attn,
    witness: witness_ext.AttnWitness,
    qk: [qk_ext.qk_cases.len]qk_ext.AttnQk,
    merge_edge: [qk_ext.merge_cases.len]qk_ext.MergeEdge,
    kv: [kv_plants.len]KvWrite,

    pub fn init(self: *Suite, a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher) void {
        for (&self.attn, cases) |*x, case| x.* = .init(a, rt, s, l, case);
        self.witness = .init(a, rt, s, l);
        for (&self.qk, qk_ext.qk_cases) |*x, case| x.* = .init(a, rt, s, l, case);
        for (&self.merge_edge, qk_ext.merge_cases) |*x, case| x.* = .init(a, rt, s, l, case);
        for (&self.kv) |*x| x.* = .init(a, rt, s, l);
    }

    pub fn deinit(self: *Suite) void {
        for (&self.attn) |*x| x.deinit();
        self.witness.deinit();
        for (&self.qk) |*x| x.deinit();
        for (&self.merge_edge) |*x| x.deinit();
        for (&self.kv) |*x| x.deinit();
    }

    /// Every registration on gfx12; elsewhere only kv_write_bf16 and merge128, whose bodies are chip-independent.
    pub fn append(self: *Suite, a: std.mem.Allocator, ctl: hip.Module, list: *std.ArrayList(g.Kernel), gfx12: bool) !void {
        if (gfx12) {
            for (&self.attn) |*x| {
                if (x.case.plant) |p| x.planted = try ctl.function(p.symbol);
                try list.append(a, x.kernel());
            }
            try list.append(a, self.witness.kernel());
            for (&self.qk) |*x| {
                if (x.case.plant) |p| x.planted = try ctl.function(p.symbol);
                try list.append(a, x.kernel());
            }
        }
        for (&self.merge_edge) |*x| {
            if (x.case.plant) |sym| x.planted = try ctl.function(sym);
            try list.append(a, x.kernel());
        }
        for (&self.kv, kv_plants) |*x, sym| {
            if (sym) |name| x.planted = try ctl.function(name);
            try list.append(a, x.kernel());
        }
    }
};

/// Muse Glimmer attention's contract entry: every BF16 case and control through gates 1-4; both profiles run the same.
pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var l = try hip.Launcher.load(&r, .{}, hip.kernels.images);
    defer l.unload();
    var ctl = try hip.Module.load(&r, &controls.bytes);
    defer ctl.unload();
    var suite: Suite = undefined;
    suite.init(a, &r, s, &l);
    defer suite.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    if (!l.mg_attention.served) std.debug.print("N/A  hip mg_attn prefill, decode, verify and merge: not served off gfx12\n", .{});
    try suite.append(a, ctl, &kernels, l.mg_attention.served);
    var t: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &t);
    return t;
}
