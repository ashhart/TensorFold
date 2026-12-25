//! Volta (sm_70) VTC FP16 Tensor Core contract (part 2): all 7 flashnext_attn_vtc operations, with controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const attn = @import("contract_attn.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Pg = extern struct { pt: u64 = 0, ps: i64 = 0, ptok: c_int = 0 };

const hd: usize = 256;
const hk: usize = 2;
const g_heads: usize = 8;
const qh: usize = hk * g_heads;
const ch: usize = 512;
const ptok: usize = 48;
const attn_scale: f32 = 0.0625;
const smem_one: u32 = 26624;
const smem_chunks: u32 = 43520;
const smem_ahead: u32 = 77312;

const AttnKind = enum {
    chunks,
    chunks_one,
    chunks_ahead,
    fused,
    chunks_one_paged,
    chunks_ahead_paged,
    fused_paged,
    ctl_fused_scale,
    ctl_paged_table,
};

const attn_served = [_]c.Shape{
    .{ .rows = 2, .n = qh, .k = 33 },
    .{ .rows = 1, .n = qh, .k = 512 },
    .{ .rows = 4, .n = qh, .k = 545 },
    .{ .rows = 2, .n = qh, .k = 1024 },
};

fn attnDepth(s: c.Shape) usize {
    return s.k + 32;
}

const VtcAttn = struct {
    rig: rig_.Rig,
    func: cuda.Function,
    merge: cuda.Function,
    kind: AttnKind,
    shape: c.Shape = undefined,
    sparse: bool = false,
    r: ?attn.Ref = null,
    q_h: []u16 = &.{},
    k_h: []u16 = &.{},
    v_h: []u16 = &.{},
    ids_h: []i32 = &.{},
    pos0: i32 = 0,
    dq: u64 = 0,
    dk: u64 = 0,
    dv: u64 = 0,
    dpos: u64 = 0,
    dids: u64 = 0,
    dnkr: u64 = 0,
    dspr: u64 = 0,
    po: u64 = 0,
    pm: u64 = 0,
    pl: u64 = 0,
    out: u64 = 0,
    pg: Pg = .{},
    bad_pg: Pg = .{},

    const vt = g.hooks(VtcAttn);

    fn isFused(kind: AttnKind) bool {
        return kind == .fused or kind == .fused_paged or kind == .ctl_fused_scale or kind == .ctl_paged_table;
    }

    fn isPaged(kind: AttnKind) bool {
        return kind == .chunks_one_paged or kind == .chunks_ahead_paged or kind == .fused_paged or kind == .ctl_paged_table;
    }

    fn isControl(kind: AttnKind) bool {
        return kind == .ctl_fused_scale or kind == .ctl_paged_table;
    }

    fn smem(kind: AttnKind) u32 {
        return switch (kind) {
            .chunks => smem_chunks,
            .chunks_ahead, .chunks_ahead_paged => smem_ahead,
            else => smem_one,
        };
    }

    fn free(self: *VtcAttn) void {
        const a = self.rig.gpu.gpa;
        if (self.r) |*r| r.deinit();
        self.r = null;
        a.free(self.q_h);
        a.free(self.k_h);
        a.free(self.v_h);
        a.free(self.ids_h);
        self.q_h = &.{};
        self.k_h = &.{};
        self.v_h = &.{};
        self.ids_h = &.{};
    }

    pub fn deinit(self: *VtcAttn) void {
        self.free();
        self.rig.deinit();
    }

    pub fn kernel(self: *VtcAttn) g.Kernel {
        const name = switch (self.kind) {
            .chunks => "volta vtc flashnext_attn_vtc fn_attn_chunks",
            .chunks_one => "volta vtc flashnext_attn_vtc fn_attn_chunks_one",
            .chunks_ahead => "volta vtc flashnext_attn_vtc fn_attn_chunks_ahead",
            .fused => "volta vtc flashnext_attn_vtc fn_attn_fused",
            .chunks_one_paged => "volta vtc flashnext_attn_vtc fn_attn_chunks_one_paged",
            .chunks_ahead_paged => "volta vtc flashnext_attn_vtc fn_attn_chunks_ahead_paged",
            .fused_paged => "volta vtc flashnext_attn_vtc fn_attn_fused_paged",
            .ctl_fused_scale => "control: volta vtc fn_attn_fused with 2x softmax scale",
            .ctl_paged_table => "control: volta vtc fn_attn_fused_paged with identity page table",
        };
        const served: []const c.Shape = if (self.kind == .ctl_paged_table) attn_served[2..3] else if (self.kind == .ctl_fused_scale) attn_served[0..1] else &attn_served;
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (isControl(self.kind)) .shapes else null,
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = attnDepth,
                .ops = 1,
                .out = .bf16,
                .served = served,
            },
        };
    }

    pub fn prepare(self: *VtcAttn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.sparse = shape.k == 1024;
        const a = self.rig.gpu.gpa;
        const keys = shape.k;
        self.pos0 = @intCast(keys - shape.rows);
        self.q_h = try a.alloc(u16, shape.rows * qh * hd);
        self.k_h = try a.alloc(u16, keys * hk * hd);
        self.v_h = try a.alloc(u16, keys * hk * hd);
        self.ids_h = try a.alloc(i32, shape.rows * keys);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x70a1);
        const rng = prng.random();
        switch (fill) {
            .random, .nonfinite => {
                for (self.q_h) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
                for (self.k_h) |*v| v.* = c.toBf16(rng.float(f32) - 0.5);
                for (self.v_h) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                for (0..shape.rows) |r| for (0..keys) |j| {
                    self.ids_h[r * keys + j] = @intCast((j * 7 + r * 13) % keys);
                };
                if (fill == .nonfinite) {
                    self.q_h[0] = c.toBf16(std.math.nan(f32));
                    self.v_h[0] = c.toBf16(std.math.nan(f32));
                    self.v_h[1] = c.toBf16(std.math.inf(f32));
                }
            },
            .stress => {
                @memset(self.q_h, 0);
                @memset(self.k_h, 0);
                const half = keys / 2;
                for (0..keys) |j| {
                    const val: f32 = if (j == 0) 1.0 else if (j < half) 16384.0 else if (j == half) 0.0 else -16384.0;
                    for (0..hk * hd) |e| self.v_h[j * hk * hd + e] = c.toBf16(val);
                }
                for (0..shape.rows) |r| for (0..keys) |j| {
                    self.ids_h[r * keys + j] = @intCast(j);
                };
            },
        }
        self.r = try attn.Ref.init(a, hd, keys);
        self.dq = try self.rig.input(std.mem.sliceAsBytes(self.q_h));
        if (isPaged(self.kind)) {
            const np = (keys + ptok - 1) / ptok;
            const table = try a.alloc(i32, np);
            defer a.free(table);
            const ident = try a.alloc(i32, np);
            defer a.free(ident);
            for (0..np) |p| {
                table[p] = @intCast(np - 1 - p);
                ident[p] = @intCast(p);
            }
            const kv_page = ptok * hk * hd;
            const ps = 2 * kv_page;
            const pool = try a.alloc(u16, np * ps);
            defer a.free(pool);
            @memset(pool, 0);
            for (0..keys) |j| {
                const pg_id: usize = @intCast(table[j / ptok]);
                const slot = (j % ptok) * hk * hd;
                @memcpy(pool[pg_id * ps + slot ..][0 .. hk * hd], self.k_h[j * hk * hd ..][0 .. hk * hd]);
                @memcpy(pool[pg_id * ps + kv_page + slot ..][0 .. hk * hd], self.v_h[j * hk * hd ..][0 .. hk * hd]);
            }
            const dpool = try self.rig.input(std.mem.sliceAsBytes(pool));
            self.dk = dpool;
            self.dv = dpool + kv_page * 2;
            self.pg = .{ .pt = try self.rig.input(std.mem.sliceAsBytes(table)), .ps = @intCast(ps), .ptok = ptok };
            self.bad_pg = .{ .pt = try self.rig.input(std.mem.sliceAsBytes(ident)), .ps = @intCast(ps), .ptok = ptok };
        } else {
            self.dk = try self.rig.input(std.mem.sliceAsBytes(self.k_h));
            self.dv = try self.rig.input(std.mem.sliceAsBytes(self.v_h));
        }
        self.dpos = try self.rig.input(std.mem.asBytes(&self.pos0));
        self.dids = try self.rig.input(std.mem.sliceAsBytes(self.ids_h));
        const nkr = try a.alloc(i32, shape.rows);
        defer a.free(nkr);
        @memset(nkr, @intCast(keys));
        self.dnkr = try self.rig.input(std.mem.sliceAsBytes(nkr));
        const spr = try a.alloc(i32, shape.rows);
        defer a.free(spr);
        @memset(spr, if (self.sparse) 1 else 0);
        self.dspr = try self.rig.input(std.mem.sliceAsBytes(spr));
        const nch = (keys + ch - 1) / ch;
        if (!isFused(self.kind)) {
            self.po = try self.rig.scratch(shape.rows * nch * qh * hd * 4);
            self.pm = try self.rig.scratch(shape.rows * nch * qh * 4);
            self.pl = try self.rig.scratch(shape.rows * nch * qh * 4);
        }
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *VtcAttn) !void {
        const s = self.shape;
        const nch = (s.k + ch - 1) / ch;
        const sc: f32 = if (self.kind == .ctl_fused_scale) attn_scale * 2.0 else attn_scale;
        const pg = if (self.kind == .ctl_paged_table) self.bad_pg else self.pg;
        var a: cuda.Args = .{};
        if (isFused(self.kind)) {
            for ([_]u64{ self.dq, self.dk, self.dv, self.dpos, self.out, self.dids, self.dnkr, self.dspr }) |p| a.add(p);
            for ([_]usize{ qh, hk, g_heads, ch }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(sc);
            for ([_]usize{ s.k, @intFromBool(self.sparse) }) |v| a.add(@as(c_int, @intCast(v)));
            if (isPaged(self.kind)) a.add(pg);
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = @intCast(s.rows), .y = @intCast(hk), .z = 1 }, .block = .{ .x = 128 }, .shared = smem(self.kind) }, self.rig.s, &a);
        } else {
            for ([_]u64{ self.dq, self.dk, self.dv, self.dpos, self.po, self.pm, self.pl, self.dids, self.dnkr, self.dspr }) |p| a.add(p);
            for ([_]usize{ qh, hk, g_heads, ch, nch }) |v| a.add(@as(c_int, @intCast(v)));
            a.add(sc);
            for ([_]usize{ s.k, @intFromBool(self.sparse) }) |v| a.add(@as(c_int, @intCast(v)));
            if (isPaged(self.kind)) a.add(pg);
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = @intCast(s.rows), .y = @intCast(hk), .z = @intCast(nch) }, .block = .{ .x = 128 }, .shared = smem(self.kind) }, self.rig.s, &a);
            var m: cuda.Args = .{};
            for ([_]u64{ self.po, self.pm, self.pl, self.dpos, self.out, self.dnkr, self.dspr }) |p| m.add(p);
            for ([_]usize{ qh, hk, g_heads, ch, nch, @intFromBool(self.sparse) }) |v| m.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(self.merge, .{ .grid = .{ .x = @intCast(s.rows), .y = @intCast(qh), .z = 1 }, .block = .{ .x = hd } }, self.rig.s, &m);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const VtcAttn) usize {
        return self.shape.rows * qh * hd;
    }

    pub fn load(self: *VtcAttn, index: usize, h: *attn.Head) !void {
        const row = index / qh;
        const qi = index % qh;
        const kh_i = qi / g_heads;
        const n: usize = if (self.sparse) self.shape.k else @intCast(self.pos0 + @as(i32, @intCast(row)) + 1);
        for (0..hd) |d| h.q[d] = c.fromBf16(self.q_h[(row * qh + qi) * hd + d]);
        for (0..n) |t| {
            const key: usize = if (self.sparse) @intCast(self.ids_h[row * self.shape.k + t]) else t;
            for (0..hd) |d| {
                h.k[t * hd + d] = c.fromBf16(self.k_h[(key * hk + kh_i) * hd + d]);
                h.v[t * hd + d] = c.fromBf16(self.v_h[(key * hk + kh_i) * hd + d]);
            }
        }
        h.n = n;
    }

    pub fn check(self: *VtcAttn, at: g.Gate) !?[]const u8 {
        return self.r.?.check(self, self.shape.rows * qh, attn_scale, try self.rig.outputBytes(), at);
    }

    pub fn reference(self: *VtcAttn, want: []f64, mag: []f64) !void {
        return self.r.?.reference(self, self.shape.rows * qh, attn_scale, want, mag);
    }

    pub fn simulate(self: *VtcAttn, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.r.?.simulate(self, self.shape.rows * qh, attn_scale, acc, order, out);
    }
};

pub const Group = struct {
    a: std.mem.Allocator,
    attn_vtc: cuda.Module,
    attn_base: cuda.Module,
    attns: [attn_kinds.len]VtcAttn,

    const attn_kinds = std.enums.values(AttnKind);

    fn attnFn(mod: cuda.Module, kind: AttnKind) !cuda.Function {
        const sym: [:0]const u8 = switch (kind) {
            .chunks => "fn_attn_chunks",
            .chunks_one => "fn_attn_chunks_one",
            .chunks_ahead => "fn_attn_chunks_ahead",
            .fused, .ctl_fused_scale => "fn_attn_fused",
            .chunks_one_paged => "fn_attn_chunks_one_paged",
            .chunks_ahead_paged => "fn_attn_chunks_ahead_paged",
            .fused_paged, .ctl_paged_table => "fn_attn_fused_paged",
        };
        const f = try mod.function(sym);
        try f.allowDynamicShared(VtcAttn.smem(kind));
        return f;
    }

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.attn_vtc = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn_vtc);
        errdefer self.attn_vtc.unload();
        self.attn_base = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn);
        errdefer self.attn_base.unload();
        const merge = try self.attn_base.function("fn_attn_merge");
        for (&self.attns, attn_kinds) |*x, kind| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .func = try attnFn(self.attn_vtc, kind), .merge = merge, .kind = kind };
        errdefer for (&self.attns) |*x| x.deinit();
        for (&self.attns) |*x| try kernels.append(a, x.kernel());
        return self;
    }

    pub fn destroy(self: *Group) void {
        for (&self.attns) |*x| x.deinit();
        self.attn_base.unload();
        self.attn_vtc.unload();
        self.a.destroy(self);
    }
};
