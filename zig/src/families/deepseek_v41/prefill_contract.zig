//! `tf-dsv41-prefill-contract AOT [TEXT]`: the prefill core `_fused` and its copies, as emitted, through gates 1-4.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const calls = @import("block_calls.zig");
const block = @import("block.zig");
const bp = @import("block_prefill.zig");
const heads_ = @import("prefill_heads.zig");
const tc = @import("triton_call.zig");
const ref = @import("prefill_contract_ref.zig");
const pg = @import("prefill_contract_pages.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const ar = core.attention_range;
const D = ref.D;

/// A planted fault: a copy or a list the engine would get wrong, or the served kernel under a range too narrow.
const Ctl = enum { none, extract_late, extract_past, sink16, last_key, exact_p, twice, page_late, page_swap, page_row, page_shift };

fn gateOf(ctl: Ctl) ?g.Gate {
    return switch (ctl) {
        .none => null,
        .extract_late => .nonfinite,
        .extract_past => .repeat,
        .sink16, .last_key, .exact_p, .page_late, .page_swap, .page_row, .page_shift => .shapes,
        .twice => .sums,
    };
}

/// A share (heads at a world and rank) and the launch's varying constexprs: compressed rows, the ring, PSH (0: flat).
const Reg = struct { name: []const u8, heads: usize, world: u32, rank: u32, comp: bool, ring: usize, psh: u5 = 0, ctl: Ctl = .none };

fn pageFault(ctl: Ctl) pg.PageFault {
    return switch (ctl) {
        .page_late => .late,
        .page_swap => .swap,
        .page_row => .row,
        .page_shift => .shift,
        else => .none,
    };
}

fn served(comptime r: Reg) []const c.Shape {
    const n = r.heads * D;
    const big: usize = switch (r.ring) {
        256 => 129,
        4096 => 2048,
        else => 4096,
    };
    const k: usize = if (r.comp) 512 else 0;
    const S = struct {
        const list = [_]c.Shape{ .{ .rows = 17, .n = n, .k = if (r.comp) 37 else 0 }, .{ .rows = 1, .n = n, .k = k }, .{ .rows = big, .n = n, .k = k } };
    };
    return &S.list;
}

fn depth(s: c.Shape) usize {
    return 2 * (ref.window + s.k) + 40;
}

const why = "queries of +-1 against keys mirrored over the dims make every score an exact 0 and every weight 1: o is a plain sum of the keys' integers, exact in fp32 in any order; fp16 sums overflow, bf16 lanes lose a long list's 1s beside its 240s";
const nan_rule = "as float64 on the kernel's formula: a 32-key tile's max drops a NaN score (max.f32), so a tile with no other score above -inf is skipped NaN and all, and otherwise the NaN's exp keeps it; the inverse RoPE multiplies each NoPE pair by (1, 0), so a non-finite NoPE output turns its pair partner NaN";

fn spec(comptime r: Reg) c.Spec {
    return .{
        .name = r.name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .bf16,
        .tiles = .{ .{ .size = 16 }, .{}, if (r.comp) .{ .size = ref.kt, .min = 0 } else .{} },
        .served = served(r),
        .sums = .{ .why = why },
        .nan = .{ .stated = nan_rule },
    };
}

const Buffer = struct { dev: cuda.DeviceBuffer, host: []u8 };

/// Every buffer a call binds, with 16 guard bytes on each side (0xA5) the check reads back.
const Memory = struct {
    a: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    buffers: std.StringArrayHashMapUnmanaged(Buffer) = .empty,

    fn close(m: *Memory) void {
        m.stream.synchronize() catch {};
        for (m.buffers.values()) |*b| b.dev.free();
        m.buffers = .empty;
    }
    fn add(m: *Memory, name: []const u8, len: usize, poison: u8) !void {
        if (m.buffers.contains(name)) return;
        const host = try m.a.alloc(u8, len + 32);
        @memset(host, 0xA5);
        @memset(host[16..][0..len], poison);
        var dev = try cuda.DeviceBuffer.alloc(m.d, host.len);
        errdefer dev.free();
        try m.buffers.put(m.a, name, .{ .dev = dev, .host = host });
    }
    fn data(m: *Memory, name: []const u8) []u8 {
        const host = m.buffers.get(name).?.host;
        return host[16 .. host.len - 16];
    }
    fn fetch(m: *Memory, name: []const u8) ![]u8 {
        const b = m.buffers.get(name) orelse return error.Unbound;
        try b.dev.download(0, b.host);
        return b.host[16 .. b.host.len - 16];
    }
    pub fn tensorAddr(m: *Memory, t: calls.Tensor) !u64 {
        const name = nameOf(t);
        if (name.len == 0) return 0;
        return (m.buffers.get(name) orelse return error.Unbound).dev.ptr + 16 + @as(u64, @intCast(t.offset));
    }
    fn address(ctx: *anyopaque, t: calls.Tensor) anyerror!u64 {
        const m: *Memory = @ptrCast(@alignCast(ctx));
        return m.tensorAddr(t);
    }
    fn launch(m: *Memory, set: *const cuda.aot.Set, call: *const calls.Call) !void {
        var specs: std.ArrayList(cuda.aot.Spec) = .empty;
        for (set.variants) |v| if (std.mem.eql(u8, v.spec.@"fn", call.name)) try specs.append(m.a, v.spec);
        const split = try tc.split(m.a, call, specs.items, .{ .ctx = m, .of = address });
        try set.run(m.stream, call.name, .{ @intCast(call.grid[0]), @intCast(call.grid[1]), @intCast(call.grid[2]) }, split.args, split.consts);
    }
};

fn nameOf(t: calls.Tensor) []const u8 {
    return switch (t.role) {
        .buf => |s| s,
        .weight => |s| s,
        .empty => "",
    };
}

fn argNamed(call: *const calls.Call, name: []const u8) ?*const calls.Arg {
    for (call.args) |*x| if (std.mem.eql(u8, x.name, name)) return &x.arg;
    return null;
}

/// One registration: the engine's calls for its share, bound to fixture buffers, launched as the engine launches them.
const Op = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    set: *const cuda.aot.Set,
    reg: Reg,
    s: c.Spec,
    arena: ?std.heap.ArenaAllocator = null,
    m: Memory = undefined,
    fix: ref.Fix = undefined,
    sel: []calls.Call = &.{},
    ins: [][]const u8 = &.{},
    half: []f64 = &.{},
    msg: [240]u8 = undefined,

    fn drop(p: *Op) void {
        if (p.arena) |*ar_| {
            p.m.close();
            ar_.deinit();
        }
        p.arena = null;
    }

    fn prepare(p: *Op, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        const r = p.reg;
        if (shape.n != r.heads * D or shape.rows == 0 or shape.rows + ref.window - 1 > r.ring) return false;
        if ((!r.comp and shape.k != 0) or shape.k > ref.max_selected) return false;
        p.arena = std.heap.ArenaAllocator.init(p.gpa);
        const a = p.arena.?.allocator();
        p.m = .{ .a = a, .d = p.d, .stream = p.stream };
        p.fix = try ref.Fix.init(a, shape, .{ .heads = r.heads, .comp = r.comp, .ring = r.ring, .psh = r.psh });
        try p.fix.fill(fill, seed);
        const f = &p.fix;
        const R: i64 = @intCast(f.rows);
        const H: i64 = @intCast(r.heads);
        const cfg = try a.create(@import("config.zig").Config);
        cfg.* = .{};
        const widths = try a.create(block.Widths);
        widths.* = .{};
        var e: block.Emitter = .{ .a = a, .cfg = cfg, .w = widths, .o = .{ .world = r.world, .rank = r.rank, .rope_rows = 16384 }, .n = R, .start = f.pos0 };
        if (try e.rankHeads() != r.heads) return error.BadShare;
        if (f.rope.len > 16384 * 64) return error.PositionsPastTheTable;
        const groups: i64 = @intCast(try e.rankGroups());
        const q = try e.buf("L.q", .{}, .bf16, &.{ R, H * D });
        const core_q = if (heads_.padded(H)) try heads_.query(&e, q, D) else q;
        const out = try e.buf("L.o", .{}, .bf16, &.{ groups, R, @divExact(H, groups) * D });
        const kv = try e.buf("L.kv", .{}, .bf16, &.{ R, D });
        e.row0 = 0;
        e.n = R;
        var seg: bp.Seg = .{ .e = &e, .staged = r.ring != 256, .ring = @intCast(r.ring) };
        try seg.core(0, core_q, kv, .none, false, false, out, R);
        // flat: one buffer of rows and one of scales; paged: the pool's 584-byte records through a page table
        const paged = r.psh > 0;
        const prows: i64 = @intCast(pg.Pages.rows(@max(r.psh, 1)));
        const rec: calls.Role = .{ .buf = "c.rec" };
        const cv = if (paged) try e.view(rec, .u8, &.{ prows, ref.row_bytes }, &.{ pg.record_bytes, 1 }, 0) else try e.buf("c.v", .{}, .u8, &.{ ref.pool_rows, ref.row_bytes });
        const cs = if (paged) try e.view(rec, .u8, &.{ prows, ref.scale_bytes }, &.{ pg.record_bytes, 1 }, ref.row_bytes) else try e.buf("c.s", .{}, .u8, &.{ ref.pool_rows, ref.scale_bytes });
        const cvs: i64 = if (paged) pg.record_bytes else ref.row_bytes;
        const css: i64 = if (paged) pg.record_bytes else ref.scale_bytes;
        const pt: ?calls.Arg = if (paged) try e.buf("c.pt", .{}, .i32, &.{@as(i64, @intCast(pg.Pages.logical(r.psh) + 1))}) else null;
        const tok = try e.buf("c.tok", .{}, .i32, &.{ R, ref.max_selected });
        const cnt = try e.buf("c.cnt", .{}, .i32, &.{R});
        var sel: std.ArrayList(calls.Call) = .empty;
        var fused: ?usize = null;
        for (e.out.items) |call| {
            if (!std.mem.startsWith(u8, call.name, "glue.pf_heads_") and !std.mem.eql(u8, call.name, "_fused")) continue;
            var copy = call;
            const args = try a.dupe(calls.Named, call.args);
            copy.args = args;
            if (call.triton) {
                fused = sel.items.len;
                if (r.comp) for (args) |*x| {
                    const swap: ?calls.Arg = if (std.mem.eql(u8, x.name, "COMP")) .{ .b = true } else if (std.mem.eql(u8, x.name, "CV")) cv else if (std.mem.eql(u8, x.name, "CSC")) cs else if (std.mem.eql(u8, x.name, "cvs")) .{ .i = cvs } else if (std.mem.eql(u8, x.name, "css")) .{ .i = css } else if (std.mem.eql(u8, x.name, "TOK")) tok else if (std.mem.eql(u8, x.name, "t_stride")) .{ .i = ref.max_selected } else if (std.mem.eql(u8, x.name, "CNT")) cnt else if (paged and std.mem.eql(u8, x.name, "PT")) pt.? else if (paged and std.mem.eql(u8, x.name, "PSH")) .{ .i = r.psh } else null;
                    if (swap) |v| x.arg = v;
                };
            }
            try sel.append(a, copy);
        }
        const fi = fused orelse return error.NoFused;
        p.sel = sel.items;
        // the records' buffer at its whole size first: CV's view ends 8 bytes short of CSC's
        if (paged) try p.m.add("c.rec", pg.Pages.rows(r.psh) * pg.record_bytes, 0);
        // every bound role at its extent; outputs poisoned like the guards, so an unwritten one never passes
        for (p.sel) |call| for (call.args) |x| if (x.arg == .t) {
            const t = x.arg.t;
            const size: usize = @intCast(@import("buffers.zig").extent(t));
            const name = nameOf(t);
            if (name.len == 0) continue;
            if (p.m.buffers.getPtr(name)) |b| {
                if (b.host.len - 32 < size) return error.GrowingBuffer;
            } else try p.m.add(name, size, if (std.mem.eql(u8, name, "L.o") or std.mem.eql(u8, name, "L.pf.o32")) 0xA5 else 0);
        };
        // the copies' planted faults, after the buffers took the engine's own extents
        for (p.sel) |*call| if (!call.triton) {
            const args: []calls.Named = @constCast(call.args);
            const out_copy = std.mem.eql(u8, call.name, "glue.pf_heads_out");
            if (r.ctl == .extract_late and out_copy) args[0].arg.t.offset += 2 * args[0].arg.t.stride[0]; // one group late: red as plant's NaN head is in group 0
            if (r.ctl == .extract_past and out_copy) args[1].arg.t.offset += 2; // the last element lands in the guard
            if (r.ctl == .sink16 and std.mem.eql(u8, call.name, "glue.pf_heads_sink")) args[0].arg.t.shape = &[_]i64{16};
        };
        const fz = &p.sel[fi];
        const sv = nameOf(argNamed(fz, "SV").?.t);
        const ss = nameOf(argNamed(fz, "SSC").?.t);
        const sink = try e.fmt("L{d}.attn.sink", .{0});
        // the engine's inputs; the padded scratch (L.pf.*) is the operator's own, rewritten by every run's copies
        var ins: std.ArrayList([]const u8) = .empty;
        try ins.appendSlice(a, &.{ "L.q", sink, sv, ss, "w.lo", "w.pos", nameOf(argNamed(fz, "CS").?.t) });
        try put(&p.m, "L.q", std.mem.sliceAsBytes(f.q));
        try put(&p.m, sink, std.mem.sliceAsBytes(f.sink));
        try put(&p.m, sv, f.sv);
        try put(&p.m, ss, f.ss);
        try put(&p.m, "w.lo", std.mem.sliceAsBytes(f.lo));
        try put(&p.m, "w.pos", std.mem.asBytes(&f.pos0));
        try put(&p.m, ins.items[6], std.mem.sliceAsBytes(f.rope));
        if (r.comp) {
            const dtok = try a.dupe(i32, f.tok);
            const dcnt = try a.dupe(i32, f.cnt);
            for (dcnt, 0..) |*n, row| switch (r.ctl) {
                .last_key => {
                    n.* = @max(0, n.* - 1);
                },
                .twice => if (n.* >= 2) {
                    const list = dtok[row * ref.max_selected ..][0..@intCast(n.*)];
                    list[list.len - 1] = list[0];
                },
                else => {},
            };
            if (paged) {
                const pages = try pg.Pages.init(a, f, r.psh, pageFault(r.ctl), seed);
                try ins.appendSlice(a, &.{ "c.rec", "c.pt" });
                try put(&p.m, "c.rec", pages.rec);
                try put(&p.m, "c.pt", std.mem.sliceAsBytes(pages.table));
            } else {
                try ins.appendSlice(a, &.{ "c.v", "c.s" });
                try put(&p.m, "c.v", f.cv);
                try put(&p.m, "c.s", f.cs);
            }
            try ins.appendSlice(a, &.{ "c.tok", "c.cnt" });
            try put(&p.m, "c.tok", std.mem.sliceAsBytes(dtok));
            try put(&p.m, "c.cnt", std.mem.sliceAsBytes(dcnt));
        }
        p.ins = ins.items;
        for (p.m.buffers.values()) |b| try b.dev.upload(0, b.host);
        p.half = try a.alloc(f64, f.outputs());
        return true;
    }

    fn put(m: *Memory, name: []const u8, bytes: []const u8) !void {
        const dst = m.data(name);
        if (bytes.len > dst.len) return error.InputPastItsBuffer;
        @memcpy(dst[0..bytes.len], bytes);
    }

    fn run(p: *Op) !void {
        for (p.sel) |*call| {
            if (call.triton) try p.m.launch(p.set, call) else if (!try heads_.glue(&p.m, call)) return error.NoBinding;
        }
        try p.stream.synchronize();
    }

    fn output(p: *Op) ![]const u8 {
        return p.m.fetch("L.o");
    }

    fn inputs(p: *Op) ![]const u8 {
        var all: std.ArrayList(u8) = .empty;
        for (p.ins) |name| try all.appendSlice(p.arena.?.allocator(), try p.m.fetch(name));
        return all.items;
    }

    fn intact(p: *Op) !bool {
        for (p.m.buffers.values()) |b| {
            try b.dev.download(0, b.host);
            if (!std.mem.allEqual(u8, b.host[0..16], 0xA5) or !std.mem.allEqual(u8, b.host[b.host.len - 16 ..], 0xA5)) return false;
        }
        return true;
    }

    fn pRel(p: *const Op) f64 {
        return if (p.reg.ctl == .exact_p) 0 else ref.p_bf16;
    }

    fn reference(p: *Op, want: []f64, mag: []f64) !void {
        try p.fix.reference(p.pRel(), want, p.half);
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    /// The range's half width, then the output's own rounding (attention_range's bf16 allowance).
    fn bounds(p: *Op, want: []const f64, allow: []f64) void {
        for (allow, want, p.half) |*l, w, h| l.* = ar.allowBf16(w, h, 0, 0);
    }

    /// Every output's bf16 bits within its float64 range (gates 1 and 3); at gate 1 some, not all, non-finite.
    fn check(p: *Op, at: g.Gate) !?[]const u8 {
        const n = p.fix.outputs();
        const a = p.arena.?.allocator();
        const point = try a.alloc(f64, n);
        try p.fix.reference(p.pRel(), point, p.half);
        const out = try p.output();
        var st: ar.Stats = .{};
        for (point, p.half, 0..) |pt, h, i| {
            const bits = std.mem.readInt(u16, out[2 * i ..][0..2], .little);
            if (!ar.within(pt, h, bits, &st)) return try std.fmt.bufPrint(&p.msg, "output {d} is bf16 0x{x:0>4} where float64 gives {e:.6} +- {e:.3}", .{ i, bits, pt, h });
        }
        if (at == .nonfinite and (st.nonfinite == 0 or st.nonfinite == n)) return try std.fmt.bufPrint(&p.msg, "the planted values make {d} of {d} reference outputs non-finite: no proof", .{ st.nonfinite, n });
        return null;
    }

    const Hooks = struct {
        fn of(ctx: *anyopaque) *Op {
            return @ptrCast(@alignCast(ctx));
        }
        fn prepare(ctx: *anyopaque, shape: c.Shape, fill: g.Fill, seed: u64) anyerror!bool {
            return of(ctx).prepare(shape, fill, seed);
        }
        fn run(ctx: *anyopaque) anyerror!void {
            return of(ctx).run();
        }
        fn output(ctx: *anyopaque) anyerror![]const u8 {
            return of(ctx).output();
        }
        fn inputs(ctx: *anyopaque) anyerror![]const u8 {
            return of(ctx).inputs();
        }
        fn intact(ctx: *anyopaque) anyerror!bool {
            return of(ctx).intact();
        }
        fn overlap(_: *anyopaque) bool {
            return false; // every role is its own allocation
        }
        fn count(ctx: *anyopaque) usize {
            return of(ctx).fix.outputs();
        }
        fn reference(ctx: *anyopaque, want: []f64, mag: []f64) anyerror!void {
            return of(ctx).reference(want, mag);
        }
        fn bounds(ctx: *anyopaque, want: []const f64, _: []const f64, allow: []f64) anyerror!void {
            of(ctx).bounds(want, allow);
        }
        fn simulate(ctx: *anyopaque, acc: c.Accum, order: g.Order, out: []f64) anyerror!void {
            return of(ctx).fix.simulate(acc, order, out);
        }
        fn check(ctx: *anyopaque, at: g.Gate) anyerror!?[]const u8 {
            return of(ctx).check(at);
        }
        fn release(ctx: *anyopaque) void {
            of(ctx).drop();
        }
    };
    const vt: g.VTable = .{
        .prepare = Hooks.prepare,
        .run = Hooks.run,
        .output = Hooks.output,
        .inputs = Hooks.inputs,
        .intact = Hooks.intact,
        .overlap = Hooks.overlap,
        .count = Hooks.count,
        .reference = Hooks.reference,
        .bounds = Hooks.bounds,
        .simulate = Hooks.simulate,
        .check = Hooks.check,
        .release = Hooks.release,
    };
};

const base = "cuda dsv41 prefill core _fused (H 32, BMQ 32, HG 8)";
const ctl_reg: Reg = .{ .name = "", .heads = 24, .world = 3, .rank = 0, .comp = true, .ring = 256 };

fn withCtl(comptime ctl: Ctl, comptime name: []const u8) Reg {
    var r = ctl_reg;
    r.ctl = ctl;
    r.name = "control: " ++ name;
    return r;
}

/// The page controls run paged at PSH 7 (8 logical pages of 128 rows), the smaller of the two served pages.
fn withPageCtl(comptime ctl: Ctl, comptime name: []const u8) Reg {
    var r = withCtl(ctl, name);
    r.psh = 7;
    return r;
}

/// The compressed rows paged through a table: PSH 8 (ratio 1's family, 256 rows a page) or 7 (ratio 2's, 128).
fn pagedReg(comptime heads: usize, comptime world: u32, comptime rank: u32, comptime ring: usize, comptime psh: u5) Reg {
    const rows = 1 << psh;
    const share = std.fmt.comptimePrint("{d} heads ({d} ranks, rank {d})", .{ heads, world, rank });
    return .{ .name = std.fmt.comptimePrint("{s}, {s}, compressed rows paged (PSH {d}, {d} rows a page), ring {d}", .{ base, share, psh, rows, ring }), .heads = heads, .world = world, .rank = rank, .comp = true, .ring = ring, .psh = psh };
}

/// Paged ones need a paged `_fused`: a kit with none names them not run; one missing a single PSH still fails it.
fn runs(r: Reg, kit_pages: bool) bool {
    return r.psh == 0 or kit_pages;
}

/// Each kit share (32 heads direct; 24 and 16 padded), with and without compressed rows, then paged, then the controls.
const regs = [_]Reg{
    .{ .name = base ++ ", 24 heads (3 ranks, rank 0), compressed rows, ring 256", .heads = 24, .world = 3, .rank = 0, .comp = true, .ring = 256 },
    .{ .name = base ++ ", 24 heads (3 ranks, rank 0), window only, ring 256", .heads = 24, .world = 3, .rank = 0, .comp = false, .ring = 256 },
    .{ .name = base ++ ", 24 heads (3 ranks, rank 0), compressed rows, ring 4096", .heads = 24, .world = 3, .rank = 0, .comp = true, .ring = 4096 },
    .{ .name = base ++ ", 24 heads (3 ranks, rank 0), window only, ring 4096", .heads = 24, .world = 3, .rank = 0, .comp = false, .ring = 4096 },
    .{ .name = base ++ ", 24 heads (3 ranks, rank 0), compressed rows, ring 8192", .heads = 24, .world = 3, .rank = 0, .comp = true, .ring = 8192 },
    .{ .name = base ++ ", 24 heads (3 ranks, rank 0), window only, ring 8192", .heads = 24, .world = 3, .rank = 0, .comp = false, .ring = 8192 },
    .{ .name = base ++ ", 16 heads (3 ranks, rank 2), compressed rows, ring 256", .heads = 16, .world = 3, .rank = 2, .comp = true, .ring = 256 },
    .{ .name = base ++ ", 16 heads (3 ranks, rank 2), window only, ring 256", .heads = 16, .world = 3, .rank = 2, .comp = false, .ring = 256 },
    .{ .name = base ++ ", 16 heads (4 ranks, rank 0), compressed rows, ring 256", .heads = 16, .world = 4, .rank = 0, .comp = true, .ring = 256 },
    .{ .name = base ++ ", 16 heads (4 ranks, rank 0), window only, ring 256", .heads = 16, .world = 4, .rank = 0, .comp = false, .ring = 256 },
    .{ .name = base ++ ", 32 heads (2 ranks, rank 0), compressed rows, ring 256", .heads = 32, .world = 2, .rank = 0, .comp = true, .ring = 256 },
    .{ .name = base ++ ", 32 heads (2 ranks, rank 0), window only, ring 256", .heads = 32, .world = 2, .rank = 0, .comp = false, .ring = 256 },
    pagedReg(24, 3, 0, 256, 8),
    pagedReg(24, 3, 0, 256, 7),
    pagedReg(24, 3, 0, 4096, 7),
    pagedReg(24, 3, 0, 8192, 8),
    pagedReg(16, 3, 2, 256, 7),
    pagedReg(16, 4, 0, 256, 8),
    pagedReg(32, 2, 0, 256, 7),
    withCtl(.extract_late, "the extract copy reads the core's groups one late"),
    withCtl(.extract_past, "the extract copy writes one element past its output"),
    withCtl(.sink16, "the sink copy cut to 16 of 24 heads"),
    withCtl(.last_key, "each row's last compressed key dropped"),
    withCtl(.exact_p, "P checked as exact where the core rounds it to bf16"),
    withCtl(.twice, "a row's first compressed key in place of its last"),
    withPageCtl(.page_late, "the page table read one entry late"),
    withPageCtl(.page_swap, "two page-table entries swapped after the rows were stored"),
    withPageCtl(.page_row, "each page's rows stored one slot late"),
    withPageCtl(.page_shift, "the rows stored with half the page the core reads"),
};

test "controls are named as controls and cover gates 1 to 4; registrations cover each kit share" {
    var covered: [4]bool = @splat(false);
    for (regs) |r| {
        try std.testing.expectEqual(r.ctl != .none, std.mem.startsWith(u8, r.name, "control: "));
        if (gateOf(r.ctl)) |gate| for ([_]g.Gate{ .nonfinite, .repeat, .shapes, .sums }, &covered) |want, *seen| {
            if (gate == want) seen.* = true;
        };
    }
    try std.testing.expectEqual(@as([4]bool, @splat(true)), covered);
    // paged: every page control and at least one share at each served page, PSH 7 and 8, always with compressed rows
    var psh_seen: [2]bool = @splat(false);
    var page_ctls: usize = 0;
    for (regs) |r| {
        if (r.psh > 0) try std.testing.expect(r.comp and (r.psh == 7 or r.psh == 8));
        if (r.psh > 0 and r.ctl == .none) psh_seen[r.psh - 7] = true;
        if (pageFault(r.ctl) != .none) {
            try std.testing.expect(r.psh > 0);
            page_ctls += 1;
        }
    }
    try std.testing.expectEqual(@as([2]bool, @splat(true)), psh_seen);
    try std.testing.expectEqual(@as(usize, 4), page_ctls);
    inline for (regs) |r| {
        const s = spec(r);
        for (s.served) |x| try std.testing.expect(x.rows + ref.window - 1 <= r.ring and x.n == r.heads * D);
    }
}

test "a kit with no paged _fused runs the flat registrations and still has a control red at each of gates 1 to 4" {
    var covered: [4]bool = @splat(false);
    var flat: usize = 0;
    var paged: usize = 0;
    var page_ctls: usize = 0;
    for (regs) |r| {
        try std.testing.expectEqual(r.psh == 0, runs(r, false));
        if (pageFault(r.ctl) != .none) try std.testing.expect(!runs(r, false));
        if (!runs(r, false)) {
            if (r.ctl == .none) paged += 1 else page_ctls += 1;
            continue;
        }
        if (r.ctl == .none) flat += 1;
        if (gateOf(r.ctl)) |gate| for ([_]g.Gate{ .nonfinite, .repeat, .shapes, .sums }, &covered) |want, *seen| {
            if (gate == want) seen.* = true;
        };
    }
    try std.testing.expectEqual(@as(usize, 12), flat);
    try std.testing.expectEqual(@as(usize, 7), paged);
    try std.testing.expectEqual(@as(usize, 4), page_ctls);
    try std.testing.expectEqual(@as([4]bool, @splat(true)), covered);
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or args.len > 3) {
        std.debug.print("usage: tf-dsv41-prefill-contract AOT_DIR [NAME_TEXT]\n", .{});
        return 2;
    }
    const only: ?[]const u8 = if (args.len == 3) args[2] else null;
    var d = try cuda.Driver.open();
    defer d.close();
    var ctx = try cuda.Context.init(&d, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&d, false);
    defer stream.deinit();
    var set = try cuda.aot.Set.load(init.gpa, init.io, &d, ctx.device, args[1]);
    defer set.deinit();
    const kit_pages = set.smallestConst("_fused", "PSH", 1) != null;
    var ops: [regs.len]Op = undefined;
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(init.gpa);
    var not_run: usize = 0;
    inline for (regs, 0..) |r, i| {
        ops[i] = .{ .gpa = init.gpa, .d = &d, .stream = stream, .set = &set, .reg = r, .s = spec(r) };
        const pick = if (only) |text| std.mem.indexOf(u8, r.name, text) != null else true;
        if (pick and !runs(r, kit_pages)) {
            not_run += 1;
            std.debug.print("NOT RUN {s}: this kit has no paged `_fused` (PSH > 0)\n", .{r.name});
        } else if (pick) try kernels.append(init.gpa, .{ .spec = ops[i].s, .ctx = &ops[i], .vt = &Op.vt, .control = gateOf(r.ctl) });
    }
    var tally: g.Tally = .{};
    try g.runAll(init.gpa, kernels.items, 0x5461, &tally);
    const sm = try ctx.capability();
    std.debug.print("SUMMARY dsv41 prefill core _fused on sm_{d}: {d} kernels pass, {d} fail; {d} controls red, {d} missed", .{ sm, tally.passed, tally.failed, tally.caught, tally.missed });
    if (not_run > 0) std.debug.print("; {d} not run (no paged `_fused` in this kit)", .{not_run});
    std.debug.print("\n", .{});
    return if (tally.problems() == 0 and kernels.items.len > 0) 0 else 1; // a NAME_TEXT that picks nothing is not a pass
}
