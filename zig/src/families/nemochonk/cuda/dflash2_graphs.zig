//! CUDA Graph capture, dynamic-node indexing, and in-place retargeting for NemoChonk DFlash2.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("dflash2_config.zig");
const dk = @import("dflash2_kernels.zig");
const kt = @import("kernel_types.zig");

const graph = cuda.graph;
const abi = cuda.abi;
const Stream = cuda.Stream;
const Ref = kt.Ref;

pub const BlockKey = struct {
    tree_mode: bool,
    use_shortlist: bool,
    head_vocab: u32,
};

pub const AbsorbKey = struct {
    rows: u32,
    fc_mma: bool,
};

pub const BlockLayerStep = struct {
    k: Ref,
    v: Ref,
    prep: dk.PrepArgs,
    vec: dk.VecArgs,
};

pub const BlockStep = struct {
    layers: u32,
    layer: [cfg.max_layers]BlockLayerStep = undefined,
    tree_mode: bool,
    walk: dk.WalkArgs = undefined,
    tree_walk: dk.TreeWalkArgs = undefined,
};

pub const AbsorbLayerStep = struct {
    k: Ref,
    v: Ref,
    prep: dk.PrepArgs,
};

pub const AbsorbStep = struct {
    layers: u32,
    taps: Ref,
    fc_y: Ref,
    fc_da: kt.DenseArgs,
    fc_is_lbf11: bool,
    layer: [cfg.max_layers]AbsorbLayerStep = undefined,
};

const PrepStatic = struct { x: Ref, qw: Ref, kw: Ref, q: Ref };
const AttendStatic = struct { q: Ref, pm: Ref, pl: Ref, po: Ref };
const MergeStatic = struct { pm: Ref, pl: Ref, po: Ref, o: Ref };
const SelStatic = struct { tval: Ref, tid: Ref, hid: Ref, pred_cb: Ref, succ_cb: Ref, seq: Ref, probs: Ref, parents: Ref };
const FcLbf11 = struct { sm: u64, bp: u64, esc_off: u64, esc: u64, y: u64, da: kt.DenseArgs, e_base: u32 };
const FcBf16 = struct { w: u64, y: u64, da: kt.DenseArgs };

pub const BlockHeld = struct {
    graph: ?graph.Graph = null,
    exec: ?graph.Exec = null,
    layers: u32 = 0,
    tree_mode: bool = true,
    prep_node: [cfg.max_layers]graph.Node = undefined,
    prep_static: [cfg.max_layers]PrepStatic = undefined,
    prep_k: [cfg.max_layers]u64 = @splat(0),
    prep_v: [cfg.max_layers]u64 = @splat(0),
    prep_a: [cfg.max_layers]dk.PrepArgs = undefined,
    prep_valid: [cfg.max_layers]bool = @splat(false),
    attend_node: [cfg.max_layers]graph.Node = undefined,
    attend_static: [cfg.max_layers]AttendStatic = undefined,
    attend_k: [cfg.max_layers]u64 = @splat(0),
    attend_v: [cfg.max_layers]u64 = @splat(0),
    attend_a: [cfg.max_layers]dk.VecArgs = undefined,
    attend_valid: [cfg.max_layers]bool = @splat(false),
    merge_node: [cfg.max_layers]graph.Node = undefined,
    merge_static: [cfg.max_layers]MergeStatic = undefined,
    merge_a: [cfg.max_layers]dk.VecArgs = undefined,
    merge_valid: [cfg.max_layers]bool = @splat(false),
    sel_node: graph.Node = null,
    sel_static: SelStatic = undefined,
    sel_walk: dk.WalkArgs = undefined,
    sel_tree: dk.TreeWalkArgs = undefined,
    sel_valid: bool = false,

    /// Destroys the executable before its source graph so held node handles stay valid through teardown.
    pub fn deinit(h: *BlockHeld, gpa: std.mem.Allocator) void {
        if (h.exec) |*e| e.deinit();
        h.exec = null;
        if (h.graph) |*g| g.deinit();
        h.graph = null;
        gpa.destroy(h);
    }
};

pub const AbsorbHeld = struct {
    graph: ?graph.Graph = null,
    exec: ?graph.Exec = null,
    layers: u32 = 0,
    fc_node: graph.Node = null,
    fc_func: cuda.Function = undefined,
    fc_cfg: cuda.Config = undefined,
    fc_is_lbf11: bool = true,
    fc_lbf11: FcLbf11 = undefined,
    fc_bf16: FcBf16 = undefined,
    fc_x: u64 = 0,
    fc_valid: bool = false,
    prep_node: [cfg.max_layers]graph.Node = undefined,
    prep_static: [cfg.max_layers]PrepStatic = undefined,
    prep_k: [cfg.max_layers]u64 = @splat(0),
    prep_v: [cfg.max_layers]u64 = @splat(0),
    prep_a: [cfg.max_layers]dk.PrepArgs = undefined,
    prep_valid: [cfg.max_layers]bool = @splat(false),

    pub fn deinit(h: *AbsorbHeld, gpa: std.mem.Allocator) void {
        if (h.exec) |*e| e.deinit();
        h.exec = null;
        if (h.graph) |*g| g.deinit();
        h.graph = null;
        gpa.destroy(h);
    }
};

pub const Cache = struct {
    pub const max_block_entries = 8;
    pub const max_absorb_entries = 32;

    gpa: std.mem.Allocator = std.heap.c_allocator,
    enabled: bool = true,
    /// Latched fail-closed if capture indexing or in-place node retargeting fails; runs eagerly thereafter.
    off: bool = false,
    block_keys: [max_block_entries]BlockKey = undefined,
    block_held: [max_block_entries]?*BlockHeld = @splat(null),
    block_len: usize = 0,
    absorb_keys: [max_absorb_entries]AbsorbKey = undefined,
    absorb_held: [max_absorb_entries]?*AbsorbHeld = @splat(null),
    absorb_len: usize = 0,

    pub fn deinit(c: *Cache) void {
        for (c.block_held[0..c.block_len]) |*slot| {
            if (slot.*) |h| h.deinit(c.gpa);
            slot.* = null;
        }
        c.block_len = 0;
        for (c.absorb_held[0..c.absorb_len]) |*slot| {
            if (slot.*) |h| h.deinit(c.gpa);
            slot.* = null;
        }
        c.absorb_len = 0;
    }

    pub fn runBlock(c: *Cache, f: *const dk.Funcs, s: Stream, key: BlockKey, step: BlockStep, pass: anytype) !void {
        if (!c.enabled or c.off or step.layers == 0 or step.layers > cfg.max_layers) return pass.run();
        for (c.block_keys[0..c.block_len], 0..) |k, i| if (std.meta.eql(k, key)) {
            const h = c.block_held[i] orelse return pass.run();
            _ = retargetBlock(h, h.exec.?, f, step) catch |err| {
                if (err == error.CudaContextLost) return err;
                c.off = true;
                std.log.warn("nemochonk dflash2 graphs: block retarget failed ({s}); running eagerly", .{@errorName(err)});
                return pass.run();
            };
            return h.exec.?.launchOn(s);
        };
        if (c.block_len >= max_block_entries) return pass.run();
        const h = try c.gpa.create(BlockHeld);
        h.* = .{};
        var kept = false;
        defer if (!kept) h.deinit(c.gpa);
        try cuda.graph.beginCapture(s, .thread_local);
        pass.run() catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        h.graph = try cuda.graph.endCapture(s);
        indexBlock(c.gpa, h.graph.?, f, step, h) catch |err| {
            if (err != error.DFlashGraphMismatch) return err;
            c.off = true;
            std.log.warn("nemochonk dflash2 graphs: block capture missed expected node plan; running eagerly", .{});
            return pass.run();
        };
        h.exec = h.graph.?.instantiate() catch |err| {
            if (err != error.GraphNotPermitted) return err;
            c.off = true;
            return pass.run();
        };
        try h.exec.?.upload(s);
        c.block_keys[c.block_len] = key;
        c.block_held[c.block_len] = h;
        c.block_len += 1;
        kept = true;
        try h.exec.?.launchOn(s);
    }

    pub fn runAbsorb(c: *Cache, f: *const dk.Funcs, s: Stream, key: AbsorbKey, step: AbsorbStep, pass: anytype) !void {
        if (!c.enabled or c.off or step.layers == 0 or step.layers > cfg.max_layers) return pass.run();
        for (c.absorb_keys[0..c.absorb_len], 0..) |k, i| if (std.meta.eql(k, key)) {
            const h = c.absorb_held[i] orelse return pass.run();
            _ = retargetAbsorb(h, h.exec.?, f, step) catch |err| {
                if (err == error.CudaContextLost) return err;
                c.off = true;
                std.log.warn("nemochonk dflash2 graphs: absorb retarget failed ({s}); running eagerly", .{@errorName(err)});
                return pass.run();
            };
            return h.exec.?.launchOn(s);
        };
        if (c.absorb_len >= max_absorb_entries) return pass.run();
        const h = try c.gpa.create(AbsorbHeld);
        h.* = .{};
        var kept = false;
        defer if (!kept) h.deinit(c.gpa);
        try cuda.graph.beginCapture(s, .thread_local);
        pass.run() catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        h.graph = try cuda.graph.endCapture(s);
        indexAbsorb(c.gpa, h.graph.?, f, step, h) catch |err| {
            if (err != error.DFlashGraphMismatch) return err;
            c.off = true;
            std.log.warn("nemochonk dflash2 graphs: absorb capture missed expected node plan; running eagerly", .{});
            return pass.run();
        };
        h.exec = h.graph.?.instantiate() catch |err| {
            if (err != error.GraphNotPermitted) return err;
            c.off = true;
            return pass.run();
        };
        try h.exec.?.upload(s);
        c.absorb_keys[c.absorb_len] = key;
        c.absorb_held[c.absorb_len] = h;
        c.absorb_len += 1;
        kept = true;
        try h.exec.?.launchOn(s);
    }
};

fn readVal(comptime T: type, params: ?[*]?*anyopaque, idx: usize) !T {
    const ps = params orelse return error.DFlashGraphMismatch;
    return @as(*align(1) const T, @ptrCast(ps[idx] orelse return error.DFlashGraphMismatch)).*;
}

fn bytesEql(a: anytype, b: @TypeOf(a)) bool {
    return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

fn sameGeometry(p: abi.KernelNodeParams, c: cuda.Config) bool {
    return p.grid_x == c.grid.x and p.grid_y == c.grid.y and p.grid_z == c.grid.z and
        p.block_x == c.block.x and p.block_y == c.block.y and p.block_z == c.block.z and p.shared_bytes == c.shared;
}

pub fn indexBlock(gpa: std.mem.Allocator, g: graph.Graph, f: *const dk.Funcs, st: BlockStep, h: *BlockHeld) !void {
    const all = try gpa.alloc(graph.Node, try g.nodeCount());
    defer gpa.free(all);
    h.layers = st.layers;
    h.tree_mode = st.tree_mode;
    const sel_fn = if (st.tree_mode) f.tree_walk.handle else f.walk.handle;
    var np: u32 = 0;
    var na: u32 = 0;
    var nm: u32 = 0;
    var ns: u32 = 0;
    for (try g.nodes(all)) |node| {
        var p: abi.KernelNodeParams = undefined;
        if (g.d.api.cuGraphKernelNodeGetParams_v2(node, &p) != abi.success) continue;
        if (p.func == f.prep.handle) {
            if (np >= st.layers) return error.DFlashGraphMismatch;
            const want = st.layer[np];
            const a = try readVal(dk.PrepArgs, p.params, 3);
            const kp = try readVal(u64, p.params, 5);
            const vp = try readVal(u64, p.params, 6);
            if (!sameGeometry(p, dk.prepConfig(want.prep)) or !bytesEql(a, want.prep) or kp != want.k.ptr or vp != want.v.ptr) {
                return error.DFlashGraphMismatch;
            }
            h.prep_node[np] = node;
            h.prep_static[np] = .{
                .x = .{ .ptr = try readVal(u64, p.params, 0) },
                .qw = .{ .ptr = try readVal(u64, p.params, 1) },
                .kw = .{ .ptr = try readVal(u64, p.params, 2) },
                .q = .{ .ptr = try readVal(u64, p.params, 4) },
            };
            h.prep_k[np] = kp;
            h.prep_v[np] = vp;
            h.prep_a[np] = a;
            h.prep_valid[np] = true;
            np += 1;
        } else if (p.func == f.attend.handle) {
            if (na >= st.layers) return error.DFlashGraphMismatch;
            const want = st.layer[na];
            const kp = try readVal(u64, p.params, 1);
            const vp = try readVal(u64, p.params, 2);
            const a = try readVal(dk.VecArgs, p.params, 3);
            if (!sameGeometry(p, dk.attendConfig(want.vec)) or !bytesEql(a, want.vec) or kp != want.k.ptr or vp != want.v.ptr) {
                return error.DFlashGraphMismatch;
            }
            h.attend_node[na] = node;
            h.attend_static[na] = .{
                .q = .{ .ptr = try readVal(u64, p.params, 0) },
                .pm = .{ .ptr = try readVal(u64, p.params, 4) },
                .pl = .{ .ptr = try readVal(u64, p.params, 5) },
                .po = .{ .ptr = try readVal(u64, p.params, 6) },
            };
            h.attend_k[na] = kp;
            h.attend_v[na] = vp;
            h.attend_a[na] = a;
            h.attend_valid[na] = true;
            na += 1;
        } else if (p.func == f.attend_merge.handle) {
            if (nm >= st.layers) return error.DFlashGraphMismatch;
            const want = st.layer[nm];
            const a = try readVal(dk.VecArgs, p.params, 3);
            if (!sameGeometry(p, dk.attendMergeConfig(want.vec)) or !bytesEql(a, want.vec)) return error.DFlashGraphMismatch;
            h.merge_node[nm] = node;
            h.merge_static[nm] = .{
                .pm = .{ .ptr = try readVal(u64, p.params, 0) },
                .pl = .{ .ptr = try readVal(u64, p.params, 1) },
                .po = .{ .ptr = try readVal(u64, p.params, 2) },
                .o = .{ .ptr = try readVal(u64, p.params, 4) },
            };
            h.merge_a[nm] = a;
            h.merge_valid[nm] = true;
            nm += 1;
        } else if (p.func == sel_fn) {
            if (ns != 0 or !sameGeometry(p, dk.walkConfig())) return error.DFlashGraphMismatch;
            h.sel_node = node;
            h.sel_static = .{
                .tval = .{ .ptr = try readVal(u64, p.params, 0) },
                .tid = .{ .ptr = try readVal(u64, p.params, 1) },
                .hid = .{ .ptr = try readVal(u64, p.params, 2) },
                .pred_cb = .{ .ptr = try readVal(u64, p.params, 3) },
                .succ_cb = .{ .ptr = try readVal(u64, p.params, 4) },
                .seq = .{ .ptr = try readVal(u64, p.params, 6) },
                .probs = .{ .ptr = try readVal(u64, p.params, 7) },
                .parents = if (st.tree_mode) .{ .ptr = try readVal(u64, p.params, 8) } else .{},
            };
            if (st.tree_mode) {
                const a = try readVal(dk.TreeWalkArgs, p.params, 5);
                if (!bytesEql(a, st.tree_walk)) return error.DFlashGraphMismatch;
                h.sel_tree = a;
            } else {
                const a = try readVal(dk.WalkArgs, p.params, 5);
                if (!bytesEql(a, st.walk)) return error.DFlashGraphMismatch;
                h.sel_walk = a;
            }
            h.sel_valid = true;
            ns = 1;
        }
    }
    if (np != st.layers or na != st.layers or nm != st.layers or ns != 1) return error.DFlashGraphMismatch;
}

pub fn retargetBlock(h: *BlockHeld, exec: graph.Exec, f: *const dk.Funcs, st: BlockStep) !usize {
    var changed: usize = 0;
    for (0..h.layers) |i| {
        const ls = st.layer[i];
        if (!h.prep_valid[i] or h.prep_k[i] != ls.k.ptr or h.prep_v[i] != ls.v.ptr or !bytesEql(h.prep_a[i], ls.prep)) {
            const s0 = h.prep_static[i];
            var a = dk.prepArgs(s0.x, s0.qw, s0.kw, s0.q, ls.k, ls.v, ls.prep);
            h.prep_valid[i] = false;
            try exec.setKernel(h.prep_node[i], f.prep, dk.prepConfig(ls.prep), &a);
            h.prep_k[i] = ls.k.ptr;
            h.prep_v[i] = ls.v.ptr;
            h.prep_a[i] = ls.prep;
            h.prep_valid[i] = true;
            changed += 1;
        }
        if (!h.attend_valid[i] or h.attend_k[i] != ls.k.ptr or h.attend_v[i] != ls.v.ptr or !bytesEql(h.attend_a[i], ls.vec)) {
            const s0 = h.attend_static[i];
            var a = dk.attendArgs(s0.q, ls.k, ls.v, s0.pm, s0.pl, s0.po, ls.vec);
            h.attend_valid[i] = false;
            try exec.setKernel(h.attend_node[i], f.attend, dk.attendConfig(ls.vec), &a);
            h.attend_k[i] = ls.k.ptr;
            h.attend_v[i] = ls.v.ptr;
            h.attend_a[i] = ls.vec;
            h.attend_valid[i] = true;
            changed += 1;
        }
        if (!h.merge_valid[i] or !bytesEql(h.merge_a[i], ls.vec)) {
            const s0 = h.merge_static[i];
            var a = dk.attendMergeArgs(s0.pm, s0.pl, s0.po, s0.o, ls.vec);
            h.merge_valid[i] = false;
            try exec.setKernel(h.merge_node[i], f.attend_merge, dk.attendMergeConfig(ls.vec), &a);
            h.merge_a[i] = ls.vec;
            h.merge_valid[i] = true;
            changed += 1;
        }
    }
    const ss = h.sel_static;
    if (h.tree_mode) {
        if (!h.sel_valid or !bytesEql(h.sel_tree, st.tree_walk)) {
            var a = dk.treeWalkArgs(ss.tval, ss.tid, ss.hid, ss.pred_cb, ss.succ_cb, ss.seq, ss.probs, ss.parents, st.tree_walk);
            h.sel_valid = false;
            try exec.setKernel(h.sel_node, f.tree_walk, dk.walkConfig(), &a);
            h.sel_tree = st.tree_walk;
            h.sel_valid = true;
            changed += 1;
        }
    } else {
        if (!h.sel_valid or !bytesEql(h.sel_walk, st.walk)) {
            var a = dk.walkArgs(ss.tval, ss.tid, ss.hid, ss.pred_cb, ss.succ_cb, ss.seq, ss.probs, st.walk);
            h.sel_valid = false;
            try exec.setKernel(h.sel_node, f.walk, dk.walkConfig(), &a);
            h.sel_walk = st.walk;
            h.sel_valid = true;
            changed += 1;
        }
    }
    return changed;
}

pub fn indexAbsorb(gpa: std.mem.Allocator, g: graph.Graph, f: *const dk.Funcs, st: AbsorbStep, h: *AbsorbHeld) !void {
    const all = try gpa.alloc(graph.Node, try g.nodeCount());
    defer gpa.free(all);
    h.layers = st.layers;
    h.fc_is_lbf11 = st.fc_is_lbf11;
    var fc_found = false;
    var np: u32 = 0;
    for (try g.nodes(all)) |node| {
        var p: abi.KernelNodeParams = undefined;
        if (g.d.api.cuGraphKernelNodeGetParams_v2(node, &p) != abi.success) continue;
        if (p.func == f.prep.handle) {
            if (np >= st.layers) return error.DFlashGraphMismatch;
            const want = st.layer[np];
            const a = try readVal(dk.PrepArgs, p.params, 3);
            const kp = try readVal(u64, p.params, 5);
            const vp = try readVal(u64, p.params, 6);
            if (!sameGeometry(p, dk.prepConfig(want.prep)) or !bytesEql(a, want.prep) or kp != want.k.ptr or vp != want.v.ptr) {
                return error.DFlashGraphMismatch;
            }
            h.prep_node[np] = node;
            h.prep_static[np] = .{
                .x = .{ .ptr = try readVal(u64, p.params, 0) },
                .qw = .{ .ptr = try readVal(u64, p.params, 1) },
                .kw = .{ .ptr = try readVal(u64, p.params, 2) },
                .q = .{ .ptr = try readVal(u64, p.params, 4) },
            };
            h.prep_k[np] = kp;
            h.prep_v[np] = vp;
            h.prep_a[np] = a;
            h.prep_valid[np] = true;
            np += 1;
        } else if (p.func == f.norm16.handle) {
            continue;
        } else {
            const x = try readVal(u64, p.params, 0);
            if (x != st.taps.ptr) continue;
            if (fc_found) return error.DFlashGraphMismatch;
            if (st.fc_is_lbf11) {
                const y = try readVal(u64, p.params, 5);
                const da = try readVal(kt.DenseArgs, p.params, 6);
                if (y != st.fc_y.ptr or !bytesEql(da, st.fc_da)) return error.DFlashGraphMismatch;
                h.fc_lbf11 = .{
                    .sm = try readVal(u64, p.params, 1),
                    .bp = try readVal(u64, p.params, 2),
                    .esc_off = try readVal(u64, p.params, 3),
                    .esc = try readVal(u64, p.params, 4),
                    .y = y,
                    .da = da,
                    .e_base = try readVal(u32, p.params, 7),
                };
            } else {
                const y = try readVal(u64, p.params, 2);
                const da = try readVal(kt.DenseArgs, p.params, 3);
                if (y != st.fc_y.ptr or !bytesEql(da, st.fc_da)) return error.DFlashGraphMismatch;
                h.fc_bf16 = .{ .w = try readVal(u64, p.params, 1), .y = y, .da = da };
            }
            h.fc_node = node;
            h.fc_func = .{ .d = g.d, .handle = p.func };
            h.fc_cfg = .{
                .grid = .{ .x = p.grid_x, .y = p.grid_y, .z = p.grid_z },
                .block = .{ .x = p.block_x, .y = p.block_y, .z = p.block_z },
                .shared = p.shared_bytes,
            };
            h.fc_x = x;
            h.fc_valid = true;
            fc_found = true;
        }
    }
    if (!fc_found or np != st.layers) return error.DFlashGraphMismatch;
}

pub fn retargetAbsorb(h: *AbsorbHeld, exec: graph.Exec, f: *const dk.Funcs, st: AbsorbStep) !usize {
    var changed: usize = 0;
    if (!h.fc_valid or h.fc_x != st.taps.ptr) {
        var a = cuda.Args{};
        a.add(st.taps.ptr);
        if (h.fc_is_lbf11) {
            a.add(h.fc_lbf11.sm);
            a.add(h.fc_lbf11.bp);
            a.add(h.fc_lbf11.esc_off);
            a.add(h.fc_lbf11.esc);
            a.add(h.fc_lbf11.y);
            a.add(h.fc_lbf11.da);
            a.add(h.fc_lbf11.e_base);
        } else {
            a.add(h.fc_bf16.w);
            a.add(h.fc_bf16.y);
            a.add(h.fc_bf16.da);
        }
        h.fc_valid = false;
        try exec.setKernel(h.fc_node, h.fc_func, h.fc_cfg, &a);
        h.fc_x = st.taps.ptr;
        h.fc_valid = true;
        changed += 1;
    }
    for (0..h.layers) |i| {
        const ls = st.layer[i];
        if (!h.prep_valid[i] or h.prep_k[i] != ls.k.ptr or h.prep_v[i] != ls.v.ptr or !bytesEql(h.prep_a[i], ls.prep)) {
            const s0 = h.prep_static[i];
            var a = dk.prepArgs(s0.x, s0.qw, s0.kw, s0.q, ls.k, ls.v, ls.prep);
            h.prep_valid[i] = false;
            try exec.setKernel(h.prep_node[i], f.prep, dk.prepConfig(ls.prep), &a);
            h.prep_k[i] = ls.k.ptr;
            h.prep_v[i] = ls.v.ptr;
            h.prep_a[i] = ls.prep;
            h.prep_valid[i] = true;
            changed += 1;
        }
    }
    return changed;
}
