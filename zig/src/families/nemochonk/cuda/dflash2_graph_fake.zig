//! Recording CUDA driver and fake kernel helpers for NemoChonk DFlash2 graph tests (no GPU).
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const kt = @import("kernel_types.zig");
const cfg = @import("dflash2_config.zig");
const dk = @import("dflash2_kernels.zig");
const dg = @import("dflash2_graphs.zig");
const st = @import("dflash2_state.zig");

pub const Launch = struct {
    func: abi.Function = null,
    grid: [3]c_uint = .{ 0, 0, 0 },
    block: [3]c_uint = .{ 0, 0, 0 },
    shared: c_uint = 0,
    len: usize = 0,
    bytes: [128]u8 = @splat(0),

    pub fn eql(a: Launch, b: Launch) bool {
        return a.func == b.func and std.mem.eql(c_uint, &a.grid, &b.grid) and std.mem.eql(c_uint, &a.block, &b.block) and
            a.shared == b.shared and std.mem.eql(u8, a.bytes[0..a.len], b.bytes[0..b.len]);
    }
};

pub const h_embed: usize = 0x201;
pub const h_norm: usize = 0x202;
pub const h_norm16: usize = 0x203;
pub const h_conv: usize = 0x204;
pub const h_conv_norm: usize = 0x205;
pub const h_prep: usize = 0x206;
pub const h_attend: usize = 0x207;
pub const h_merge: usize = 0x208;
pub const h_silu: usize = 0x209;
pub const h_topk_part: usize = 0x20A;
pub const h_topk_join: usize = 0x20B;
pub const h_walk: usize = 0x20C;
pub const h_tree_walk: usize = 0x20D;
pub const h_lbf11_mma: usize = 0x20E;
pub const h_lbf11_gemv: usize = 0x20F;
pub const h_bf16_gemv: usize = 0x210;

fn arity(f: abi.Function) []const usize {
    return switch (@intFromPtr(f)) {
        h_embed => &.{ 8, 8, 8, 4, @sizeOf(dk.NormArgs), 8 },
        h_norm => &.{ 8, 8, 8, @sizeOf(dk.NormArgs), 8 },
        h_norm16 => &.{ 8, 8, @sizeOf(dk.NormArgs), 8 },
        h_conv => &.{ 8, 8, 8, @sizeOf(dk.ConvArgs), 8 },
        h_conv_norm => &.{ 8, 8, 8, 8, 8, @sizeOf(dk.ConvNormArgs), 8 },
        h_prep => &.{ 8, 8, 8, @sizeOf(dk.PrepArgs), 8, 8, 8 },
        h_attend => &.{ 8, 8, 8, @sizeOf(dk.VecArgs), 8, 8, 8 },
        h_merge => &.{ 8, 8, 8, @sizeOf(dk.VecArgs), 8 },
        h_silu => &.{ 8, @sizeOf(dk.ActArgs), 8 },
        h_topk_part => &.{ 8, @sizeOf(dk.TopkArgs), 8, 8, 8 },
        h_topk_join => &.{ 8, 8, @sizeOf(dk.TopkArgs), 8, 8 },
        h_walk => &.{ 8, 8, 8, 8, 8, @sizeOf(dk.WalkArgs), 8, 8 },
        h_tree_walk => &.{ 8, 8, 8, 8, 8, @sizeOf(dk.TreeWalkArgs), 8, 8, 8 },
        h_lbf11_mma, h_lbf11_gemv => &.{ 8, 8, 8, 8, 8, 8, @sizeOf(kt.DenseArgs), 4 },
        h_bf16_gemv => &.{ 8, 8, 8, @sizeOf(kt.DenseArgs) },
        else => @panic("unknown fake dflash2 kernel"),
    };
}

fn record(f: abi.Function, g: [3]c_uint, b: [3]c_uint, sh: c_uint, params: ?[*]?*anyopaque) Launch {
    var l = Launch{ .func = f, .grid = g, .block = b, .shared = sh };
    for (arity(f), 0..) |sz, i| {
        const src: [*]const u8 = @ptrCast(params.?[i].?);
        @memcpy(l.bytes[l.len..][0..sz], src[0..sz]);
        l.len += sz;
    }
    return l;
}

const Node = struct { kernel: bool, l: Launch = .{}, ptrs: [10]?*anyopaque = @splat(null) };
const GraphSlot = struct { live: bool = false, n: usize = 0, nodes: [256]Node = undefined };
const ExecSlot = struct { live: bool = false, src: usize = 0, n: usize = 0, ids: [256]usize = undefined, l: [256]Launch = undefined };
const invalid_handle: abi.Result = 400;

pub const Fake = struct {
    pub var drv: cuda.Driver = undefined;
    pub var capturing = false;
    pub var foreign = false;
    var graphs: [16]GraphSlot = @splat(.{});
    var execs: [16]ExecSlot = @splat(.{});
    pub var dev: [256]Launch = undefined;
    pub var dev_len: usize = 0;
    pub var eager_launches: usize = 0;
    pub var graph_launches: usize = 0;
    pub var sets: usize = 0;
    pub var graphs_made: usize = 0;
    pub var graphs_destroyed: usize = 0;
    pub var execs_made: usize = 0;
    pub var execs_destroyed: usize = 0;
    pub var stale_uses: usize = 0;
    pub var double_destroys: usize = 0;
    pub var destroyed: [64]u8 = undefined;
    pub var destroyed_len: usize = 0;
    pub var instantiate_result: abi.Result = 0;
    pub var set_result: abi.Result = 0;

    pub fn install() void {
        capturing = false;
        foreign = false;
        graphs = @splat(.{});
        execs = @splat(.{});
        dev_len = 0;
        eager_launches = 0;
        graph_launches = 0;
        sets = 0;
        graphs_made = 0;
        graphs_destroyed = 0;
        execs_made = 0;
        execs_destroyed = 0;
        stale_uses = 0;
        double_destroys = 0;
        destroyed_len = 0;
        instantiate_result = 0;
        set_result = 0;
        drv = undefined;
        drv.func_name = null;
        drv.api.cuLaunchKernel = launch;
        drv.api.cuStreamBeginCapture_v2 = begin;
        drv.api.cuStreamEndCapture = end;
        drv.api.cuStreamIsCapturing = status;
        drv.api.cuGraphGetNodes = getNodes;
        drv.api.cuGraphKernelNodeGetParams_v2 = getParams;
        drv.api.cuGraphInstantiateWithFlags = instantiate;
        drv.api.cuGraphUpload = upload;
        drv.api.cuGraphLaunch = graphLaunch;
        drv.api.cuGraphExecKernelNodeSetParams_v2 = setParams;
        drv.api.cuGraphExecDestroy = execDestroy;
        drv.api.cuGraphDestroy = graphDestroy;
        drv.api.cuGetErrorName = noText;
        drv.api.cuGetErrorString = noText;
    }

    fn noText(_: abi.Result, _: *?[*:0]const u8) callconv(.c) abi.Result {
        return 1;
    }
    fn push(l: Launch) void {
        dev[dev_len] = l;
        dev_len += 1;
    }
    fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, sh: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const l = record(f, .{ gx, gy, gz }, .{ bx, by, bz }, sh, params);
        if (!capturing) {
            eager_launches += 1;
            push(l);
            return 0;
        }
        const g = &graphs[graphs_made];
        if (foreign) {
            g.nodes[g.n] = .{ .kernel = false };
            g.n += 1;
        }
        g.nodes[g.n] = .{ .kernel = true, .l = l };
        const nd = &g.nodes[g.n];
        var off: usize = 0;
        for (arity(f), 0..) |sz, i| {
            nd.ptrs[i] = &nd.l.bytes[off];
            off += sz;
        }
        g.n += 1;
        return 0;
    }
    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        capturing = true;
        graphs[graphs_made] = .{};
        return 0;
    }
    fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
        capturing = false;
        graphs[graphs_made].live = true;
        out.* = @ptrFromInt(0x6001 + graphs_made);
        graphs_made += 1;
        return 0;
    }
    fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
        s.* = if (capturing) .active else .none;
        return 0;
    }
    fn graphOf(g: abi.Graph) ?usize {
        const gi = @intFromPtr(g) -% 0x6001;
        if (gi < graphs_made and graphs[gi].live) return gi;
        stale_uses += 1;
        return null;
    }
    fn nodeOf(node: abi.GraphNode) ?struct { gi: usize, i: usize } {
        const v = @intFromPtr(node);
        const gi = (v >> 16) -% 1;
        const i = (v & 0xffff) -% 1;
        if (gi >= graphs_made or !graphs[gi].live or i >= graphs[gi].n) {
            stale_uses += 1;
            return null;
        }
        return .{ .gi = gi, .i = i };
    }
    fn getNodes(g: abi.Graph, out: ?[*]abi.GraphNode, n: *usize) callconv(.c) abi.Result {
        const gi = graphOf(g) orelse return invalid_handle;
        if (out) |o| {
            const m = @min(n.*, graphs[gi].n);
            for (0..m) |i| o[i] = @ptrFromInt(((gi + 1) << 16) | (i + 1));
            n.* = m;
        } else n.* = graphs[gi].n;
        return 0;
    }
    fn getParams(node: abi.GraphNode, p: *abi.KernelNodeParams) callconv(.c) abi.Result {
        const at = nodeOf(node) orelse return invalid_handle;
        const nd = &graphs[at.gi].nodes[at.i];
        if (!nd.kernel) return 1;
        const l = nd.l;
        p.* = .{
            .func = l.func,
            .grid_x = l.grid[0],
            .grid_y = l.grid[1],
            .grid_z = l.grid[2],
            .block_x = l.block[0],
            .block_y = l.block[1],
            .block_z = l.block[2],
            .shared_bytes = l.shared,
            .params = &nd.ptrs,
            .extra = null,
        };
        return 0;
    }
    fn instantiate(out: *abi.GraphExec, g: abi.Graph, _: u64) callconv(.c) abi.Result {
        if (instantiate_result != 0) return instantiate_result;
        const gi = graphOf(g) orelse return invalid_handle;
        const e = &execs[execs_made];
        e.* = .{ .live = true, .src = gi };
        for (graphs[gi].nodes[0..graphs[gi].n], 0..) |nd, i| if (nd.kernel) {
            e.ids[e.n] = i;
            e.l[e.n] = nd.l;
            e.n += 1;
        };
        out.* = @ptrFromInt(0x7001 + execs_made);
        execs_made += 1;
        return 0;
    }
    fn slot(e: abi.GraphExec) ?*ExecSlot {
        const si = @intFromPtr(e) -% 0x7001;
        if (si < execs_made and execs[si].live) return &execs[si];
        stale_uses += 1;
        return null;
    }
    fn upload(e: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        _ = slot(e) orelse return invalid_handle;
        return 0;
    }
    fn graphLaunch(e: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        const x = slot(e) orelse return invalid_handle;
        graph_launches += 1;
        for (x.l[0..x.n]) |l| push(l);
        return 0;
    }
    fn setParams(e: abi.GraphExec, node: abi.GraphNode, p: *const abi.KernelNodeParams) callconv(.c) abi.Result {
        const x = slot(e) orelse return invalid_handle;
        const at = nodeOf(node) orelse return invalid_handle;
        if (at.gi != x.src) return invalid_handle;
        if (set_result != 0) return set_result;
        for (x.ids[0..x.n], 0..) |nid, j| if (nid == at.i) {
            x.l[j] = record(p.func, .{ p.grid_x, p.grid_y, p.grid_z }, .{ p.block_x, p.block_y, p.block_z }, p.shared_bytes, p.params);
            sets += 1;
            return 0;
        };
        return 1;
    }
    fn noteDestroy(ch: u8) void {
        if (destroyed_len < destroyed.len) destroyed[destroyed_len] = ch;
        destroyed_len += 1;
    }
    fn execDestroy(e: abi.GraphExec) callconv(.c) abi.Result {
        const x = slot(e) orelse {
            double_destroys += 1;
            return invalid_handle;
        };
        x.live = false;
        execs_destroyed += 1;
        noteDestroy('e');
        return 0;
    }
    fn graphDestroy(g: abi.Graph) callconv(.c) abi.Result {
        const gi = graphOf(g) orelse {
            double_destroys += 1;
            return invalid_handle;
        };
        graphs[gi].live = false;
        graphs_destroyed += 1;
        noteDestroy('g');
        return 0;
    }
};

pub fn fnAt(h: usize) cuda.Function {
    return .{ .d = &Fake.drv, .handle = @ptrFromInt(h) };
}

pub fn stream() cuda.Stream {
    return .{ .d = &Fake.drv, .handle = @ptrFromInt(0x5001) };
}

pub fn fakeFuncs() dk.Funcs {
    return .{
        .tap = fnAt(h_embed),
        .embed = fnAt(h_embed),
        .norm = fnAt(h_norm),
        .norm16 = fnAt(h_norm16),
        .conv = fnAt(h_conv),
        .conv_add_norm = fnAt(h_conv_norm),
        .prep = fnAt(h_prep),
        .attend = fnAt(h_attend),
        .attend_merge = fnAt(h_merge),
        .silu = fnAt(h_silu),
        .topk32_part = fnAt(h_topk_part),
        .topk32_join = fnAt(h_topk_join),
        .walk = fnAt(h_walk),
        .tree_walk = fnAt(h_tree_walk),
    };
}

pub const FakeDenseK = struct {
    lbf11: struct { mma_bf16: cuda.Function, mma_f32: cuda.Function },
    fallback_calls: *usize,

    pub fn denseMat(k: *const FakeDenseK, s: cuda.Stream, x: kt.Ref, w: kt.DenseWeight, y: kt.Ref, _: ?kt.Ref, _: bool, da: kt.DenseArgs) !void {
        k.fallback_calls.* += 1;
        var a = cuda.Args{};
        a.add(x.ptr);
        switch (w) {
            .lbf11 => |p| {
                a.add(p.sm.ptr);
                a.add(p.bp.ptr);
                a.add(p.esc_off.ptr);
                a.add(p.esc.ptr);
                a.add(y.ptr);
                a.add(da);
                a.add(p.e_base);
                try cuda.launch.launch(fnAt(h_lbf11_gemv), .{ .grid = .{ .x = (da.N + 3) / 4 }, .block = .{ .x = 128 } }, s, &a);
            },
            .bf16 => |p| {
                a.add(p.w.ptr);
                a.add(y.ptr);
                a.add(da);
                try cuda.launch.launch(fnAt(h_bf16_gemv), .{ .grid = .{ .x = (da.N + 3) / 4 }, .block = .{ .x = 128 } }, s, &a);
            },
            .exl3 => return error.UnsupportedExl3DenseDispatch,
        }
    }
};

pub fn testConfig() cfg.Config {
    var c = cfg.Config{
        .layers = 5,
        .heads = 24,
        .kv_heads = 8,
        .hidden = 3072,
        .ffn = 12288,
        .vocab = 262144,
        .block = 16,
        .mask = 999,
        .top = 32,
        .rank = 256,
        .conv = 4,
        .group = 16,
        .tap_count = 5,
        .window = 4096,
        .eps = 1e-6,
        .theta = 10000.0,
        .softcap = 30.0,
    };
    c.global[4] = true;
    return c;
}

pub fn testLane(base: u64, from: u64) st.Lane {
    var l = st.Lane{ .layers = 5, .made = true, .from = from };
    for (0..5) |i| {
        l.k[i] = .{ .ptr = base + @as(u64, i) * 0x200_0000 };
        l.v[i] = .{ .ptr = base + @as(u64, i) * 0x200_0000 + 0x100_0000 };
    }
    return l;
}

pub fn makeBlockStep(c: *const cfg.Config, l: *const st.Lane, anchor: u64, tree_mode: bool, inv_t: f32, rb: u32, db: u32) dg.BlockStep {
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const stride = qw + 2 * kvw;
    const hi = anchor + c.block;
    var step = dg.BlockStep{ .layers = c.layers, .tree_mode = tree_mode };
    for (0..c.layers) |i| {
        const span = c.span(i);
        const lo = @max((anchor + 1) -| span, l.from);
        const first = lo / st.key_block;
        const blocks = (hi - 1) / st.key_block - first + 1;
        step.layer[i] = .{
            .k = l.k[i],
            .v = l.v[i],
            .prep = .{
                .rows = c.block,
                .heads = c.heads,
                .kv_heads = c.kv_heads,
                .pos0 = @intCast(anchor),
                .stride = stride,
                .q_off = 0,
                .k_off = qw,
                .v_off = qw + kvw,
                .ring = c.ring(i),
                .rope = @intFromBool(c.rope[i]),
                .eps = c.eps,
                .theta = c.theta,
            },
            .vec = .{
                .rows = c.block,
                .pos0 = @intCast(anchor),
                .heads = c.heads,
                .groups = c.kv_heads,
                .blocks = @intCast(blocks),
                .chunk = st.key_block,
                .first = @intCast(first),
                .scale = 1.0 / @sqrt(@as(f32, cfg.head_dim)),
                .hi = @intCast(hi),
                .window = span,
                .ring = c.ring(i),
                .floor = @intCast(l.from),
            },
        };
    }
    if (tree_mode) {
        step.tree_walk = .{
            .slots = 15,
            .rank = c.rank,
            .top = c.top,
            .vocab = c.vocab,
            .max_nodes = 15,
            .root_branch = rb,
            .deep_branch = db,
            .softcap = c.softcap,
            .inv_t = inv_t,
            .min_prob = 0.01,
        };
    } else {
        step.walk = .{
            .slots = 15,
            .rank = c.rank,
            .top = c.top,
            .vocab = c.vocab,
            .softcap = c.softcap,
            .inv_t = inv_t,
        };
    }
    return step;
}
