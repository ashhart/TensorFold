//! Host emulator for DFlash-2 passes: a kernel's output rows hash the row bytes, weights and settings they depend on.
const std = @import("std");
const cuda = @import("cuda");
const lt_mod = @import("cuda_fake_lt_test.zig");
const TreeParams = @import("cuda_tree.zig").TreeParams;
const t = std.testing;

/// Kernels by their real argument order, plus the captured device copy and cuBLASLt call.
pub const Id = enum(usize) { embed = 1, norm, ring, prep, finish, attn, topk1, topk2, walk, tree_walk, swiglu, lane, lane_f32, many, copy, gemm };

/// qmmf.cu's ManyParts, as the grouped launch passes it.
const Parts = extern struct { p: [4]extern struct { codes: u64, scales: u64, out: u64, scale: f32, n: i32, npad: i32, tiles: i32 }, count: i32 };

/// One launch's arguments, by `signature`; `many`: x, rows, k, ldx, parts, six a part (see launch), then the K slices.
pub const Op = struct { id: Id, grid: [2]u32 = .{ 1, 1 }, a: [18]u64 = @splat(0) };

/// p u64, l i64, i i32, f f32 bits.
fn signature(id: Id) []const u8 {
    return switch (id) {
        .embed => "pppfpi",
        .norm => "pippifii",
        .ring => "ppppppppiiiiiiff",
        .prep => "ppppiiiii",
        .finish => "ppppiiiiipi",
        .attn => "pppppiiiiiif",
        .topk1 => "pppiiiff",
        .topk2 => "ppppiii",
        .walk => "pppppppiiii",
        .tree_walk => "pppppppppiiii",
        .swiglu => "pppli",
        .lane, .lane_f32 => "pppfppiiiiiii",
        .many, .copy, .gemm => unreachable,
    };
}

/// Arguments every output row depends on: weights, shapes and settings, not the buffers, slots or row count of a call.
fn fixed(id: Id) []const u8 {
    return switch (id) {
        .embed => &.{ 1, 2, 3, 5 },
        .norm => &.{ 1, 2, 4, 5, 6, 7 },
        .ring => &.{ 3, 4, 9, 10, 12, 13, 14, 15 },
        .prep => &.{ 2, 5, 6, 7, 8 },
        .finish => &.{ 3, 5, 6, 7, 8, 9, 10 },
        .attn => &.{ 6, 7, 9, 10, 11 },
        .topk1 => &.{ 3, 5, 6, 7 },
        .topk2 => &.{ 5, 6 },
        .walk => &.{ 3, 4, 8, 9, 10 },
        .tree_walk => &.{ 3, 4, 10, 11, 12 },
        .swiglu => &.{4},
        .lane, .lane_f32, .many, .copy, .gemm => &.{},
    };
}

/// A fault planted in every launch that matches it.
pub const Fault = union(enum) {
    none,
    /// Both convolutions run across the two blocks.
    conv_across,
    /// Launches given address `from` read or write `to` instead.
    alias: struct { from: u64, to: u64 },
    /// Launches given either address use the other.
    swap: [2]u64,
    /// Uploads to this address never land.
    lost: u64,
    /// Launches for ring slot `from` that read queries `q` use slot `to`.
    slot: struct { q: u64, from: u64, to: u64 },
    /// Either walk that writes drafts to `out` also flips a bit of the byte at `to`.
    stray: struct { out: u64, to: u64 },
};

const Graph = std.ArrayList(Op);

pub const Gpu = struct {
    gpa: std.mem.Allocator,
    drv: cuda.Driver,
    cublas: *lt_mod.FakeCublas,
    allocs: std.ArrayList([]align(16) u8) = .empty,
    /// Where the shared pass's buffers start inside their one allocation; no access may cross from one into the next.
    starts: []const u64 = &.{},
    recording: ?Graph = null,
    live_graphs: usize = 0,
    /// Launches run or recorded since the last reset, replays not included.
    log: std.ArrayList(Op) = .empty,
    fault: Fault = .none,
    /// Whether instantiating a graph is not permitted (800); and, counted down, from which launch on kernels fail.
    refuse_graphs: bool = false,
    fail_after: ?usize = null,
    refuse_alloc: bool = false,
    /// Host copies and waits while a stream captures, and cuBLASLt outputs other than BF16.
    illegal: usize = 0,

    var active: ?*Gpu = null;

    pub fn init(gpa: std.mem.Allocator) !*Gpu {
        const g = try gpa.create(Gpu);
        errdefer gpa.destroy(g);
        g.* = .{ .gpa = gpa, .drv = undefined, .cublas = try lt_mod.FakeCublas.init(gpa) };
        g.cublas.lib.api.cublasLtMatmul = matmul;
        g.drv.func_name = null;
        const api = &g.drv.api;
        api.cuMemAlloc_v2 = alloc;
        api.cuMemFree_v2 = free;
        api.cuMemcpyHtoDAsync_v2 = upload;
        api.cuMemcpyHtoD_v2 = uploadNow;
        api.cuMemcpyDtoH_v2 = download;
        api.cuMemcpyDtoDAsync_v2 = copy;
        api.cuStreamSynchronize = sync;
        api.cuStreamBeginCapture_v2 = begin;
        api.cuStreamEndCapture = end;
        api.cuStreamIsCapturing = status;
        api.cuGraphInstantiateWithFlags = instantiate;
        api.cuGraphLaunch = replay;
        api.cuGraphDestroy = destroy;
        api.cuGraphExecDestroy = destroyExec;
        api.cuCtxGetDevice = device;
        api.cuDeviceGetAttribute = attribute;
        api.cuLaunchKernel = launch;
        api.cuGetErrorName = errorText;
        api.cuGetErrorString = errorText;
        active = g;
        return g;
    }

    /// Frees everything and fails if a graph or buffer outlived its owner, or an access was illegal.
    pub fn close(g: *Gpu) !void {
        cuda.download_stage.closeDriver(&g.drv);
        const left = .{ g.allocs.items.len, g.live_graphs, g.illegal, g.recording != null };
        for (g.allocs.items) |b| g.gpa.free(b);
        g.allocs.deinit(g.gpa);
        g.log.deinit(g.gpa);
        g.cublas.deinit();
        active = null;
        g.gpa.destroy(g);
        try t.expectEqual(.{ @as(usize, 0), @as(usize, 0), @as(usize, 0), false }, left);
    }

    pub fn function(g: *Gpu, id: Id) cuda.Function {
        return .{ .d = &g.drv, .handle = @ptrFromInt(@backingInt(id)) };
    }

    pub fn stream(g: *Gpu) cuda.Stream {
        return .{ .d = &g.drv, .handle = @ptrFromInt(1) };
    }

    /// `n` elements at `addr`, which must lie inside one live buffer.
    pub fn span(g: *Gpu, comptime T: type, addr: u64, n: usize) []T {
        const bytes = n * @sizeOf(T);
        for (g.starts) |p| if (addr < p and p < addr + bytes) std.debug.panic("stray access: {d} bytes across a buffer's end", .{bytes});
        for (g.allocs.items) |b| {
            const base = @intFromPtr(b.ptr);
            if (addr >= base and addr + bytes <= base + b.len) return @as([*]T, @ptrFromInt(@as(usize, @intCast(addr))))[0..n];
        }
        std.debug.panic("stray access: {d} bytes outside every buffer", .{bytes});
    }

    fn submit(g: *Gpu, given: Op) cuda.abi.Result {
        if (g.fail_after) |*left| {
            // not ready is the one result a kernel launch reports without an error log
            if (left.* == 0 and given.id != .gemm and given.id != .copy) return 600;
            left.* -|= 1;
        }
        g.log.append(g.gpa, given) catch return 2;
        if (g.recording) |*r| r.append(g.gpa, given) catch return 2 else g.execute(given);
        return 0;
    }

    fn planted(g: *const Gpu, given: Op) Op {
        var op = given;
        switch (g.fault) {
            .none, .stray, .lost => {},
            .conv_across => if (op.id == .prep or op.id == .finish) {
                op.a[6] = op.a[4];
            },
            .alias => |x| for (&op.a) |*v| {
                if (v.* == x.from) v.* = x.to;
            },
            .swap => |x| for (&op.a) |*v| {
                if (v.* == x[0]) v.* = x[1] else if (v.* == x[1]) v.* = x[0];
            },
            .slot => |x| {
                const i: usize = if (op.id == .ring) 11 else if (op.id == .attn) 8 else return op;
                if (op.a[0] == x.q and op.a[i] == x.from) op.a[i] = x.to;
            },
        }
        return op;
    }

    fn execute(g: *Gpu, given: Op) void {
        const op = g.planted(given);
        const a = op.a;
        const seed = salt(op);
        switch (op.id) {
            .copy => @memcpy(g.span(u8, a[0], a[2]), g.span(u8, a[1], a[2])),
            .embed => for (g.span(u32, a[0], op.grid[0]), 0..) |id, r| {
                fill(u16, g.row(u16, a[4], r, a[5]), hash(seed, std.mem.asBytes(&id)));
            },
            .norm => for (0..op.grid[0]) |r| {
                const d = hash(seed, g.rowBytes(a[0], r, a[4]));
                fill(u16, g.row(u16, a[3], r, a[4]), d);
            },
            // cuBLASLt: weight a0, input a1, output a2, rows a3, n a4, k a5; its bits may change with the row count
            .gemm => for (0..a[3]) |r| {
                fill(u16, g.row(u16, a[2], r, a[4]), hash(a[0] ^ (a[3] << 48), g.rowBytes(a[1], r, a[5])));
            },
            // the NVFP4 lane: K slices come from the weight's shape, so a row's bits never see the row count (a6)
            .lane, .lane_f32 => for (0..a[6]) |r| {
                const d = hash(member(a[1], a[2], a[3], a[7], a[8], a[9], a[10]), std.mem.sliceAsBytes(g.span(u16, a[0] + r * a[11] * 2, a[8])));
                if (op.id == .lane) fill(u16, g.row(u16, a[4], r, a[7]), d) else fill(u32, g.row(u32, a[4], r, a[7]), d);
            },
            // the grouped lane: each part's rows have the bits of its own call
            .many => for (0..a[4]) |p| for (0..a[1]) |r| {
                const part = a[5 + 6 * p ..][0..6];
                fill(u16, g.row(u16, part[1], r, part[2]), hash(member(part[0], part[3], part[4], part[2], a[2], a[17], part[5]), std.mem.sliceAsBytes(g.span(u16, a[0] + r * a[3] * 2, a[2]))));
            },
            .prep => for (0..a[4]) |r| {
                fill(u16, g.row(u16, a[3], r, a[5]), g.conv(a[0], a[1], seed, a, r, 0));
            },
            .finish => for (0..a[4]) |r| {
                const res = g.row(u16, a[0], r, a[5]);
                fill(u16, res, hash(g.conv(a[1], a[2], seed, a, r, 1), std.mem.sliceAsBytes(res)));
            },
            .swiglu => {
                const n = a[3];
                for (g.span(u16, a[0], n), g.span(u16, a[1], n), g.span(u16, a[2], n)) |x, y, *out| out.* = @truncate(hash(seed +% x, std.mem.asBytes(&y)));
            },
            .ring => g.ring(op),
            .attn => {
                const pos0 = g.span(i64, a[4], 1)[0];
                for (0..a[5]) |r| {
                    const p = pos0 + @as(i64, @intCast(r));
                    const window: i64 = @intCast(a[9]);
                    var d = hash(seed ^ @as(u64, @bitCast(p)), g.rowBytes(a[0], r, a[6] * 128));
                    var i = @max(0, p + 1 - window);
                    while (i < pos0 + @as(i64, @intCast(a[5]))) : (i += 1) {
                        for (a[1..3]) |cache| d = hash(d, g.rowBytes(cache, ringRow(a[8], a[10], i), a[7] * 128));
                    }
                    fill(u16, g.row(u16, a[3], r, a[6] * 128), d);
                }
            },
            .topk1 => for (0..a[4]) |r| {
                const d = hash(seed, std.mem.sliceAsBytes(g.row(u32, a[0], r, a[3])));
                for (a[1..3], 1..) |out, s| fill(u32, g.row(u32, out, r, a[5] * 16), d +% s);
            },
            .topk2 => for (0..a[4]) |r| {
                var d = seed;
                for (a[0..2]) |in| d = hash(d, std.mem.sliceAsBytes(g.row(u32, in, r, a[5])));
                for (a[2..4], 1..) |out, s| fill(u32, g.row(u32, out, r, a[6]), d +% s);
            },
            .tree_walk => {
                if (g.fault == .stray and a[7] == g.fault.stray.out) g.span(u8, g.fault.stray.to, 1)[0] ^= 1;
                const pr = g.span(TreeParams, a[6], 1)[0];
                var d = hash(seed ^ g.span(u32, a[5], 1)[0], std.mem.asBytes(&pr));
                for (0..a[9]) |e| {
                    d = hash(d, g.rowBytes(a[2], e, a[10]));
                    for (a[0..2]) |in| d = hash(d, std.mem.sliceAsBytes(g.row(u32, in, e, a[11])));
                }
                const most: u64 = @min(a[9], @as(u64, @intCast(@max(pr.max_nodes, 0))));
                const n = if (most == 0 or d % 5 == 0) 0 else 1 + d / 5 % most;
                const parents = g.span(i32, a[8], 16);
                for (g.span(u32, a[7], a[9])[0..n], parents[0..n], 0..) |*tok, *q, i| {
                    const x = hash(d, std.mem.asBytes(&i));
                    tok.* = @intCast(x % a[12]);
                    q.* = @as(i32, @intCast((x >> 32) % (i + 1))) - 1;
                }
                parents[15] = @intCast(n);
            },
            .walk => {
                if (g.fault == .stray and a[6] == g.fault.stray.out) g.span(u8, g.fault.stray.to, 1)[0] ^= 1;
                var prev = g.span(u32, a[5], 1)[0];
                for (g.span(u32, a[6], a[7]), 0..) |*out, e| {
                    var d = hash(seed ^ prev, g.rowBytes(a[2], e, a[8]));
                    for (a[0..2]) |in| d = hash(d, std.mem.sliceAsBytes(g.row(u32, in, e, a[9])));
                    prev = @intCast(d % a[10]);
                    out.* = prev;
                }
            },
        }
    }

    /// conv_prep (side 0) and conv_finish_add (side 1): rows r..r-taps+1, never past the row's own block start.
    fn conv(g: *Gpu, x: u64, dyn: u64, seed: u64, a: [18]u64, r: usize, side: usize) u64 {
        const width, const blk, const groups, const taps = .{ a[5], a[6], a[7], a[8] };
        var d: u64 = seed +% side;
        for (0..taps) |tap| {
            if (r % blk < tap) break;
            d = hash(d, g.rowBytes(x, r - tap, width));
            const at = r * 2 * taps * groups + (side * taps + tap) * groups;
            d = hash(d, std.mem.sliceAsBytes(g.span(u16, dyn + at * 2, groups)));
        }
        return d;
    }

    /// qk_norm_rope_kv: mode 1 takes one base position and rotates q too, mode 0 a position a row.
    fn ring(g: *Gpu, op: Op) void {
        const a = op.a;
        const seed = salt(op);
        for (0..a[8]) |r| {
            const block = a[13] == 1;
            const pos = if (block) g.span(i64, a[7], 1)[0] + @as(i64, @intCast(r)) else g.span(i64, a[7], a[8])[r];
            if (block) {
                const q = g.row(u16, a[0], r, a[9] * 128);
                fill(u16, q, hash(seed ^ @as(u64, @bitCast(pos)), std.mem.sliceAsBytes(q)));
            }
            const at = ringRow(a[11], a[12], pos);
            const kv = a[10] * 128;
            fill(u16, g.row(u16, a[5], at, kv), hash(seed +% 1 ^ @as(u64, @bitCast(pos)), g.rowBytes(a[1], r, kv)));
            @memcpy(g.row(u16, a[6], at, kv), g.row(u16, a[2], r, kv));
        }
    }

    fn ringRow(slot: u64, size: u64, pos: i64) usize {
        return @intCast(slot * size + @as(u64, @intCast(pos)) % size);
    }

    fn row(g: *Gpu, comptime T: type, addr: u64, r: usize, cols: u64) []T {
        return g.span(T, addr + r * cols * @sizeOf(T), cols);
    }

    fn rowBytes(g: *Gpu, addr: u64, r: usize, cols: u64) []const u8 {
        return std.mem.sliceAsBytes(g.row(u16, addr, r, cols));
    }

    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        var op: Op = .{ .id = @fromBackingInt(@intFromPtr(f.?)), .grid = .{ gx, gy } };
        if (op.id == .many) {
            const parts: *const Parts = @ptrCast(@alignCast(params.?[1].?));
            op.a[0] = @as(*const u64, @ptrCast(@alignCast(params.?[0].?))).*;
            for ([_]usize{ 1, 2, 17, 3 }, 2..) |to, i| op.a[to] = @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*;
            op.a[4] = @intCast(parts.count);
            for (parts.p[0..op.a[4]], 0..) |p, i| op.a[5 + 6 * i ..][0..6].* = .{ p.codes, p.out, @intCast(p.n), p.scales, @as(u32, @bitCast(p.scale)), @intCast(p.npad) };
        } else for (signature(op.id), 0..) |kind, i| {
            const p = params.?[i].?;
            op.a[i] = switch (kind) {
                'p', 'l' => @as(*const u64, @ptrCast(@alignCast(p))).*,
                else => @as(*const u32, @ptrCast(@alignCast(p))).*,
            };
        }
        return active.?.submit(op);
    }

    fn matmul(_: cuda.cublaslt.Handle, _: cuda.cublaslt.MatmulDesc, _: ?*const anyopaque, w: u64, wl: cuda.cublaslt.Layout, x: u64, xl: cuda.cublaslt.Layout, _: ?*const anyopaque, _: u64, _: cuda.cublaslt.Layout, out: u64, ol: cuda.cublaslt.Layout, _: ?*const cuda.cublaslt.Algo, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.cublaslt.Status {
        const g = active.?;
        const wr = g.cublas.layouts.get(@intFromPtr(wl)).?;
        const xr = g.cublas.layouts.get(@intFromPtr(xl)).?;
        if (g.cublas.layouts.get(@intFromPtr(ol)).?.dtype != .bf16) g.illegal += 1;
        var op: Op = .{ .id = .gemm };
        op.a[0..6].* = .{ w, x, out, xr.cols, wr.cols, wr.rows };
        return @intCast(g.submit(op));
    }

    fn copy(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        var op: Op = .{ .id = .copy };
        op.a[0..3].* = .{ dst, src, n };
        return active.?.submit(op);
    }

    fn alloc(out: *cuda.abi.DevicePtr, n: usize) callconv(.c) cuda.abi.Result {
        const g = active.?;
        if (g.refuse_alloc) return 600;
        const b = g.gpa.alignedAlloc(u8, .@"16", n) catch return 2;
        @memset(b, 0xa5);
        g.allocs.append(g.gpa, b) catch return 2;
        out.* = @intFromPtr(b.ptr);
        return 0;
    }
    fn free(p: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        const g = active.?;
        for (g.allocs.items, 0..) |b, i| if (@intFromPtr(b.ptr) == p) {
            g.gpa.free(g.allocs.swapRemove(i));
            return 0;
        };
        return 1;
    }
    fn upload(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const g = active.?;
        if (g.recording != null) g.illegal += 1;
        if (g.fault == .lost and g.fault.lost == dst) return 0;
        @memcpy(g.span(u8, dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn uploadNow(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        return upload(dst, src, n, null);
    }
    fn download(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], active.?.span(u8, src, n));
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const g = active.?;
        if (g.recording != null) g.illegal += 1;
        return 0;
    }
    fn begin(_: cuda.abi.Stream, _: cuda.abi.CaptureMode) callconv(.c) cuda.abi.Result {
        const g = active.?;
        g.recording = .empty;
        return 0;
    }
    fn end(_: cuda.abi.Stream, out: *cuda.abi.Graph) callconv(.c) cuda.abi.Result {
        const g = active.?;
        out.* = @ptrCast(g.keep(g.recording.?) orelse return 2);
        g.recording = null;
        return 0;
    }
    fn keep(g: *Gpu, ops: Graph) ?*Graph {
        const p = g.gpa.create(Graph) catch return null;
        p.* = ops;
        g.live_graphs += 1;
        return p;
    }
    fn status(_: cuda.abi.Stream, out: *cuda.abi.CaptureStatus) callconv(.c) cuda.abi.Result {
        out.* = if (active.?.recording != null) .active else .none;
        return 0;
    }
    fn instantiate(out: *cuda.abi.GraphExec, src: cuda.abi.Graph, _: c_ulonglong) callconv(.c) cuda.abi.Result {
        const g = active.?;
        if (g.refuse_graphs) return 800;
        const from: *Graph = @ptrCast(@alignCast(src.?));
        out.* = @ptrCast(g.keep(from.clone(g.gpa) catch return 2) orelse return 2);
        return 0;
    }
    fn replay(e: cuda.abi.GraphExec, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const ops: *Graph = @ptrCast(@alignCast(e.?));
        for (ops.items) |op| active.?.execute(op);
        return 0;
    }
    fn destroy(p: cuda.abi.Graph) callconv(.c) cuda.abi.Result {
        const g = active.?;
        const ops: *Graph = @ptrCast(@alignCast(p.?));
        ops.deinit(g.gpa);
        g.gpa.destroy(ops);
        g.live_graphs -= 1;
        return 0;
    }
    fn destroyExec(p: cuda.abi.GraphExec) callconv(.c) cuda.abi.Result {
        return destroy(@ptrCast(p));
    }
    fn device(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn errorText(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "PLANTED";
        return 0;
    }
};

fn salt(op: Op) u64 {
    var d: u64 = 7;
    for (fixed(op.id)) |i| d = hash(d, std.mem.asBytes(&op.a[i]));
    return d;
}

/// What an NVFP4 projection's rows depend on besides their inputs, alone or grouped.
fn member(codes: u64, scales: u64, scale: u64, n: u64, k: u64, sk: u64, npad: u64) u64 {
    return hash(0, std.mem.asBytes(&[_]u64{ codes, scales, scale, n, k, sk, npad }));
}

fn hash(seed: u64, bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(seed, bytes);
}

/// A row's cells from its digest.
fn fill(comptime T: type, out: []T, digest: u64) void {
    for (out, 0..) |*v, j| v.* = @truncate((digest +% j) *% 0x9e3779b97f4a7c15 >> 17);
}
