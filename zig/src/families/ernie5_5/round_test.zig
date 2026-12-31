//! What a verify round launches, on a driver that submits nothing: each weight read once, each stream on its own state.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const config = @import("config.zig");
const model = @import("model.zig");
const halves = @import("halves.zig");
const weights = @import("weights.zig");
const Batch = @import("batch.zig");
const abi = cuda.abi;
const t = std.testing;

/// Addresses that name no memory, a handle a function, every launch's handle with its first pointers, every copy.
const Fake = struct {
    const Launch = struct { f: usize, rows: c_uint, x: u64, y: u64, p: [7]u64 };
    const Deep = struct { f: usize = 0, args: usize = 0, pos: usize = 0 }; // whose further arguments a test names
    const line: abi.Stream = @ptrFromInt(0x5000); // every launch, copy and gather has to be on it
    var d: cuda.Driver = undefined;
    var next: u64 = 0;
    var handles: usize = 0;
    var lane: usize = 0; // the matmul's functions are the handles up to this one
    var reduce: [2]usize = undefined; // but for the lane's own sums, which read no weight
    var deep: [7]Deep = undefined;
    var seen: std.ArrayList(Launch) = .empty;
    var copies: std.ArrayList(abi.Memcpy2D) = .empty;

    fn alloc(p: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
        p.* = next;
        next += std.mem.alignForward(u64, len, 4096);
        return 0;
    }
    fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
        return 0;
    }
    fn up(_: abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) abi.Result {
        return 0;
    }
    fn fill8(_: abi.DevicePtr, _: u8, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn copy(p: *const abi.Memcpy2D, s: abi.Stream) callconv(.c) abi.Result {
        if (p.width == 0 or p.height == 0 or s != line) return 1;
        copies.append(t.allocator, p.*) catch return 1;
        return 0;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn context() callconv(.c) abi.Result {
        return 0;
    }
    fn device(dev: *abi.Device) callconv(.c) abi.Result {
        dev.* = 0;
        return 0;
    }
    fn attribute(v: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
        v.* = 0;
        return 0;
    }
    fn lookup(f: *abi.Function, _: abi.Module, _: [*:0]const u8) callconv(.c) abi.Result {
        handles += 1;
        f.* = @ptrFromInt(handles);
        return 0;
    }
    fn note(f: abi.Function, rows: c_uint, s: abi.Stream, params: ?[*]?*anyopaque) abi.Result {
        if (s != line) return 1;
        const p = params.?;
        const pointer = struct {
            fn at(q: ?*anyopaque) u64 {
                return std.mem.readInt(u64, @as(*const [8]u8, @ptrCast(q.?)), .little);
            }
        }.at;
        var l: Launch = .{ .f = @intFromPtr(f), .rows = rows, .x = pointer(p[0]), .y = pointer(p[1]), .p = @splat(0) };
        for (deep) |k| if (l.f == k.f) {
            for (l.p[0..k.args], 0..) |*v, i| v.* = pointer(p[i]);
        };
        seen.append(t.allocator, l) catch return 1;
        return 0;
    }
    fn launch(f: abi.Function, rows: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, s: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        return note(f, rows, s, params);
    }
    fn launchEx(c: *const abi.LaunchConfig, f: abi.Function, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        return note(f, c.grid_x, c.stream, params);
    }

    fn clear() void {
        seen.clearRetainingCapacity();
        copies.clearRetainingCapacity();
    }

    /// The weights the matmul read since `clear`, each once, in order.
    fn reads() !std.AutoArrayHashMapUnmanaged(u64, void) {
        var all: std.AutoArrayHashMapUnmanaged(u64, void) = .empty;
        errdefer all.deinit(t.allocator);
        for (seen.items) |l| {
            if (l.f > lane or l.f == reduce[0] or l.f == reduce[1]) continue;
            if ((try all.getOrPut(t.allocator, l.y)).found_existing) return error.WeightReadTwice;
        }
        return all;
    }

    /// How often `f` ran on these first two pointers.
    fn ran(f: cuda.Function, x: u64, y: u64) usize {
        var n: usize = 0;
        for (seen.items) |l| n += @intFromBool(l.f == @intFromPtr(f.handle) and l.x == x and l.y == y);
        return n;
    }

    /// Every function in a kernel struct under a handle of its own; what else a loaded one holds, off or zero.
    fn load(comptime T: type, v: *T) void {
        if (T == cuda.Function) {
            handles += 1;
            v.* = .{ .d = &d, .handle = @ptrFromInt(handles) };
        } else switch (@typeInfo(T)) {
            .@"struct" => |s| inline for (s.field_names) |f| load(@FieldType(T, f), &@field(v, f)),
            .array => |a| for (v) |*x| load(a.child, x),
            .optional => v.* = null,
            .bool => v.* = false,
            .int, .float => v.* = 0,
            else => if (T == *const cuda.Driver) {
                v.* = &d;
            },
        }
    }

    fn weight(n: usize, k: usize) cuda.qmmf.Weight {
        next += 1 << 32;
        return .{ .mode = .bf16, .codes = next, .scales = 0, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(n) };
    }

    fn pair(n: usize, k: usize) [2]cuda.qmmf.Weight {
        return .{ weight(n, k), weight(n, k) };
    }
};

/// A rank's all-gathers in order; nothing moves.
const Wire = struct {
    const Gather = struct { src: u64, dst: u64, n: usize, ty: tp.DType };
    sent: std.ArrayList(Gather) = .empty,

    fn gather(ptr: *anyopaque, src: u64, dst: u64, n: usize, ty: tp.DType, s: abi.Stream) tp.collective.Error!void {
        const x: *Wire = @ptrCast(@alignCast(ptr));
        if (s != Fake.line) return error.Invalid;
        x.sent.append(t.allocator, .{ .src = src, .dst = dst, .n = n, .ty = ty }) catch return error.Invalid;
    }

    fn check(_: *anyopaque) tp.collective.Error!void {}

    /// The next gather: fp32 into `dst`, this rank's part already in its slot.
    fn slot(x: *Wire, at: *usize, rank: usize, dst: u64, n: usize) !void {
        try t.expect(at.* < x.sent.items.len);
        try t.expectEqual(Gather{ .src = dst + rank * n * 4, .dst = dst, .n = n, .ty = .f32 }, x.sent.items[at.*]);
        at.* += 1;
    }
};

/// The release's shapes in three layers, HCA, HCA and DSA, their feed-forwards dense.
const Rig = struct {
    w: weights.Weights,
    k: model.Kernels,
    m: model.Model,
    layers: [3]weights.Layer,
    wa: [2][8]cuda.qmmf.Weight,
    wires: [2]Wire = .{ .{}, .{} },
    vt: tp.Collective.VTable = undefined,

    fn init(r: *Rig, rows: usize, positions: u32) !void {
        const api = &Fake.d.api;
        api.cuMemAlloc_v2 = Fake.alloc;
        api.cuMemFree_v2 = Fake.free;
        api.cuMemcpyHtoD_v2 = Fake.up;
        api.cuMemsetD8Async = Fake.fill8;
        api.cuMemcpy2DAsync_v2 = Fake.copy;
        api.cuStreamSynchronize = Fake.sync;
        api.cuCtxSynchronize = Fake.context;
        api.cuCtxGetDevice = Fake.device;
        api.cuDeviceGetAttribute = Fake.attribute;
        api.cuModuleGetFunction = Fake.lookup;
        api.cuLaunchKernel = Fake.launch;
        api.cuLaunchKernelEx = Fake.launchEx;
        Fake.next = 1 << 40;
        Fake.handles = 0;
        Fake.load(cuda.qmmf.Lane, &r.k.lane);
        Fake.lane = Fake.handles;
        for (&Fake.reduce, r.k.lane.reduce) |*id, f| id.* = @intFromPtr(f.handle);
        inline for (@typeInfo(model.Kernels).@"struct".field_names) |f| {
            if (comptime !std.mem.eql(u8, f, "lane")) Fake.load(@FieldType(model.Kernels, f), &@field(r.k, f));
        }
        r.k.lane.clusters = true;
        var problem: config.Problem = .{};
        var c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
        c.layers = 3;
        c.compress[0..3].* = .{ 128, 128, -2 };
        c.moe.dense_layers = 3;
        const a = c.hca;
        const hd: usize = a.head_dim;
        const rh = a.heads / 2 * hd;
        const og: usize = @as(usize, a.o_groups) * a.o_lora;
        const mla = c.mla;
        const mh: usize = mla.heads / 2;
        const ix = c.index;
        const h: usize = c.hidden;
        const inter: usize = c.moe.dense_inter;
        const hyper: weights.Hyper = .{ .fnw = 4096, .fnb = 4096, .scale = 4096, .base = 4096, .norm = 4096 };
        for (&r.layers, 0..) |*l, i| {
            l.hyper = @splat(hyper);
            l.ffn = .{ .dense = .{ .gate = Fake.weight(inter, h), .up = Fake.weight(inter, h), .down = Fake.pair(h, inter / 2), .gate_ranks = Fake.pair(inter / 2, h), .up_ranks = Fake.pair(inter / 2, h) } };
            if (i == 2) {
                l.attention = .{ .dsa = .{ .q_a = Fake.weight(mla.q_lora, h), .kv_a = Fake.weight(@as(usize, mla.kv_lora) + mla.rope, h), .q_b = Fake.weight(2 * mh * (@as(usize, mla.nope) + mla.rope), mla.q_lora), .gate = Fake.weight(2 * mh * mla.value, mla.q_lora), .ix_q = Fake.weight(@as(usize, ix.heads) * ix.dim, mla.q_lora), .wo = Fake.pair(h, mh * mla.value), .q_b_ranks = Fake.pair(mh * (@as(usize, mla.nope) + mla.rope), mla.q_lora), .gate_ranks = Fake.pair(mh * mla.value, mla.q_lora), .ix_k = Fake.weight(ix.dim, h), .ix_w = Fake.weight(ix.heads, h), .q_norm = 4096, .kv_norm = 4096, .sinks = 4096, .k_w = 4096, .k_b = 4096, .u = 4096, .v = 4096, .wk = 4096, .wv = 4096 } };
                continue;
            }
            for (&r.wa[i]) |*g| g.* = Fake.weight(a.o_lora, a.heads / a.o_groups * hd);
            l.attention = .{ .hca = .{ .q_down = Fake.weight(a.q_lora, h), .kv = Fake.weight(hd, h), .q_up = Fake.weight(2 * rh, a.q_lora), .wa = &r.wa[i], .gate = Fake.weight(og, a.q_lora), .wb = Fake.pair(h, og / 2), .q_up_ranks = Fake.pair(rh, a.q_lora), .gate_ranks = Fake.pair(og / 2, a.q_lora), .ckv = Fake.weight(2 * hd, h), .q_norm = 4096, .kv_norm = 4096, .c_norm = 4096, .ape = 4096, .sinks = 4096, .u = 4096, .v = 4096 } };
        }
        r.w = .{ .gpa = t.allocator, .config = c, .layers = &r.layers, .embed = 4096, .head = Fake.weight(c.vocab, h), .norm = 4096, .fold_fnw = 4096, .fold_base = 4096 };
        r.m = try model.Model.init(t.allocator, &Fake.d, .{ .d = &Fake.d, .handle = Fake.line }, &r.w, &r.k, rows, positions, true);
        const fns = [_]cuda.Function{ r.k.hca.compress_fn, r.k.index.key_fn, r.k.si.scores, r.k.index.merge_fn, r.k.mla.rope_fn, r.m.sk.inv, r.m.sk.back };
        for (&Fake.deep, fns, [_][2]usize{ .{ 7, 5 }, .{ 7, 6 }, .{ 6, 0 }, .{ 5, 2 }, .{ 7, 6 }, .{ 4, 2 }, .{ 6, 4 } }) |*k, f, at|
            k.* = .{ .f = @intFromPtr(f.handle), .args = at[0], .pos = at[1] };
        r.m.batch_ffn = true;
        r.wires = .{ .{}, .{} };
        r.vt.all_gather = Wire.gather;
        r.vt.check = Wire.check;
    }

    fn deinit(r: *Rig) void {
        for (&r.wires) |*x| x.sent.deinit(t.allocator);
        r.m.deinit();
        Fake.seen.deinit(t.allocator);
        Fake.copies.deinit(t.allocator);
        Fake.seen = .empty;
        Fake.copies = .empty;
    }

    fn become(r: *Rig, rank: usize) *Wire {
        r.m.peer = .{ .rank = rank, .comm = .{ .ptr = &r.wires[rank], .vtable = &r.vt } };
        r.wires[rank].sent.clearRetainingCapacity();
        Fake.clear();
        return &r.wires[rank];
    }
};

/// Four streams about a compressor block's end, both rings' wraps, and DSA's list before its first pick.
const Streams = struct {
    const starts = [_]usize{ 126, 2200, 2174, 5 };
    all: [4]model.Stream = undefined,
    live: [4]*model.Stream = undefined,

    fn open(x: *Streams, m: *model.Model) !void {
        for (&x.all, &x.live, starts) |*st, *p, at| {
            st.* = try m.openFor(4096);
            st.len = at;
            p.* = st;
        }
    }

    fn close(x: *Streams, m: *model.Model) void {
        for (&x.all) |*st| m.close(st);
    }
};

const shapes = [_][4]usize{ .{ 1, 8, 3, 5 }, .{ 8, 8, 8, 8 }, .{ 1, 1, 0, 0 }, .{ 2, 7, 1, 0 }, .{ 1, 7, 0, 0 } };
const ids: [8]u32 = .{ 7, 11, 13, 17, 19, 23, 29, 31 };

test "a round reads each layer weight once and its ranks meet as often as for a window alone" {
    var r: Rig = undefined;
    try r.init(2048, 8192);
    defer r.deinit();
    const m = &r.m;
    const hidden = 4096;
    for (0..2) |rank| {
        const wire = r.become(rank);
        var streams: Streams = .{};
        try streams.open(m);
        defer streams.close(m);
        try m.verifyRows(streams.live[0], &ids, true);
        var alone = try Fake.reads();
        defer alone.deinit(t.allocator);
        try t.expect(alone.orderedRemove(m.halves.?[rank].codes)); // the window's own head
        for (shapes) |widths| {
            var b: Batch = .{};
            for (widths, 0..) |n, i| if (n > 0) try b.add(i, streams.live[i].len, ids[0..n], false);
            Fake.clear();
            wire.sent.clearRetainingCapacity();
            const live = streams.live[0..b.len];
            var before: [4]usize = undefined;
            for (live, before[0..b.len]) |st, *at| at.* = st.len;
            try t.expect(m.accepts(&b, live));
            try m.batchBody(&b, live);
            var round = try Fake.reads();
            defer round.deinit(t.allocator);
            try t.expectEqualSlices(u64, alone.keys(), round.keys());
            var at: usize = 0;
            for ([_]usize{ 512, 512, r.w.config.mla.value }) |width| {
                try wire.slot(&at, rank, m.sb.zparts, b.rows * width * 16);
                try wire.slot(&at, rank, m.sb.halves, b.rows * hidden); // the attention's, then the feed-forward's
                try wire.slot(&at, rank, m.sb.halves, b.rows * hidden);
            }
            try t.expectEqual(at, wire.sent.items.len);
            for (b.parts(), live, before[0..b.len]) |p, st, from| try own(m, rank, p, st, from);
            try turned(m, rank, &b);
        }
    }
}

/// The kernels that turn rows read their first row's position and count on from it: none may run past its window.
fn turned(m: *const model.Model, rank: usize, b: *const Batch) !void {
    for (Fake.seen.items) |s| for (Fake.deep[1..]) |k| if (s.f == k.f and k.pos != 0) {
        const at = (s.p[k.pos] -% m.round_pos) / 4;
        try t.expect(for (b.parts()) |p| {
            if (at >= p.offset and at + s.rows <= p.offset + p.n) break true;
        } else false);
    };
    const mla = m.w.config.mla;
    const rh = 32 * 512 * 2;
    const mh: usize = mla.heads / 2;
    const row = mh * (@as(usize, mla.kv_lora) + mla.rope) * 2;
    for (b.parts()) |p| {
        var n: [3]usize = @splat(0);
        for (Fake.seen.items) |s| {
            const rope = s.f == Fake.deep[4].f and s.rows == p.n and s.p[6] == m.round_pos + p.offset * 4;
            n[0] += @intFromBool(rope and s.x == m.hr[rank].qn + 448 * 2 + p.offset * rh);
            n[1] += @intFromBool(rope and s.p[3] == m.dr[rank].qa + @as(usize, mla.kv_lora) * 2 + p.offset * row);
            n[2] += @intFromBool(s.f == Fake.deep[5].f and s.rows == p.n and s.x == m.hr[rank].ov + p.offset * rh and
                s.p[2] == m.round_pos + p.offset * 4 and s.p[3] == m.hr[rank].oi + p.offset * rh);
        }
        try t.expectEqual([3]usize{ 2, 1, 2 }, n); // two HCA layers' queries, DSA's, and the HCA layers' values back
    }
}

/// A window's rows go to its own stream's state, and its attention reads that state at its own rows.
fn own(m: *const model.Model, rank: usize, p: Batch.Part, st: *const model.Stream, from: usize) !void {
    try t.expectEqual(from + p.n, st.len);
    var found: usize = 0;
    for (Fake.copies.items) |c| found += @intFromBool(c.src == m.posv + from * 4 and c.dst == m.round_pos + p.offset * 4 and c.width == p.n * 4);
    try t.expectEqual(@as(usize, 1), found);
    const hd = 512;
    const row = 2 * hd * 4;
    const ring = m.store.stRing();
    for (st.layers[0..2]) |l| {
        const q = m.hr[rank].qn + p.offset * 32 * hd * 2;
        try t.expectEqual(@as(usize, 1), Fake.ran(m.k.attn.rows_fn, q, l.hca.store) + Fake.ran(m.k.attn.chunks_fn, q, l.hca.store));
        // the compressor's rows leave the round's product for their own ring rows
        for (0..p.n) |i| {
            const src = m.hb.st_wrap + (p.offset + i) * row;
            const dst = l.hca.st + (from + i) % ring * row;
            found = 0;
            for (Fake.copies.items) |c| found += @intFromBool(c.height == 1 and src >= c.src and src < c.src + c.width and dst == c.dst + (src - c.src));
            try t.expectEqual(@as(usize, 1), found);
        }
        const done = from / 128 != (from + p.n) / 128;
        const block = l.hca.st + from / 128 * 128 % ring * row;
        found = 0; // the finished block's rows, its first position and its compressed row
        for (Fake.seen.items) |s| found += @intFromBool(s.f == @intFromPtr(m.k.hca.compress_fn.handle) and s.x == block and
            s.p[5] == m.posv + from / 128 * 128 * 4 and s.p[6] == l.hca.store + from / 128 * hd * 2);
        try t.expectEqual(@intFromBool(done), found);
    }
    const dsa = st.layers[2].dsa;
    const wide = @as(usize, m.w.config.mla.kv_lora) + m.w.config.mla.rope;
    const q = m.dr[rank].qa + p.offset * (m.w.config.mla.heads / 2) * wide * 2;
    found = 0;
    for (Fake.seen.items) |s| found += @intFromBool(s.x == q and s.y == dsa.cache);
    try t.expectEqual(@as(usize, 1), found);
    // its index keys at its own positions, its rows scored over them, its picks merged into its rows' lists
    const ix = m.w.config.index;
    const row_ = p.offset * 4;
    var wrote: [3]usize = @splat(0);
    for (Fake.seen.items) |s| {
        wrote[0] += @intFromBool(s.f == Fake.deep[1].f and s.x == m.db.ixk_raw + p.offset * ix.dim * 2 and s.p[4] == dsa.ixk + from * ix.dim * 2);
        wrote[1] += @intFromBool(s.f == Fake.deep[2].f and s.x == m.db.qi + p.offset * ix.heads * ix.dim * 2 and s.y == dsa.ixk and
            s.p[3] == m.db.wts + p.offset * ix.heads * 4 and s.p[4] == m.icnt + from * 4);
        wrote[2] += @intFromBool(s.f == Fake.deep[3].f and s.x == m.db.picks + row_ * 2048 and s.y == m.db.picked + row_ and s.p[2] == m.round_pos + row_);
    }
    try t.expectEqual([3]usize{ 1, 1, 1 }, wrote);
}

test "a round may hold more rows than a short context's own call, and leaves a lone call's hyper connections as they were" {
    var r: Rig = undefined;
    try r.init(32, 16);
    defer r.deinit();
    const m = &r.m;
    _ = r.become(0);
    var all: [4]model.Stream = undefined;
    var live: [4]*model.Stream = undefined;
    var b: Batch = .{};
    for (&all, &live, 0..) |*st, *p, i| {
        st.* = try m.openFor(16);
        st.len = 5;
        p.* = st;
        try b.add(i, 5, &ids, false);
    }
    defer for (&all) |*st| m.close(st);
    try m.batchBody(&b, &live);
    try t.expectEqual(m.heads(), m.mix.mix_rows);
}
