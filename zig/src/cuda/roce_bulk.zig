//! Bulk double-buffered pipelined RoCE collectives with balanced dual-HCA striping and direct switch mode.
const std = @import("std");
const platform = @import("sys");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const launch = @import("launch.zig");
const tp_group = @import("tp_group.zig");
const Stream = @import("stream.zig").Stream;
const kernels = @import("kernels.zig");
const nap = @import("roce_nap.zig");
const verbs = @import("roce_verbs.zig");
const layout_base = @import("roce_layout.zig");
const roce_pairs = @import("roce_pairs.zig");
const rank_scatter = @import("rank_scatter.zig");

pub const max_world = layout_base.max_world;
pub const max_peers = max_world - 1;
pub const max_hcas = verbs.max_hcas;
pub const slots = layout_base.slots;
pub const flag_stride = layout_base.flag_stride;
pub const ctrl_bytes: usize = 4096;
pub const default_slot_bytes: usize = 512 << 10;
pub const max_slot_bytes: usize = 1 << 20;
pub const peerIndex = layout_base.peerIndex;
pub const senderOf = layout_base.senderOf;

const send_depth: u32 = 256;
const port_num: u8 = 1;
const threads: u32 = 512;
const max_blocks: u32 = 8;
const idle_spins: u64 = 20_000_000;
const spin_limit: u32 = 200_000_000;
const probe_naps: u32 = 250_000;
const ack_wr_bit: u64 = 1 << 63;

// Control word offsets in the 4 KiB ctrl page (matching zig/kernels/cuda/roce_bulk.cu).
pub const c_seq = 0;
pub const c_consumed = 1;
pub const c_send_done = 2;
pub const c_error = 3;
pub const c_hca = 4;
pub const c_peer = 5;
pub const c_abort = 6;
pub const c_proxy_err = 7;
pub const c_slot_meta = 16;
pub const c_meta_stride = 16;
pub const c_probe = 64;
pub const mode_broadcast: u32 = 0;
pub const mode_personalized: u32 = 1;

pub const Error = error{
    VerbsUnavailable,
    NoHca,
    HcaFailed,
    PeerRefused,
    PeerUnreachable,
    ProxyFailed,
    ChannelAborted,
    ExchangeTimedOut,
    InvalidSlot,
    InvalidShape,
};
pub const Stripe = struct { offset: u32 = 0, len: u32 = 0 };
pub const CollectiveKind = enum { all_gather, reduce_scatter, all_to_all, moe_combine_rs };
pub const HcaBalance = struct { bytes: [max_hcas]u64 = .{ 0, 0 }, direct_bytes: u64 = 0, relay_bytes: u64 = 0, pieces: usize = 0 };

/// Device ABI struct passed to every roce_bulk.cu kernel (must match tf_roce_bulk::BulkRegion).
pub const BulkRegion = extern struct { recv: abi.DevicePtr, flags: abi.DevicePtr, send: abi.DevicePtr, ctrl: abi.DevicePtr, counters: abi.DevicePtr, slot_bytes: i64, spin_limit: u32, rank: i32, world: i32, stripes: i32, klass: i32, pad_: u32 = 0 };

/// Device ABI struct for fused MoE combine + reduce-scatter (must match tf_roce_bulk::MoeCombineParams).
pub const MoeCombineParams = extern struct { dout: abi.DevicePtr, wts: abi.DevicePtr = 0, order: abi.DevicePtr = 0, shout: abi.DevicePtr = 0, out: abi.DevicePtr, rows: i64, col0: i64 = 0, cols: i64, dout_stride: i64, shout_stride: i64 = 0, out_stride: i64, topk: i32, out_bf16: i32 = 1 };

comptime {
    std.debug.assert(@sizeOf(BulkRegion) == 72 and @offsetOf(BulkRegion, "slot_bytes") == 40);
    std.debug.assert(@sizeOf(MoeCombineParams) == 96 and @offsetOf(MoeCombineParams, "topk") == 88);
    std.debug.assert(c_probe + max_peers * max_hcas <= ctrl_bytes / 4);
}

/// Pinned host memory layout shared between the GPU kernels and dual-HCA proxy (4 KiB aligned sections).
pub const BulkLayout = struct {
    slot_bytes: usize,
    peers: usize,
    recv: usize,
    flags: usize,
    acks: usize,
    send: usize,
    ctrl: usize,
    total: usize,
    pub fn of(slot_cap: usize, world: usize) BulkLayout {
        const peers = world - 1;
        const s = std.mem.alignForward(usize, @min(@max(slot_cap, 4096), max_slot_bytes), 4096);
        const flags = slots * peers * s;
        const acks = flags + std.mem.alignForward(usize, slots * peers * max_hcas * flag_stride, 4096);
        const send = acks + std.mem.alignForward(usize, peers * flag_stride, 4096);
        const ctrl = send + slots * peers * s;
        return .{ .slot_bytes = s, .peers = peers, .recv = 0, .flags = flags, .acks = acks, .send = send, .ctrl = ctrl, .total = ctrl + ctrl_bytes };
    }
    pub fn recvAt(l: BulkLayout, slot: usize, peer: usize) usize {
        return l.recv + (slot * l.peers + peer) * l.slot_bytes;
    }
    pub fn sendAt(l: BulkLayout, slot: usize, peer: usize) usize {
        return l.send + (slot * l.peers + peer) * l.slot_bytes;
    }
    pub fn flagAt(l: BulkLayout, slot: usize, peer: usize, stripe: usize, stripes: usize) usize {
        return l.flags + ((slot * l.peers + peer) * stripes + stripe) * flag_stride;
    }
    pub fn ackAt(l: BulkLayout, peer: usize) usize {
        return l.acks + peer * flag_stride;
    }
};

/// Splits nbytes 50/50 across stripes (1 or 2), alternating odd remainder by (peer_idx + piece_idx) parity.
pub fn splitBalanced(nbytes: u32, stripes: u32, peer_idx: u32, piece_idx: u32) [max_hcas]Stripe {
    if (stripes <= 1 or nbytes == 0) return .{ .{ .offset = 0, .len = nbytes }, .{} };
    const heavy: u32 = (peer_idx +% piece_idx) & 1;
    const len0: u32 = if (nbytes % 16 == 0) blk: {
        const packs = nbytes / 16;
        break :blk (if (heavy == 0) packs - packs / 2 else packs / 2) * 16;
    } else if (heavy == 0) nbytes - nbytes / 2 else nbytes / 2;
    return .{ .{ .offset = 0, .len = len0 }, .{ .offset = len0, .len = nbytes - len0 } };
}

/// Cyclic peer order starting at (rank + 1) % world to prevent switch incast across ranks.
pub fn cyclicPeer(rank: usize, world: usize, step: usize) usize {
    return (rank + 1 + step) % world;
}

/// Computes exact per-HCA byte balance for rank `rank` in direct switch mode over `world` ranks and `stripes` HCAs.
pub fn accountDirectSwitch(kind: CollectiveKind, world: usize, rank: usize, stripes: u32, slot_bytes: usize, rows: usize, row_bytes: usize) HcaBalance {
    var bal: HcaBalance = .{};
    if (world < 2 or rows == 0 or row_bytes == 0) return bal;
    const cap: usize = if (kind == .reduce_scatter or kind == .moe_combine_rs) (slot_bytes / 16) * 16 else slot_bytes;
    const max_bytes: usize = if (kind == .all_gather) rows * row_bytes else ((rows + world - 1) / world) * row_bytes;
    bal.pieces = (max_bytes + cap - 1) / cap;
    for (0..bal.pieces) |pi| {
        const off = pi * cap;
        for (0..world - 1) |step| {
            const dst = cyclicPeer(rank, world, step);
            const p = peerIndex(rank, dst);
            const total: usize = if (kind == .all_gather) rows * row_bytes else blk: {
                const s = rank_scatter.share(rows, world, dst);
                break :blk (s[1] - s[0]) * row_bytes;
            };
            const len: u32 = if (off < total) @intCast(@min(cap, total - off)) else 0;
            const sp = splitBalanced(len, stripes, @intCast(p), @intCast(pi));
            for (0..stripes) |h| bal.bytes[h] += sp[h].len;
            bal.direct_bytes += len;
        }
    }
    return bal;
}

/// Product of `dims` as a device extent: InvalidShape when it overflows the host or the kernels' int64 indexing.
pub fn extent(dims: []const usize) Error!usize {
    var n: usize = 1;
    for (dims) |x| n = std.math.mul(usize, n, x) catch return error.InvalidShape;
    return if (n > std.math.maxInt(i64)) error.InvalidShape else n;
}

/// Refuses MoE combine params whose pointers, column group or strides address outside their rows.
pub fn checkCombine(p: MoeCombineParams) Error!void {
    if (p.dout == 0 or p.out == 0 or p.topk < 0 or p.col0 < 0) return error.InvalidShape;
    const end = std.math.add(i64, p.col0, p.cols) catch return error.InvalidShape;
    if (end > p.dout_stride or p.cols > p.out_stride or (p.shout != 0 and end > p.shout_stride)) return error.InvalidShape;
}

/// Piece count and launch grid for a bulk collective with piece capacity `cap` and largest share `total_bytes`.
pub const PiecePlan = struct {
    pieces: usize,
    grid: u32,
    klass: i32,
    pub fn of(total_bytes: usize, cap: usize) PiecePlan {
        if (total_bytes == 0 or cap == 0) return .{ .pieces = 0, .grid = 1, .klass = 0 };
        const pieces = (total_bytes + cap - 1) / cap;
        const packs = @max(1, (@min(total_bytes, cap) + 15) / 16);
        const need = @max(1, std.math.divCeil(usize, packs, 2 * threads) catch 1);
        const grid: u32 = @intCast(@min(std.math.ceilPowerOfTwo(usize, need) catch max_blocks, max_blocks));
        return .{ .pieces = pieces, .grid = grid, .klass = @intCast(std.math.log2_int(u32, grid)) };
    }
};

const Blob = extern struct { ok: u32, n_hca: u32, slot_bytes: u64, addr: u64, rkey: [max_hcas]u32, mtu: [max_hcas]u32, lid: [max_hcas]u16, gid: [max_hcas][16]u8, qpn: [max_hcas][max_peers]u32 };
const Hca = struct { ctx: ?*verbs.Context = null, pd: ?*verbs.Pd = null, mr: ?*verbs.Mr = null, cq: ?*verbs.Cq = null, qp: [max_peers]?*verbs.Qp = @splat(null), gid: [16]u8 = @splat(0), gid_index: c_int = 0, lid: u16 = 0, mtu: u32 = 0, outstanding: u32 = 0 };

fn agreeBool(group: *const tp_group.Group, d: *const Driver, s: Stream, ok: bool) !bool {
    var words: [max_world]u32 = undefined;
    try group.gather(u32, d, s, @intFromBool(ok), words[0..group.world]);
    return ok and std.mem.indexOfScalar(u32, words[0..group.world], 0) == null;
}

/// Preparatory direct-QP bulk RoCE channel (one in-flight op; caller must drain the CUDA stream before deinit).
pub const BulkChannel = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    lib: platform.DynLib,
    api: verbs.Api,
    rank: u8,
    world: u8,
    hcas: [max_hcas]Hca = @splat(.{}),
    n_hca: u32 = 0,
    layout: BulkLayout,
    region: memory.HostBuffer,
    region_dev: abi.DevicePtr,
    counters: memory.DeviceBuffer,
    module: Module,
    f_all_gather: Function,
    f_reduce_scatter: Function,
    f_all_to_all: Function,
    f_moe_combine_rs: Function,
    peer_addr: [max_peers]u64 = @splat(0),
    peer_rkey: [max_peers][max_hcas]u32 = @splat(@splat(0)),
    plan: roce_pairs.Plan = .{},
    last_posted: u32 = 0,
    done_seq: u32 = 0,
    last_acked: u32 = 0,
    pending_rem: [4]u32 = @splat(0),
    running: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    ops: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, group: *const tp_group.Group, s: Stream, slot_bytes: usize) !?*BulkChannel {
        if (group.world < 2 or group.world > max_world) return error.PeerRefused;
        const ch = try gpa.create(BulkChannel);
        ch.* = .{
            .gpa = gpa,
            .d = d,
            .lib = undefined,
            .api = undefined,
            .rank = @intCast(group.rank),
            .world = @intCast(group.world),
            .layout = .of(slot_bytes, group.world),
            .region = undefined,
            .region_dev = 0,
            .counters = undefined,
            .module = undefined,
            .f_all_gather = undefined,
            .f_reduce_scatter = undefined,
            .f_all_to_all = undefined,
            .f_moe_combine_rs = undefined,
        };
        var set_up = false;
        var keep = false;
        defer if (!keep) {
            if (set_up) ch.teardown();
            gpa.destroy(ch);
        };
        var mine: Blob = std.mem.zeroes(Blob);
        if (ch.setup(io)) |_| {
            set_up = true;
            ch.fillBlob(&mine);
        } else |_| {}
        var blobs: [max_world]Blob = undefined;
        const all = blobs[0..group.world];
        try group.gather(Blob, d, s, mine, all);
        var every = set_up;
        for (all) |b| every = every and b.ok != 0 and b.n_hca == mine.n_hca and b.slot_bytes == mine.slot_bytes;
        if (!every) return null;
        if (!try agreeBool(group, d, s, if (ch.connect(all)) |_| true else |_| false)) return null;
        if (!try agreeBool(group, d, s, if (ch.probe()) |_| true else |_| false)) return null;
        ch.running.store(true, .release);
        ch.thread = try std.Thread.spawn(.{}, proxy, .{ch});
        keep = true;
        return ch;
    }
    fn setup(ch: *BulkChannel, io: std.Io) !void {
        ch.lib = platform.DynLib.open("libibverbs.so.1") catch return platform.optional_libraries.unavailable(.verbs);
        errdefer ch.lib.close();
        const info = @typeInfo(verbs.Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| @field(ch.api, name) = ch.lib.lookup(T, name) orelse return platform.optional_libraries.unavailable(.verbs);
        var names: [max_hcas][64]u8 = undefined;
        var lens: [max_hcas]usize = undefined;
        ch.n_hca = try verbs.hcaNames(try verbs.hcaSetting(), &names, &lens);
        ch.region = try memory.HostBuffer.allocMapped(ch.d, ch.layout.total);
        errdefer ch.region.free();
        @memset(ch.region.bytes, 0);
        ch.region_dev = try ch.region.device();
        ch.counters = try memory.DeviceBuffer.alloc(ch.d, 64 * 4);
        errdefer ch.counters.free();
        try ch.counters.upload(0, &@as([64 * 4]u8, @splat(0)));
        ch.module = try Module.load(ch.d, kernels.roce_bulk);
        errdefer ch.module.unload();
        ch.f_all_gather = try ch.module.function("roce_all_gather_bulk");
        ch.f_reduce_scatter = try ch.module.function("roce_reduce_scatter_f32");
        ch.f_all_to_all = try ch.module.function("roce_all_to_all_u8");
        ch.f_moe_combine_rs = try ch.module.function("roce_moe_combine_rs_f32");
        errdefer ch.closeHcas();
        for (0..ch.n_hca) |h| try ch.openHca(io, ch.gpa, h, names[h][0..lens[h]]);
    }
    fn closeHcas(ch: *BulkChannel) void {
        for (&ch.hcas) |*x| {
            for (x.qp) |maybe| if (maybe) |q| {
                _ = ch.api.ibv_destroy_qp(q);
            };
            if (x.cq) |q| _ = ch.api.ibv_destroy_cq(q);
            if (x.mr) |m| _ = ch.api.ibv_dereg_mr(m);
            if (x.pd) |p| _ = ch.api.ibv_dealloc_pd(p);
            if (x.ctx) |c| _ = ch.api.ibv_close_device(c);
            x.* = .{};
        }
    }
    fn openHca(ch: *BulkChannel, io: std.Io, gpa: std.mem.Allocator, h: usize, name: []const u8) !void {
        const a = &ch.api;
        var num: c_int = 0;
        const list = a.ibv_get_device_list(&num) orelse return error.NoHca;
        defer a.ibv_free_device_list(list);
        var dev: ?*verbs.Device = null;
        for (0..@intCast(num)) |i| if (a.ibv_get_device_name(list[i].?)) |n| if (std.mem.eql(u8, std.mem.span(n), name)) {
            dev = list[i];
        };
        const hca = &ch.hcas[h];
        hca.ctx = a.ibv_open_device(dev orelse return error.NoHca) orelse return error.HcaFailed;
        var port: verbs.PortAttr = std.mem.zeroes(verbs.PortAttr);
        if (a.ibv_query_port(hca.ctx.?, port_num, &port) != 0) return error.HcaFailed;
        if (std.mem.readInt(u32, port.bytes[0..4], .little) != verbs.port_active) return error.NoHca;
        hca.mtu = std.mem.readInt(u32, port.bytes[8..12], .little);
        hca.lid = std.mem.readInt(u16, port.bytes[34..36], .little);
        hca.gid_index = (try platform.environment.read(?c_int, "TF_ROCE_GID_INDEX", null)) orelse try verbs.gidIndex(io, gpa, name, false);
        if (a.ibv_query_gid(hca.ctx.?, port_num, hca.gid_index, &hca.gid) != 0) return error.HcaFailed;
        hca.pd = a.ibv_alloc_pd(hca.ctx.?) orelse return error.HcaFailed;
        hca.mr = a.ibv_reg_mr(hca.pd.?, ch.region.bytes.ptr, ch.region.bytes.len, verbs.access_local_write | verbs.access_remote_write) orelse return error.HcaFailed;
        hca.cq = a.ibv_create_cq(hca.ctx.?, @intCast(send_depth * ch.world), null, null, 0) orelse return error.HcaFailed;
        for (0..ch.world - 1) |p| {
            var attr: verbs.QpInitAttr = .{ .send_cq = hca.cq, .recv_cq = hca.cq, .qp_type = verbs.qpt_rc, .cap = .{ .max_send_wr = send_depth, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = 16 } };
            hca.qp[p] = a.ibv_create_qp(hca.pd.?, &attr) orelse return error.HcaFailed;
            var init_attr: verbs.QpAttr = .{ .qp_state = verbs.qps_init, .port_num = port_num, .qp_access_flags = verbs.access_remote_write };
            if (a.ibv_modify_qp(hca.qp[p].?, &init_attr, verbs.qp_state | verbs.qp_pkey_index | verbs.qp_port | verbs.qp_access_flags) != 0) return error.HcaFailed;
        }
    }
    fn fillBlob(ch: *BulkChannel, b: *Blob) void {
        b.ok = 1;
        b.n_hca = ch.n_hca;
        b.slot_bytes = ch.layout.slot_bytes;
        b.addr = @intFromPtr(ch.region.bytes.ptr);
        for (0..ch.n_hca) |h| {
            const x = &ch.hcas[h];
            b.rkey[h] = x.mr.?.rkey;
            b.mtu[h] = x.mtu;
            b.lid[h] = x.lid;
            b.gid[h] = x.gid;
            for (0..ch.world - 1) |p| b.qpn[h][p] = x.qp[p].?.qp_num;
        }
    }
    fn connect(ch: *BulkChannel, all: []const Blob) !void {
        ch.plan = roce_pairs.agreed(all, ch.rank);
        for (0..ch.world) |r| if (r != ch.rank) {
            const p = peerIndex(ch.rank, r);
            const me = peerIndex(r, ch.rank);
            const peer = &all[r];
            ch.peer_addr[p] = peer.addr;
            for (ch.plan.pairs[r].mine[0..ch.plan.stripes], ch.plan.pairs[r].theirs[0..ch.plan.stripes], 0..) |h, t, s| {
                const x = &ch.hcas[h];
                ch.peer_rkey[p][s] = peer.rkey[t];
                var rtr: verbs.QpAttr = .{ .qp_state = verbs.qps_rtr, .path_mtu = @min(peer.mtu[t], x.mtu), .dest_qp_num = peer.qpn[t][me], .max_dest_rd_atomic = 1, .min_rnr_timer = 12, .ah_attr = .{ .is_global = 1, .dlid = peer.lid[t], .port_num = port_num, .grh = .{ .dgid = peer.gid[t], .sgid_index = @intCast(x.gid_index), .hop_limit = 64 } } };
                if (ch.api.ibv_modify_qp(x.qp[p].?, &rtr, verbs.qp_state | verbs.qp_av | verbs.qp_path_mtu | verbs.qp_dest_qpn | verbs.qp_rq_psn | verbs.qp_max_dest_rd_atomic | verbs.qp_min_rnr_timer) != 0) return error.PeerRefused;
                var rts: verbs.QpAttr = .{ .qp_state = verbs.qps_rts, .timeout = 14, .retry_cnt = 7, .rnr_retry = 7, .max_rd_atomic = 1 };
                if (ch.api.ibv_modify_qp(x.qp[p].?, &rts, verbs.qp_state | verbs.qp_timeout | verbs.qp_retry_cnt | verbs.qp_rnr_retry | verbs.qp_sq_psn | verbs.qp_max_qp_rd_atomic) != 0) return error.PeerRefused;
            }
        };
    }
    fn postInline(ch: *BulkChannel, dst: usize, stripe: usize, wr_id: u64, val: u32, remote_off: usize) !void {
        const p = peerIndex(ch.rank, dst);
        const hi = ch.plan.pairs[dst].mine[stripe];
        const x = &ch.hcas[hi];
        while (x.outstanding >= send_depth / 2) try ch.drain(hi);
        var word = val;
        var sge: verbs.Sge = .{ .addr = @intFromPtr(&word), .length = 4, .lkey = 0 };
        var wr: verbs.SendWr = .{ .wr_id = wr_id, .sg_list = &sge, .num_sge = 1, .opcode = verbs.wr_rdma_write, .send_flags = verbs.send_signaled | verbs.send_inline, .remote_addr = ch.peer_addr[p] + remote_off, .rkey = ch.peer_rkey[p][stripe] };
        var bad: ?*verbs.SendWr = null;
        if (verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[p].?, &wr, &bad) != 0) return error.ProxyFailed;
        x.outstanding += 1;
    }
    fn probe(ch: *BulkChannel) !void {
        const c = ch.ctrl();
        for (0..ch.world) |r| if (r != ch.rank) for (0..ch.plan.stripes) |s| {
            try ch.postInline(r, s, ack_wr_bit | r, @as(u32, ch.rank) + 1, ch.layout.ctrl + 4 * (c_probe + peerIndex(r, ch.rank) * max_hcas + s));
        };
        var naps: u32 = 0;
        while (true) {
            var pending: u32 = 0;
            for (0..ch.n_hca) |h| {
                ch.drain(h) catch return error.PeerUnreachable;
                pending += ch.hcas[h].outstanding;
            }
            var ok = true;
            for (0..ch.world) |r| if (r != ch.rank) for (0..ch.plan.stripes) |s| {
                if (@atomicLoad(u32, &c[c_probe + peerIndex(ch.rank, r) * max_hcas + s], .acquire) != r + 1) ok = false;
            };
            if (pending == 0 and ok) return;
            if (naps >= probe_naps) return error.PeerUnreachable;
            nap.pause();
            naps += 1;
        }
    }
    fn ctrl(ch: *BulkChannel) [*]u32 {
        return @ptrCast(@alignCast(ch.region.bytes.ptr + ch.layout.ctrl));
    }
    fn ackWord(ch: *BulkChannel, peer: usize) *u32 {
        return @ptrCast(@alignCast(ch.region.bytes.ptr + ch.layout.ackAt(peer)));
    }
    fn drain(ch: *BulkChannel, h: usize) !void {
        const x = &ch.hcas[h];
        var wc: [32]verbs.Wc = undefined;
        const n = verbs.opsCall(verbs.PollCq, x.ctx.?, verbs.ops_poll_cq)(x.cq.?, wc.len, &wc);
        if (n < 0) return error.ProxyFailed;
        for (wc[0..@intCast(n)]) |w| {
            if (w.status != 0) return error.ProxyFailed;
            x.outstanding -= 1;
            if ((w.wr_id & ack_wr_bit) == 0) ch.pending_rem[@as(u32, @truncate(w.wr_id >> 8)) & 3] -|= 1;
        }
        while (ch.done_seq != ch.last_posted and ch.pending_rem[(ch.done_seq +% 1) & 3] == 0) {
            ch.done_seq +%= 1;
            @atomicStore(u32, &ch.ctrl()[c_send_done], ch.done_seq, .release);
        }
    }
    fn postAcks(ch: *BulkChannel, consumed: u32) !void {
        for (0..ch.world - 1) |step| {
            const dst = cyclicPeer(ch.rank, ch.world, step);
            try ch.postInline(dst, 0, ack_wr_bit | dst, consumed, ch.layout.ackAt(peerIndex(dst, ch.rank)));
        }
        ch.last_acked = consumed;
    }
    fn peersHaveCredit(ch: *BulkChannel, seq: u32) bool {
        const need = seq -% slots;
        for (0..ch.world - 1) |p| if (@as(i32, @bitCast(@atomicLoad(u32, ch.ackWord(p), .acquire) -% need)) < 0) return false;
        return true;
    }
    fn postPiece(ch: *BulkChannel, seq: u32) !void {
        const slot: usize = seq & 1;
        const meta = ch.ctrl() + c_slot_meta + slot * c_meta_stride;
        const mode = @atomicLoad(u32, &meta[0], .acquire);
        const piece_idx = @atomicLoad(u32, &meta[10], .acquire);
        const base = @intFromPtr(ch.region.bytes.ptr);
        ch.pending_rem[seq & 3] = (@as(u32, ch.world) - 1) * ch.plan.stripes;
        var seq_copy: u32 = seq;
        for (0..ch.world - 1) |step| {
            const dst = cyclicPeer(ch.rank, ch.world, step);
            const p = peerIndex(ch.rank, dst);
            const me = peerIndex(dst, ch.rank);
            const nbytes = @atomicLoad(u32, &meta[2 + p], .acquire);
            if (nbytes > ch.layout.slot_bytes) return error.ProxyFailed;
            const src_peer: usize = if (mode == mode_broadcast) 0 else p;
            const sp = splitBalanced(nbytes, ch.plan.stripes, @intCast(p), piece_idx);
            for (0..ch.plan.stripes) |s| {
                const hi = ch.plan.pairs[dst].mine[s];
                const x = &ch.hcas[hi];
                while (x.outstanding >= send_depth / 2) try ch.drain(hi);
                const id: u64 = (@as(u64, seq) << 8) | dst;
                var flag_sge: verbs.Sge = .{ .addr = @intFromPtr(&seq_copy), .length = 4, .lkey = 0 };
                var flag_wr: verbs.SendWr = .{ .wr_id = id, .sg_list = &flag_sge, .num_sge = 1, .opcode = verbs.wr_rdma_write, .send_flags = verbs.send_signaled | verbs.send_inline, .remote_addr = ch.peer_addr[p] + ch.layout.flagAt(slot, me, s, ch.plan.stripes), .rkey = ch.peer_rkey[p][s] };
                var data_sge: verbs.Sge = .{ .addr = base + ch.layout.sendAt(slot, src_peer) + sp[s].offset, .length = sp[s].len, .lkey = x.mr.?.lkey };
                var data_wr: verbs.SendWr = .{ .wr_id = id, .next = &flag_wr, .sg_list = &data_sge, .num_sge = 1, .opcode = verbs.wr_rdma_write, .remote_addr = ch.peer_addr[p] + ch.layout.recvAt(slot, me) + sp[s].offset, .rkey = ch.peer_rkey[p][s] };
                var bad: ?*verbs.SendWr = null;
                if (verbs.opsCall(verbs.PostSend, x.ctx.?, verbs.ops_post_send)(x.qp[p].?, if (sp[s].len > 0) &data_wr else &flag_wr, &bad) != 0) return error.ProxyFailed;
                x.outstanding += 1;
            }
        }
        ch.last_posted = seq;
    }
    fn proxy(ch: *BulkChannel) void {
        const c = ch.ctrl();
        var idle: u64 = 0;
        while (ch.running.load(.monotonic)) {
            if (@atomicLoad(u32, &c[c_abort], .monotonic) != 0) return;
            for (0..ch.n_hca) |h| ch.drain(h) catch return ch.failProxy();
            const consumed = @atomicLoad(u32, &c[c_consumed], .acquire);
            if (consumed != ch.last_acked) {
                ch.postAcks(consumed) catch return ch.failProxy();
                idle = 0;
            }
            const seq = @atomicLoad(u32, &c[c_seq], .acquire);
            if (seq != ch.last_posted) {
                if (seq -% ch.last_posted > slots) return ch.failProxy();
                if (ch.peersHaveCredit(ch.last_posted +% 1)) {
                    ch.postPiece(ch.last_posted +% 1) catch return ch.failProxy();
                    idle = 0;
                    continue;
                }
            }
            idle += 1;
            if (idle >= idle_spins) nap.pause() else std.atomic.spinLoopHint();
        }
    }
    fn failProxy(ch: *BulkChannel) void {
        const c = ch.ctrl();
        @atomicStore(u32, &c[c_proxy_err], 1, .release);
        @atomicStore(u32, &c[c_abort], 1, .release);
        ch.failed.store(true, .release);
    }
    /// Whether work may still be issued: a device or proxy error latches `failed`; an abort or stopped proxy is final.
    fn usable(ch: *BulkChannel) Error!void {
        const c = ch.ctrl();
        const device_error = @atomicLoad(u32, &c[c_error], .acquire) != 0;
        if (device_error or @atomicLoad(u32, &c[c_proxy_err], .acquire) != 0) ch.failed.store(true, .release);
        if (ch.failed.load(.acquire)) return error.ProxyFailed;
        if (@atomicLoad(u32, &c[c_abort], .acquire) != 0 or !ch.running.load(.acquire)) return error.ChannelAborted;
    }
    fn runWith(ch: *BulkChannel, f: Function, stream: abi.Stream, bytes: usize, cap: usize, tuple: anytype) !void {
        try ch.usable();
        const plan = PiecePlan.of(bytes, cap);
        const b = ch.region_dev;
        var a: launch.Args = .{};
        inline for (tuple) |v| a.add(v);
        a.add(BulkRegion{ .recv = b + ch.layout.recv, .flags = b + ch.layout.flags, .send = b + ch.layout.send, .ctrl = b + ch.layout.ctrl, .counters = ch.counters.ptr, .slot_bytes = @intCast(ch.layout.slot_bytes), .spin_limit = spin_limit, .rank = ch.rank, .world = ch.world, .stripes = @intCast(ch.plan.stripes), .klass = plan.klass });
        try launch.launch(f, .{ .grid = .{ .x = plan.grid }, .block = .{ .x = threads } }, .{ .handle = stream, .d = ch.d }, &a);
        ch.ops += 1;
    }
    /// Pipelined bulk all-gather: arbitrary 1-byte/16-byte aligned shard_bytes per rank into recv[world, shard_bytes].
    pub fn allGatherBulk(ch: *BulkChannel, stream: abi.Stream, send: abi.DevicePtr, recv: abi.DevicePtr, shard_bytes: usize) !void {
        if (shard_bytes == 0) return;
        _ = try extent(&.{ ch.world, shard_bytes });
        try ch.runWith(ch.f_all_gather, stream, shard_bytes, ch.layout.slot_bytes, .{ send, recv, @as(i64, @intCast(shard_bytes)) });
    }
    /// Pipelined bulk row-sharded FP32 reduce-scatter summed in ascending rank order 0..W-1 (optional BF16 rounding).
    pub fn reduceScatterF32(ch: *BulkChannel, stream: abi.Stream, partial: abi.DevicePtr, out: abi.DevicePtr, rows: usize, cols: usize, out_bf16: bool) !void {
        if (rows == 0 or cols == 0) return;
        _ = try extent(&.{ rows, cols, 4 });
        try ch.runWith(ch.f_reduce_scatter, stream, ((rows + ch.world - 1) / ch.world) * cols * 4, (ch.layout.slot_bytes / 16) * 16, .{ partial, out, @as(i64, @intCast(rows)), @as(i64, @intCast(cols)), @as(i32, @intFromBool(out_bf16)) });
    }
    /// Pipelined row-sliced 1-byte all-to-all over [rows, row_bytes] -> [world, rq, row_bytes].
    pub fn allToAllU8(ch: *BulkChannel, stream: abi.Stream, send: abi.DevicePtr, recv: abi.DevicePtr, rows: usize, row_bytes: usize) !void {
        if (rows == 0 or row_bytes == 0) return;
        _ = try extent(&.{ rows, row_bytes });
        _ = try extent(&.{ ch.world, (rows + ch.world - 1) / ch.world, row_bytes });
        try ch.runWith(ch.f_all_to_all, stream, ((rows + ch.world - 1) / ch.world) * row_bytes, ch.layout.slot_bytes, .{ send, recv, @as(i64, @intCast(rows)), @as(i64, @intCast(row_bytes)) });
    }
    /// Fused MoE combine + reduce-scatter over BF16 dout + shout for column group [col0, col0 + cols).
    pub fn moeCombineReduceScatter(ch: *BulkChannel, stream: abi.Stream, params: MoeCombineParams) !void {
        if (params.rows <= 0 or params.cols <= 0) return;
        try checkCombine(params);
        _ = try extent(&.{ @intCast(params.rows), @intCast(params.cols), 4 });
        const bytes = ((@as(usize, @intCast(params.rows)) + ch.world - 1) / ch.world) * @as(usize, @intCast(params.cols)) * 4;
        try ch.runWith(ch.f_moe_combine_rs, stream, bytes, (ch.layout.slot_bytes / 16) * 16, .{params});
    }
    pub fn check(ch: *BulkChannel) !void {
        const c = ch.ctrl();
        if (@atomicLoad(u32, &c[c_error], .acquire) == 0 and @atomicLoad(u32, &c[c_proxy_err], .acquire) == 0 and !ch.failed.load(.acquire)) return;
        return error.ProxyFailed;
    }
    pub fn abort(ch: *BulkChannel) void {
        @atomicStore(u32, &ch.ctrl()[c_abort], 1, .release);
        ch.running.store(false, .release);
    }
    fn teardown(ch: *BulkChannel) void {
        ch.abort();
        if (ch.thread) |t| t.join();
        ch.thread = null;
        ch.closeHcas();
        ch.module.unload();
        ch.counters.free();
        ch.region.free();
        ch.lib.close();
    }
    pub fn deinit(ch: *BulkChannel) void {
        ch.teardown();
        ch.gpa.destroy(ch);
    }
};

test {
    _ = @import("roce_bulk_test.zig");
}
