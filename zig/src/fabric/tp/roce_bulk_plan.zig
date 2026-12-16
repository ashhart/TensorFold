//! Sequence-parallel + dual-HCA stripe planner and deterministic RDMA reference simulator for bulk RoCE collectives.
const std = @import("std");

pub const max_world: usize = 8;
pub const max_peers: usize = max_world - 1;
pub const max_hcas: usize = 2;
pub const slots: usize = 2;

pub const Topology = enum { switched, ring };
pub const Op = enum { all_gather_u8, reduce_scatter_f32, all_to_all_u8, moe_combine_rs };
pub const Stripe = struct { offset: u32 = 0, len: u32 = 0 };
pub const HcaStats = struct { sent: [max_hcas]u64 = .{ 0, 0 }, direct: u64 = 0, relayed: u64 = 0, pieces: usize = 0 };

pub fn peerIndex(rank: usize, peer: usize) usize {
    return if (peer < rank) peer else peer - 1;
}

pub fn senderOf(rank: usize, peer: usize) usize {
    return if (peer < rank) peer else peer + 1;
}

/// Equal row partition [lo, hi): the first `rows % world` ranks take one extra row (matches rank_scatter.share).
pub fn rowShare(rows: usize, world: usize, rank: usize) [2]usize {
    const base = rows / world;
    const extra = rows % world;
    const lo = rank * base + @min(rank, extra);
    return .{ lo, lo + base + @intFromBool(rank < extra) };
}

/// Splits nbytes 50/50 across n_hca (1 or 2), alternating odd remainder by (peer_idx + piece_idx) parity.
pub fn splitDualHca(nbytes: u32, n_hca: u32, peer_idx: u32, piece_idx: u32) [max_hcas]Stripe {
    if (n_hca <= 1 or nbytes == 0) return .{ .{ .offset = 0, .len = nbytes }, .{} };
    const heavy: u32 = (peer_idx +% piece_idx) & 1;
    const len0: u32 = if (nbytes % 16 == 0) blk: {
        const packs = nbytes / 16;
        break :blk (if (heavy == 0) packs - packs / 2 else packs / 2) * 16;
    } else if (heavy == 0) nbytes - nbytes / 2 else nbytes / 2;
    return .{ .{ .offset = 0, .len = len0 }, .{ .offset = len0, .len = nbytes - len0 } };
}

pub fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

pub fn bf16Val(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Sequence-parallel and piece plan over `world` ranks, double-buffered `slot_bytes`, and `topology`.
pub const SequencePlan = struct {
    world: usize,
    rows: usize,
    slot_bytes: usize,
    n_hca: u32 = 2,
    topology: Topology = .switched,

    pub fn shareOf(p: SequencePlan, rank: usize) [2]usize {
        return rowShare(p.rows, p.world, rank);
    }
    pub fn maxShareRows(p: SequencePlan) usize {
        return (p.rows + p.world - 1) / p.world;
    }
    pub fn pieceCap(p: SequencePlan, op: Op) usize {
        return switch (op) {
            .reduce_scatter_f32, .moe_combine_rs => (p.slot_bytes / 16) * 16,
            .all_gather_u8, .all_to_all_u8 => p.slot_bytes,
        };
    }
    pub fn pieceCount(p: SequencePlan, op: Op, row_bytes: usize) usize {
        const cap = p.pieceCap(op);
        if (cap == 0 or row_bytes == 0) return 0;
        const max_bytes: usize = switch (op) {
            .all_gather_u8 => p.rows * row_bytes,
            .reduce_scatter_f32, .all_to_all_u8, .moe_combine_rs => p.maxShareRows() * row_bytes,
        };
        return if (max_bytes == 0) 0 else (max_bytes + cap - 1) / cap;
    }
};

/// Inputs for fused MoE combine + reduce-scatter simulation across all ranks on column group [col0, col0 + cols).
pub const MoeInputs = struct {
    dout: []const u16,
    wts: ?[]const f32 = null,
    order: ?[]const i32 = null,
    shout: ?[]const u16 = null,
    full_d: usize,
    col0: usize,
    cols: usize,
    topk: usize,
};

fn combineElem(m: MoeInputs, rows: usize, rank: usize, row: usize, c: usize) f32 {
    const col = m.col0 + c;
    const row_base = (rank * rows + row) * m.topk;
    var acc: f32 = 0.0;
    for (0..m.topk) |k| {
        const slot_k: i32 = if (m.order) |ord| ord[row_base + k] else @intCast(k);
        if (slot_k < 0) continue;
        const idx = row_base + @as(usize, @intCast(slot_k));
        const v = bf16Val(m.dout[idx * m.full_d + col]);
        acc = if (m.wts) |w| @mulAdd(f32, w[idx], v, acc) else acc + v;
    }
    if (m.shout) |sh| acc += bf16Val(sh[(rank * rows + row) * m.full_d + col]);
    return acc;
}

/// Multi-rank double-buffered RDMA fabric simulator enforcing credit custody, stripe flags and topology routing.
pub const FabricSim = struct {
    gpa: std.mem.Allocator,
    plan: SequencePlan,
    peers: usize,
    send_buf: []u8,
    recv_buf: []u8,
    flags: [max_world][slots][max_peers][max_hcas]u32 = @splat(@splat(@splat(@splat(0)))),
    acks: [max_world][max_peers]u32 = @splat(@splat(0)),
    stats: [max_world]HcaStats = @splat(.{}),

    pub fn init(gpa: std.mem.Allocator, plan: SequencePlan) !FabricSim {
        if (plan.world < 2 or plan.world > max_world or plan.slot_bytes < 16 or plan.slot_bytes > std.math.maxInt(u32) or plan.n_hca == 0 or plan.n_hca > max_hcas) return error.InvalidPlan;
        const peers = plan.world - 1;
        const total = plan.world * slots * peers * plan.slot_bytes;
        const send_buf = try gpa.alloc(u8, total);
        errdefer gpa.free(send_buf);
        const recv_buf = try gpa.alloc(u8, total);
        @memset(send_buf, 0);
        @memset(recv_buf, 0);
        return .{ .gpa = gpa, .plan = plan, .peers = peers, .send_buf = send_buf, .recv_buf = recv_buf };
    }

    pub fn deinit(f: *FabricSim) void {
        f.gpa.free(f.send_buf);
        f.gpa.free(f.recv_buf);
    }

    pub fn sendSlice(f: *FabricSim, rank: usize, slot: usize, peer: usize) []u8 {
        const off = ((rank * slots + slot) * f.peers + peer) * f.plan.slot_bytes;
        return f.send_buf[off..][0..f.plan.slot_bytes];
    }

    pub fn recvSlice(f: *const FabricSim, rank: usize, slot: usize, peer: usize) []const u8 {
        const off = ((rank * slots + slot) * f.peers + peer) * f.plan.slot_bytes;
        return f.recv_buf[off..][0..f.plan.slot_bytes];
    }

    fn recvSliceMut(f: *FabricSim, rank: usize, slot: usize, peer: usize) []u8 {
        const off = ((rank * slots + slot) * f.peers + peer) * f.plan.slot_bytes;
        return f.recv_buf[off..][0..f.plan.slot_bytes];
    }

    fn verifyCredits(f: *const FabricSim, seq: u32) !void {
        if (seq <= slots) return;
        const need = seq - slots;
        for (0..f.plan.world) |r| for (0..f.peers) |p| {
            if (f.acks[r][p] < need) return error.CreditUnderflow;
        };
    }

    fn markConsumed(f: *FabricSim, seq: u32) void {
        for (0..f.plan.world) |r| for (0..f.plan.world) |peer| if (peer != r) {
            f.acks[peer][peerIndex(peer, r)] = seq;
        };
    }

    fn verifyFlags(f: *const FabricSim, seq: u32) !void {
        const slot: usize = seq & 1;
        for (0..f.plan.world) |r| for (0..f.peers) |p| for (0..f.plan.n_hca) |h| {
            if (f.flags[r][slot][p][h] != seq) return error.MissingFlag;
        };
    }

    /// Executes one double-buffered RDMA piece across all ranks according to switched or balanced ring routing.
    pub fn transferPiece(f: *FabricSim, seq: u32, piece_idx: u32, broadcast: bool, lens: [max_world][max_peers]u32) !void {
        try f.verifyCredits(seq);
        const w = f.plan.world;
        const slot: usize = seq & 1;
        for (0..w) |r| f.stats[r].pieces += 1;
        switch (f.plan.topology) {
            .switched => {
                for (0..w) |src| for (0..w - 1) |step| {
                    const dst = (src + 1 + step) % w;
                    const p = peerIndex(src, dst);
                    const me = peerIndex(dst, src);
                    const nbytes = lens[src][p];
                    const src_buf = f.sendSlice(src, slot, if (broadcast) 0 else p);
                    const dst_buf = f.recvSliceMut(dst, slot, me);
                    const sp = splitDualHca(nbytes, f.plan.n_hca, @intCast(p), piece_idx);
                    for (0..f.plan.n_hca) |h| {
                        if (sp[h].len > 0) @memcpy(dst_buf[sp[h].offset..][0..sp[h].len], src_buf[sp[h].offset..][0..sp[h].len]);
                        f.flags[dst][slot][me][h] = seq;
                        f.stats[src].sent[h] += sp[h].len;
                        f.stats[src].direct += sp[h].len;
                    }
                };
            },
            .ring => {
                if (broadcast) {
                    for (0..w) |src| {
                        const nbytes = lens[src][0];
                        const src_buf = f.sendSlice(src, slot, 0);
                        const sp = splitDualHca(nbytes, f.plan.n_hca, @intCast(src), piece_idx);
                        for (0..f.plan.n_hca) |h| {
                            var cur = src;
                            for (0..w - 1) |hop| {
                                const nxt = if (h == 0) (cur + 1) % w else (cur + w - 1) % w;
                                const me = peerIndex(nxt, src);
                                const dst_buf = f.recvSliceMut(nxt, slot, me);
                                if (sp[h].len > 0) @memcpy(dst_buf[sp[h].offset..][0..sp[h].len], src_buf[sp[h].offset..][0..sp[h].len]);
                                f.flags[nxt][slot][me][h] = seq;
                                f.stats[cur].sent[h] += sp[h].len;
                                if (hop == 0) f.stats[cur].direct += sp[h].len else f.stats[cur].relayed += sp[h].len;
                                cur = nxt;
                            }
                        }
                    }
                } else {
                    for (0..w) |src| for (0..w) |dst| if (dst != src) {
                        const p = peerIndex(src, dst);
                        const me = peerIndex(dst, src);
                        const nbytes = lens[src][p];
                        const src_buf = f.sendSlice(src, slot, p);
                        const dst_buf = f.recvSliceMut(dst, slot, me);
                        const d_cw = (dst + w - src) % w;
                        const d_ccw = w - d_cw;
                        if (f.plan.n_hca == 1 or d_cw < d_ccw) {
                            f.chargeRingHops(src, d_cw, 0, nbytes);
                            if (nbytes > 0) @memcpy(dst_buf[0..nbytes], src_buf[0..nbytes]);
                        } else if (d_ccw < d_cw) {
                            f.chargeRingHops(src, d_ccw, 1, nbytes);
                            if (nbytes > 0) @memcpy(dst_buf[0..nbytes], src_buf[0..nbytes]);
                        } else {
                            const sp = splitDualHca(nbytes, 2, @intCast(p), piece_idx);
                            f.chargeRingHops(src, d_cw, 0, sp[0].len);
                            f.chargeRingHops(src, d_ccw, 1, sp[1].len);
                            if (sp[0].len > 0) @memcpy(dst_buf[sp[0].offset..][0..sp[0].len], src_buf[sp[0].offset..][0..sp[0].len]);
                            if (sp[1].len > 0) @memcpy(dst_buf[sp[1].offset..][0..sp[1].len], src_buf[sp[1].offset..][0..sp[1].len]);
                        }
                        for (0..f.plan.n_hca) |h| f.flags[dst][slot][me][h] = seq;
                    };
                }
            },
        }
        try f.verifyFlags(seq);
    }

    fn chargeRingHops(f: *FabricSim, src: usize, hops: usize, hca: usize, len: u32) void {
        const w = f.plan.world;
        var cur = src;
        for (0..hops) |hop| {
            f.stats[cur].sent[hca] += len;
            if (hop == 0) f.stats[cur].direct += len else f.stats[cur].relayed += len;
            cur = if (hca == 0) (cur + 1) % w else (cur + w - 1) % w;
        }
    }
};

/// Simulates bulk pipelined all-gather (1B/16B aligned); inputs[r] is shard_bytes, outputs[r] is world * shard_bytes.
pub fn simAllGatherU8(gpa: std.mem.Allocator, plan: SequencePlan, inputs: []const []const u8, shard_bytes: usize, outputs: []const []u8) ![max_world]HcaStats {
    var sim = try FabricSim.init(gpa, plan);
    defer sim.deinit();
    const w = plan.world;
    const cap = plan.pieceCap(.all_gather_u8);
    const pieces = if (shard_bytes == 0) 0 else (shard_bytes + cap - 1) / cap;
    for (0..pieces) |pi| {
        const seq: u32 = @intCast(pi + 1);
        const slot: usize = seq & 1;
        const off = pi * cap;
        const len = @min(cap, shard_bytes - off);
        var lens: [max_world][max_peers]u32 = @splat(@splat(0));
        for (0..w) |r| {
            @memcpy(sim.sendSlice(r, slot, 0)[0..len], inputs[r][off..][0..len]);
            for (0..w - 1) |p| lens[r][p] = @intCast(len);
        }
        try sim.transferPiece(seq, @intCast(pi), true, lens);
        for (0..w) |r| {
            @memcpy(outputs[r][r * shard_bytes + off ..][0..len], inputs[r][off..][0..len]);
            for (0..w - 1) |p| {
                const src = senderOf(r, p);
                @memcpy(outputs[r][src * shard_bytes + off ..][0..len], sim.recvSlice(r, slot, p)[0..len]);
            }
        }
        sim.markConsumed(seq);
    }
    return sim.stats;
}

/// Simulates bulk pipelined FP32 reduce-scatter with strict ascending rank_fold (0..W-1) and BF16 rounding.
pub fn simReduceScatterF32(gpa: std.mem.Allocator, plan: SequencePlan, partials: []const f32, cols: usize, out_f32: []const []f32, out_bf16: []const []u16) ![max_world]HcaStats {
    var sim = try FabricSim.init(gpa, plan);
    defer sim.deinit();
    const w = plan.world;
    const piece_elems = plan.pieceCap(.reduce_scatter_f32) / 4;
    const max_elems = plan.maxShareRows() * cols;
    const pieces = if (max_elems == 0) 0 else (max_elems + piece_elems - 1) / piece_elems;
    for (0..pieces) |pi| {
        const seq: u32 = @intCast(pi + 1);
        const slot: usize = seq & 1;
        const e0 = pi * piece_elems;
        var lens: [max_world][max_peers]u32 = @splat(@splat(0));
        for (0..w) |src| for (0..w - 1) |p| {
            const dst = senderOf(src, p);
            const sh = plan.shareOf(dst);
            const tot = (sh[1] - sh[0]) * cols;
            const ne = if (e0 < tot) @min(piece_elems, tot - e0) else 0;
            if (ne > 0) {
                const src_f = partials[(src * plan.rows + sh[0]) * cols + e0 ..][0..ne];
                @memcpy(sim.sendSlice(src, slot, p)[0 .. ne * 4], std.mem.sliceAsBytes(src_f));
            }
            lens[src][p] = @intCast(ne * 4);
        };
        try sim.transferPiece(seq, @intCast(pi), false, lens);
        for (0..w) |me| {
            const sh = plan.shareOf(me);
            const tot = (sh[1] - sh[0]) * cols;
            const ne = if (e0 < tot) @min(piece_elems, tot - e0) else 0;
            if (ne == 0) continue;
            const my_f = partials[(me * plan.rows + sh[0]) * cols + e0 ..][0..ne];
            for (0..ne) |i| {
                var acc: f32 = if (me == 0) my_f[i] else std.mem.bytesToValue(f32, sim.recvSlice(me, slot, 0)[i * 4 ..][0..4]);
                for (1..w) |r| {
                    const term: f32 = if (r == me) my_f[i] else std.mem.bytesToValue(f32, sim.recvSlice(me, slot, peerIndex(me, r))[i * 4 ..][0..4]);
                    acc += term;
                }
                out_f32[me][e0 + i] = acc;
                out_bf16[me][e0 + i] = bf16Bits(acc);
            }
        }
        sim.markConsumed(seq);
    }
    return sim.stats;
}

/// Simulates bulk pipelined row-sliced 1-byte all-to-all over [rows, row_bytes] -> [world, rq, row_bytes].
pub fn simAllToAllU8(gpa: std.mem.Allocator, plan: SequencePlan, inputs: []const []const u8, row_bytes: usize, outputs: []const []u8) ![max_world]HcaStats {
    var sim = try FabricSim.init(gpa, plan);
    defer sim.deinit();
    const w = plan.world;
    const cap = plan.pieceCap(.all_to_all_u8);
    const pieces = plan.pieceCount(.all_to_all_u8, row_bytes);
    for (0..pieces) |pi| {
        const seq: u32 = @intCast(pi + 1);
        const slot: usize = seq & 1;
        const off = pi * cap;
        var lens: [max_world][max_peers]u32 = @splat(@splat(0));
        for (0..w) |src| for (0..w - 1) |p| {
            const dst = senderOf(src, p);
            const sh = plan.shareOf(dst);
            const tot = (sh[1] - sh[0]) * row_bytes;
            const len = if (off < tot) @min(cap, tot - off) else 0;
            if (len > 0) @memcpy(sim.sendSlice(src, slot, p)[0..len], inputs[src][sh[0] * row_bytes + off ..][0..len]);
            lens[src][p] = @intCast(len);
        };
        try sim.transferPiece(seq, @intCast(pi), false, lens);
        for (0..w) |me| {
            const sh = plan.shareOf(me);
            const tot = (sh[1] - sh[0]) * row_bytes;
            const len = if (off < tot) @min(cap, tot - off) else 0;
            if (len == 0) continue;
            @memcpy(outputs[me][me * tot + off ..][0..len], inputs[me][sh[0] * row_bytes + off ..][0..len]);
            for (0..w - 1) |p| {
                const src = senderOf(me, p);
                @memcpy(outputs[me][src * tot + off ..][0..len], sim.recvSlice(me, slot, p)[0..len]);
            }
        }
        sim.markConsumed(seq);
    }
    return sim.stats;
}

/// Simulates fused MoE combine + reduce-scatter (zero FP32 combine DRAM buffer, strict rank_fold 0..W-1).
pub fn simMoeCombineRs(gpa: std.mem.Allocator, plan: SequencePlan, m: MoeInputs, out_f32: []const []f32, out_bf16: []const []u16) ![max_world]HcaStats {
    var sim = try FabricSim.init(gpa, plan);
    defer sim.deinit();
    const w = plan.world;
    const piece_elems = plan.pieceCap(.moe_combine_rs) / 4;
    const max_elems = plan.maxShareRows() * m.cols;
    const pieces = if (max_elems == 0) 0 else (max_elems + piece_elems - 1) / piece_elems;
    for (0..pieces) |pi| {
        const seq: u32 = @intCast(pi + 1);
        const slot: usize = seq & 1;
        const e0 = pi * piece_elems;
        var lens: [max_world][max_peers]u32 = @splat(@splat(0));
        for (0..w) |src| for (0..w - 1) |p| {
            const dst = senderOf(src, p);
            const sh = plan.shareOf(dst);
            const tot = (sh[1] - sh[0]) * m.cols;
            const ne = if (e0 < tot) @min(piece_elems, tot - e0) else 0;
            const dst_bytes = sim.sendSlice(src, slot, p);
            for (0..ne) |i| {
                const lin = e0 + i;
                const val = combineElem(m, plan.rows, src, sh[0] + lin / m.cols, lin % m.cols);
                @memcpy(dst_bytes[i * 4 ..][0..4], std.mem.asBytes(&val));
            }
            lens[src][p] = @intCast(ne * 4);
        };
        try sim.transferPiece(seq, @intCast(pi), false, lens);
        for (0..w) |me| {
            const sh = plan.shareOf(me);
            const tot = (sh[1] - sh[0]) * m.cols;
            const ne = if (e0 < tot) @min(piece_elems, tot - e0) else 0;
            for (0..ne) |i| {
                const lin = e0 + i;
                const own = combineElem(m, plan.rows, me, sh[0] + lin / m.cols, lin % m.cols);
                var acc: f32 = if (me == 0) own else std.mem.bytesToValue(f32, sim.recvSlice(me, slot, 0)[i * 4 ..][0..4]);
                for (1..w) |r| {
                    const term: f32 = if (r == me) own else std.mem.bytesToValue(f32, sim.recvSlice(me, slot, peerIndex(me, r))[i * 4 ..][0..4]);
                    acc += term;
                }
                out_f32[me][e0 + i] = acc;
                out_bf16[me][e0 + i] = bf16Bits(acc);
            }
        }
        sim.markConsumed(seq);
    }
    return sim.stats;
}

test "all_gather_u8 and all_to_all_u8: multi-piece 1B/16B aligned bit-identity and 50/50 dual-HCA balance" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 2, 3, 4, 8 }) |w| for ([_]Topology{ .switched, .ring }) |topo| {
        for ([_]usize{ 131, 256 }) |shard| {
            const plan: SequencePlan = .{ .world = w, .rows = w, .slot_bytes = 64, .n_hca = 2, .topology = topo };
            var in_bufs: [max_world][]u8 = undefined;
            var out_bufs: [max_world][]u8 = undefined;
            for (0..w) |r| {
                in_bufs[r] = try gpa.alloc(u8, shard);
                out_bufs[r] = try gpa.alloc(u8, w * shard);
                for (in_bufs[r], 0..) |*b, i| b.* = @truncate(31 * r + 7 * i + 3);
            }
            defer for (0..w) |r| {
                gpa.free(in_bufs[r]);
                gpa.free(out_bufs[r]);
            };
            const stats = try simAllGatherU8(gpa, plan, in_bufs[0..w], shard, out_bufs[0..w]);
            for (0..w) |r| {
                for (0..w) |src| try std.testing.expectEqualSlices(u8, in_bufs[src], out_bufs[r][src * shard ..][0..shard]);
                if (topo == .switched) try std.testing.expectEqual(@as(u64, 0), stats[r].relayed);
                if (shard % 32 == 0) try std.testing.expectEqual(stats[r].sent[0], stats[r].sent[1]);
                if (w == 4 and shard == 256) try std.testing.expectEqual(@as(u64, 3 * shard / 2), stats[r].sent[0]);
            }
        }
        const rows = w * 5 + 3;
        const row_b: usize = 35;
        const plan: SequencePlan = .{ .world = w, .rows = rows, .slot_bytes = 96, .n_hca = 2, .topology = topo };
        var in_a: [max_world][]u8 = undefined;
        var out_a: [max_world][]u8 = undefined;
        for (0..w) |r| {
            in_a[r] = try gpa.alloc(u8, rows * row_b);
            for (in_a[r], 0..) |*b, i| b.* = @truncate(17 * r + 11 * i + 5);
            const sh = plan.shareOf(r);
            out_a[r] = try gpa.alloc(u8, w * (sh[1] - sh[0]) * row_b);
        }
        defer for (0..w) |r| {
            gpa.free(in_a[r]);
            gpa.free(out_a[r]);
        };
        const a_stats = try simAllToAllU8(gpa, plan, in_a[0..w], row_b, out_a[0..w]);
        for (0..w) |me| {
            const sh = plan.shareOf(me);
            const tot = (sh[1] - sh[0]) * row_b;
            for (0..w) |src| try std.testing.expectEqualSlices(u8, in_a[src][sh[0] * row_b ..][0..tot], out_a[me][src * tot ..][0..tot]);
            if (topo == .switched) try std.testing.expectEqual(@as(u64, 0), a_stats[me].relayed);
        }
    };
}

test "reduce_scatter_f32: 0-ULP rank_fold bit-identity, dual-HCA 1.5/1.5 quarters on 4-rank switch vs ring" {
    const gpa = std.testing.allocator;
    var sw4_hca0: u64 = 0;
    var rg4_hca0: u64 = 0;
    for ([_]usize{ 2, 3, 4, 8 }) |w| for ([_]Topology{ .switched, .ring }) |topo| {
        const rows = w * 4 + 3;
        const cols: usize = 16;
        const plan: SequencePlan = .{ .world = w, .rows = rows, .slot_bytes = 128, .n_hca = 2, .topology = topo };
        const parts = try gpa.alloc(f32, w * rows * cols);
        defer gpa.free(parts);
        for (0..w) |r| for (0..rows * cols) |i| {
            parts[r * rows * cols + i] = switch (r) {
                0 => 1.0e7,
                1 => -1.0e7,
                else => @as(f32, @floatFromInt((r * 7 + i) % 19 + 1)) * 0.125,
            };
        };
        var out_f: [max_world][]f32 = undefined;
        var out_b: [max_world][]u16 = undefined;
        for (0..w) |r| {
            const sh = plan.shareOf(r);
            out_f[r] = try gpa.alloc(f32, (sh[1] - sh[0]) * cols);
            out_b[r] = try gpa.alloc(u16, (sh[1] - sh[0]) * cols);
        }
        defer for (0..w) |r| {
            gpa.free(out_f[r]);
            gpa.free(out_b[r]);
        };
        const stats = try simReduceScatterF32(gpa, plan, parts, cols, out_f[0..w], out_b[0..w]);
        for (0..w) |me| {
            const sh = plan.shareOf(me);
            for (sh[0]..sh[1]) |row| for (0..cols) |c| {
                const flat = row * cols + c;
                var ref = parts[flat];
                for (1..w) |r| ref += parts[r * rows * cols + flat];
                const at = (row - sh[0]) * cols + c;
                try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(out_f[me][at])));
                try std.testing.expectEqual(bf16Bits(ref), out_b[me][at]);
            };
            if (topo == .switched) try std.testing.expectEqual(@as(u64, 0), stats[me].relayed);
        }
        const even_plan: SequencePlan = .{ .world = w, .rows = w * 4, .slot_bytes = 128, .n_hca = 2, .topology = topo };
        var ef: [max_world][]f32 = undefined;
        var eb: [max_world][]u16 = undefined;
        for (0..w) |r| {
            ef[r] = try gpa.alloc(f32, 4 * cols);
            eb[r] = try gpa.alloc(u16, 4 * cols);
        }
        defer for (0..w) |r| {
            gpa.free(ef[r]);
            gpa.free(eb[r]);
        };
        const ep = try gpa.alloc(f32, w * w * 4 * cols);
        defer gpa.free(ep);
        @memset(ep, 1.0);
        const es = try simReduceScatterF32(gpa, even_plan, ep, cols, ef[0..w], eb[0..w]);
        for (0..w) |r| try std.testing.expectEqual(es[r].sent[0], es[r].sent[1]);
        if (w == 4 and topo == .switched) sw4_hca0 = es[0].sent[0];
        if (w == 4 and topo == .ring) rg4_hca0 = es[0].sent[0];
    };
    const q4: u64 = 4 * 16 * 4;
    try std.testing.expectEqual(3 * q4 / 2, sw4_hca0);
    try std.testing.expectEqual(2 * q4, rg4_hca0);
}

test "moe_combine_rs: 0-ULP bit-identity vs separate FP32 combine + whole-tensor gather+reduce across worlds 2, 3, 4, 8" {
    const gpa = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0xc0ffee_42);
    for ([_]usize{ 2, 3, 4, 8 }) |w| for ([_]Topology{ .switched, .ring }) |topo| {
        const rows = w * 3 + 2;
        const full_d: usize = 40;
        const col0: usize = 8;
        const cols: usize = 24;
        const topk: usize = 4;
        const plan: SequencePlan = .{ .world = w, .rows = rows, .slot_bytes = 96, .n_hca = 2, .topology = topo };
        const dout = try gpa.alloc(u16, w * rows * topk * full_d);
        defer gpa.free(dout);
        const shout = try gpa.alloc(u16, w * rows * full_d);
        defer gpa.free(shout);
        const wts = try gpa.alloc(f32, w * rows * topk);
        defer gpa.free(wts);
        const order = try gpa.alloc(i32, w * rows * topk);
        defer gpa.free(order);
        for (dout) |*x| x.* = bf16Bits((rng.random().float(f32) - 0.5) * 6.0);
        for (shout) |*x| x.* = bf16Bits((rng.random().float(f32) - 0.5) * 3.0);
        for (wts) |*x| x.* = rng.random().float(f32);
        for (0..w * rows) |rr| {
            order[rr * topk + 0] = 2;
            order[rr * topk + 1] = 0;
            order[rr * topk + 2] = if (rr % 5 == 0) -1 else 3;
            order[rr * topk + 3] = 1;
        }
        for ([_]bool{ true, false }) |weighted| {
            const m: MoeInputs = .{ .dout = dout, .wts = if (weighted) wts else null, .order = if (weighted) order else null, .shout = if (weighted) shout else null, .full_d = full_d, .col0 = col0, .cols = cols, .topk = topk };
            const naive_comb = try gpa.alloc(f32, w * rows * cols);
            defer gpa.free(naive_comb);
            for (0..w) |r| for (0..rows) |row| for (0..cols) |c| {
                naive_comb[(r * rows + row) * cols + c] = combineElem(m, rows, r, row, c);
            };
            var out_f: [max_world][]f32 = undefined;
            var out_b: [max_world][]u16 = undefined;
            for (0..w) |r| {
                const sh = plan.shareOf(r);
                out_f[r] = try gpa.alloc(f32, (sh[1] - sh[0]) * cols);
                out_b[r] = try gpa.alloc(u16, (sh[1] - sh[0]) * cols);
            }
            defer for (0..w) |r| {
                gpa.free(out_f[r]);
                gpa.free(out_b[r]);
            };
            const stats = try simMoeCombineRs(gpa, plan, m, out_f[0..w], out_b[0..w]);
            for (0..w) |me| {
                const sh = plan.shareOf(me);
                for (sh[0]..sh[1]) |row| for (0..cols) |c| {
                    var ref = naive_comb[row * cols + c];
                    for (1..w) |r| ref += naive_comb[(r * rows + row) * cols + c];
                    const at = (row - sh[0]) * cols + c;
                    try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(out_f[me][at])));
                    try std.testing.expectEqual(bf16Bits(ref), out_b[me][at]);
                };
                if (topo == .switched) try std.testing.expectEqual(@as(u64, 0), stats[me].relayed);
            }
        }
    };
}

test "FabricSim refuses slot sizes past its u32 piece lengths before sizing or allocating its buffers" {
    const gpa = std.testing.allocator;
    for ([_]usize{ std.math.maxInt(usize) / 2, @as(usize, std.math.maxInt(u32)) + 1 }) |slot| try std.testing.expectError(error.InvalidPlan, FabricSim.init(gpa, .{ .world = 8, .rows = 8, .slot_bytes = slot }));
    var sim = try FabricSim.init(gpa, .{ .world = 2, .rows = 2, .slot_bytes = 1 << 20 });
    sim.deinit();
}
