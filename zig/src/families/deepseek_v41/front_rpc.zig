//! 100G MCDMA RoCE RPC bridge between CUDA front stage (layers 0..31) and Metal EXL3 tail (layers 32..39).
const std = @import("std");
const fabric = @import("fabric");
const env = @import("sys").environment;
const geo = @import("handoff/geometry.zig");
const stage = @import("stage_range.zig");

pub const PoolRow = [geo.cuda_record_bytes]u8;
pub const KeyRow = [geo.cuda_index_fp8_bytes]u8;

pub const residual_words_per_row: usize = 20480; // 4 * 5120 bf16
pub const residual_bytes_per_row: usize = residual_words_per_row * 2; // 40,960 B
pub const premix_words_per_row: usize = 4; // 4 f32
pub const premix_bytes_per_row: usize = premix_words_per_row * 4; // 16 B
pub const cand_blocks: usize = 2048;
pub const cand_bytes_per_row: usize = cand_blocks * 4; // 8,192 B
pub const kv_row_bytes: usize = geo.cuda_record_bytes + geo.cuda_index_fp8_bytes; // 716 B

/// Single-packet RDMA payload cap (8 MiB): fits prompt ids, 127-row CED tail, 16-row verify, or 8192 KV rows.
pub const max_payload: usize = 8 * 1024 * 1024;
pub const max_kv_chunk: usize = 8192;
pub const rpc_timeout_ns: u64 = 300 * std.time.ns_per_s;

pub const Cmd = enum(u32) {
    reset = 1,
    prefill = 2,
    window = 3,
    keep = 4,
    shutdown = 5,
};

pub const Status = enum(u32) {
    ok = 0,
    bad_request = 1,
    position_mismatch = 2,
    failed = 3,
};

pub const LinkConfig = struct {
    arena: std.heap.ArenaAllocator,
    library: [:0]const u8,
    rank: u32,
    ranks: u32,
    peer: u32,
    links: []const fabric.mcdma.Link,

    pub fn deinit(c: *LinkConfig) void {
        c.arena.deinit();
    }
};

/// Parse a stage-link JSON descriptor without typed JSON int parsing (keeps macOS compiler-rt clean).
pub fn parseLinkConfig(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !LinkConfig {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(raw);
    const peer_override = try env.read(?u32, "TF_DSV41_STAGE_PEER", null);
    return parseLinkConfigSlice(gpa, raw, peer_override);
}

pub fn parseLinkConfigSlice(gpa: std.mem.Allocator, raw: []const u8, peer_override: ?u32) !LinkConfig {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{ .parse_numbers = false });
    if (parsed.value != .object) return error.InvalidConfig;
    const obj = parsed.value.object;
    const lib_val = obj.get("library") orelse return error.InvalidConfig;
    if (lib_val != .string or lib_val.string.len == 0) return error.InvalidConfig;
    const library = try a.dupeSentinel(u8, lib_val.string, 0);
    const rank = try jsonU32(obj.get("rank") orelse return error.InvalidConfig);
    const links_val = obj.get("links") orelse return error.InvalidConfig;
    if (links_val != .array or links_val.array.items.len == 0) return error.InvalidConfig;

    var max_rank: u32 = rank;
    const links = try a.alloc(fabric.mcdma.Link, links_val.array.items.len);
    for (links_val.array.items, links) |item, *dst| {
        if (item != .object) return error.InvalidConfig;
        const lo = item.object;
        const peer = try jsonU32(lo.get("peer") orelse return error.InvalidConfig);
        max_rank = @max(max_rank, peer);
        const dev = try jsonStrZ(a, lo.get("device") orelse return error.InvalidConfig);
        const via = try jsonStrZ(a, lo.get("via") orelse return error.InvalidConfig);
        const name = try jsonStrZ(a, lo.get("name") orelse return error.InvalidConfig);
        const port: u16 = @intCast(try jsonU32(lo.get("port") orelse return error.InvalidConfig));
        const peer_port: u16 = if (lo.get("peer_port")) |v| @intCast(try jsonU32(v)) else 0;
        const gid: c_int = if (lo.get("gid")) |v| try jsonI32(v) else 1;
        const mtu: c_int = if (lo.get("mtu")) |v| try jsonI32(v) else 1024;
        var kind: ?fabric.rdma.LinkKind = null;
        if (lo.get("kind")) |kv| {
            if (kv == .string) {
                if (std.mem.eql(u8, kv.string, "cx5")) kind = .cx5 else if (std.mem.eql(u8, kv.string, "tb5")) kind = .tb5;
            }
        }
        dst.* = .{
            .peer = peer,
            .device = dev,
            .via = via,
            .port = port,
            .peer_port = peer_port,
            .name = name,
            .gid = gid,
            .mtu = mtu,
            .kind = kind,
        };
    }
    const ranks: u32 = if (obj.get("ranks")) |rv| try jsonU32(rv) else max_rank + 1;
    var peer = links[0].peer;
    if (peer_override) |want| {
        peer = want;
    } else if (links.len > 1) {
        for (links) |l| {
            if (std.mem.indexOf(u8, l.name, "mac") != null) {
                peer = l.peer;
                break;
            }
        }
    }
    return .{
        .arena = arena,
        .library = library,
        .rank = rank,
        .ranks = ranks,
        .peer = peer,
        .links = links,
    };
}

fn jsonStrZ(a: std.mem.Allocator, v: std.json.Value) ![:0]const u8 {
    if (v != .string or v.string.len == 0) return error.InvalidConfig;
    return a.dupeSentinel(u8, v.string, 0);
}

fn jsonU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else error.InvalidConfig,
        .number_string, .string => |s| std.fmt.parseInt(u32, s, 10) catch error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

fn jsonI32(v: std.json.Value) !c_int {
    return switch (v) {
        .integer => |n| if (n >= std.math.minInt(i32) and n <= std.math.maxInt(i32)) @intCast(n) else error.InvalidConfig,
        .number_string, .string => |s| std.fmt.parseInt(i32, s, 10) catch error.InvalidConfig,
        else => error.InvalidConfig,
    };
}

/// Thin RDMA packet transport wrapping mcdma.Endpoint + fabric.packet.Peer.
pub const Channel = struct {
    gpa: std.mem.Allocator,
    cfg: LinkConfig,
    ep: *fabric.mcdma.Endpoint,
    peer: fabric.packet.Peer,
    round: u64 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Channel {
        var cfg = try parseLinkConfig(gpa, io, path);
        errdefer cfg.deinit();
        const layout = try fabric.packet.Layout.init(cfg.ranks, max_payload);
        const staging = std.mem.alignForward(usize, fabric.packet.header_bytes + max_payload + 256, fabric.mcdma.alignment);
        const ep = try fabric.mcdma.Endpoint.create(gpa, cfg.library, .{
            .rank = cfg.rank,
            .ranks = cfg.ranks,
            .window_bytes = layout.total,
            .staging_bytes = staging,
            .links = cfg.links,
            .timeout_ns = rpc_timeout_ns,
            .connect_timeout_ns = rpc_timeout_ns,
        });
        errdefer ep.deinit();
        var peer = try fabric.packet.Peer.init(ep.rdma(), cfg.peer, layout);
        peer.timeout_ns = rpc_timeout_ns;
        return .{ .gpa = gpa, .cfg = cfg, .ep = ep, .peer = peer };
    }

    pub fn close(ch: *Channel) void {
        ch.ep.deinit();
        ch.cfg.deinit();
    }

    pub fn sendBytes(ch: *Channel, bytes: []const u8) !void {
        ch.round += 1;
        try ch.peer.send(.{
            .kind = .control,
            .dtype = .u8,
            .source = ch.cfg.rank,
            .destination = ch.cfg.peer,
            .round = ch.round,
            .rows = 1,
            .columns = @intCast(bytes.len),
            .planes = 1,
        }, bytes);
    }

    pub fn recvBytes(ch: *Channel) !fabric.packet.Received {
        return ch.peer.receive(rpc_timeout_ns);
    }

    pub fn release(ch: *Channel) !void {
        try ch.peer.release();
    }
};

pub fn writeU32(dst: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, dst[off..][0..4], v, .little);
}

pub fn readU32(src: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, src[off..][0..4], .little);
}

pub const PrefillResult = struct {
    pos_end: u32,
    tail_r0: u32,
    tail_m: u32,
    has_cand: bool,
    residual: []u16,
    premix: []u32,
    tail_pool: []PoolRow,
    tail_keys: []KeyRow,
    candidates: ?[]i32,
};

pub const WindowResult = struct {
    rows: u32,
    pool: []PoolRow,
    keys: []KeyRow,
    residual: []u16,
    premix: []u32,
    candidates: ?[]i32,
};

/// Sentinel value in Cmd.window's piggybacked `prev_keep` field meaning "no pending keep to commit".
pub const no_keep: u32 = std.math.maxInt(u32) - 1;

/// Tail-side RPC client driving the CUDA front stage over 100G MCDMA RoCE.
pub const Client = struct {
    gpa: std.mem.Allocator,
    ch: Channel,
    tx: []u8,
    residual: []u16,
    premix: []u32,
    pool: []PoolRow,
    keys: []KeyRow,
    cand: []i32,
    pending_keep: ?u32 = null,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !*Client {
        const c = try gpa.create(Client);
        errdefer gpa.destroy(c);
        var ch = try Channel.open(gpa, io, path);
        errdefer ch.close();
        const tx = try gpa.alloc(u8, max_payload);
        errdefer gpa.free(tx);
        const residual = try gpa.alloc(u16, stage.max_window * residual_words_per_row);
        errdefer gpa.free(residual);
        const premix = try gpa.alloc(u32, stage.max_window * premix_words_per_row);
        errdefer gpa.free(premix);
        const pool = try gpa.alloc(PoolRow, stage.max_window);
        errdefer gpa.free(pool);
        const keys = try gpa.alloc(KeyRow, stage.max_window);
        errdefer gpa.free(keys);
        const cand = try gpa.alloc(i32, stage.max_window * cand_blocks);
        errdefer gpa.free(cand);
        c.* = .{
            .gpa = gpa,
            .ch = ch,
            .tx = tx,
            .residual = residual,
            .premix = premix,
            .pool = pool,
            .keys = keys,
            .cand = cand,
            .pending_keep = null,
        };
        return c;
    }

    pub fn close(c: *Client) void {
        c.ch.close();
        c.gpa.free(c.tx);
        c.gpa.free(c.residual);
        c.gpa.free(c.premix);
        c.gpa.free(c.pool);
        c.gpa.free(c.keys);
        c.gpa.free(c.cand);
        c.gpa.destroy(c);
    }

    pub fn reset(c: *Client) !void {
        c.pending_keep = null;
        var req: [4]u8 = undefined;
        writeU32(&req, 0, @backingInt(Cmd.reset));
        try c.ch.sendBytes(&req);
        const rec = try c.ch.recvBytes();
        defer c.ch.release() catch {};
        if (rec.payload.len < 4 or readU32(rec.payload, 0) != @backingInt(Status.ok)) return error.FrontStageFailed;
    }

    /// Run CED prefill [0..ids.len) on the front stage, streaming layer-20 KV chunks past `tail_have_kv` via `on_kv`.
    pub fn prefill(
        c: *Client,
        ids: []const u32,
        tail_have_kv: u32,
        ctx: *anyopaque,
        on_kv: *const fn (ctx: *anyopaque, first: u32, pool: []const PoolRow, keys: []const KeyRow) anyerror!void,
    ) !PrefillResult {
        c.pending_keep = null;
        if (ids.len == 0) return error.InvalidPrefillChunk;
        const max_ids_per_pkt = (max_payload - 12) / 4;
        if (ids.len > max_ids_per_pkt) return error.ContextFull;
        writeU32(c.tx, 0, @backingInt(Cmd.prefill));
        writeU32(c.tx, 4, @intCast(ids.len));
        writeU32(c.tx, 8, tail_have_kv);
        const id_bytes = std.mem.sliceAsBytes(ids);
        @memcpy(c.tx[12..][0..id_bytes.len], id_bytes);
        try c.ch.sendBytes(c.tx[0 .. 12 + id_bytes.len]);

        // 1. Header packet: [status, pos_end, tail_r0, tail_m, has_cand, kv_rows]
        var pos_end: u32 = 0;
        var tail_r0: u32 = 0;
        var tail_m: u32 = 0;
        var has_cand: bool = false;
        var kv_rows: u32 = 0;
        {
            const rec = try c.ch.recvBytes();
            defer c.ch.release() catch {};
            if (rec.payload.len < 24) return error.FrontStageProtocol;
            if (readU32(rec.payload, 0) != @backingInt(Status.ok)) return error.FrontStageFailed;
            pos_end = readU32(rec.payload, 4);
            tail_r0 = readU32(rec.payload, 8);
            tail_m = readU32(rec.payload, 12);
            has_cand = readU32(rec.payload, 16) != 0;
            kv_rows = readU32(rec.payload, 20);
            if (tail_m > stage.max_window) return error.FrontStageProtocol;
        }

        // 2. Stream layer-20 KV+index chunks; retain the last `tail_m` rows for tail_input.Input.
        const chunk_pool = try c.gpa.alloc(PoolRow, max_kv_chunk);
        defer c.gpa.free(chunk_pool);
        const chunk_keys = try c.gpa.alloc(KeyRow, max_kv_chunk);
        defer c.gpa.free(chunk_keys);
        var received_kv: u32 = 0;
        while (received_kv < kv_rows) {
            const rec = try c.ch.recvBytes();
            defer c.ch.release() catch {};
            if (rec.payload.len < 4) return error.FrontStageProtocol;
            const n = readU32(rec.payload, 0);
            if (n == 0 or n > max_kv_chunk or received_kv + n > kv_rows) return error.FrontStageProtocol;
            const p_bytes = @as(usize, n) * geo.cuda_record_bytes;
            const k_bytes = @as(usize, n) * geo.cuda_index_fp8_bytes;
            if (rec.payload.len != 4 + p_bytes + k_bytes) return error.FrontStageProtocol;
            @memcpy(std.mem.sliceAsBytes(chunk_pool[0..n]), rec.payload[4..][0..p_bytes]);
            @memcpy(std.mem.sliceAsBytes(chunk_keys[0..n]), rec.payload[4 + p_bytes ..][0..k_bytes]);
            const first = (pos_end - kv_rows) + received_kv;
            try on_kv(ctx, first, chunk_pool[0..n], chunk_keys[0..n]);
            const chunk_end = first + n;
            const ov_lo = @max(first, tail_r0);
            const ov_hi = @min(chunk_end, pos_end);
            if (ov_hi > ov_lo) {
                const dst_off = ov_lo - tail_r0;
                const src_off = ov_lo - first;
                const cnt = ov_hi - ov_lo;
                @memcpy(c.pool[dst_off..][0..cnt], chunk_pool[src_off..][0..cnt]);
                @memcpy(c.keys[dst_off..][0..cnt], chunk_keys[src_off..][0..cnt]);
            }
            received_kv += n;
        }

        // 3. Receive layer-32 boundary + optional layer-20 candidates for the `tail_m` tail rows.
        if (tail_m > 0) {
            const rec = try c.ch.recvBytes();
            defer c.ch.release() catch {};
            const r_bytes = @as(usize, tail_m) * residual_bytes_per_row;
            const m_bytes = @as(usize, tail_m) * premix_bytes_per_row;
            const c_bytes = if (has_cand) @as(usize, tail_m) * cand_bytes_per_row else 0;
            if (rec.payload.len != 8 + r_bytes + m_bytes + c_bytes) return error.FrontStageProtocol;
            if (readU32(rec.payload, 0) != tail_m) return error.FrontStageProtocol;
            var off: usize = 8;
            @memcpy(std.mem.sliceAsBytes(c.residual[0 .. @as(usize, tail_m) * residual_words_per_row]), rec.payload[off..][0..r_bytes]);
            off += r_bytes;
            @memcpy(std.mem.sliceAsBytes(c.premix[0 .. @as(usize, tail_m) * premix_words_per_row]), rec.payload[off..][0..m_bytes]);
            off += m_bytes;
            if (has_cand) {
                @memcpy(std.mem.sliceAsBytes(c.cand[0 .. @as(usize, tail_m) * cand_blocks]), rec.payload[off..][0..c_bytes]);
            }
        }

        return .{
            .pos_end = pos_end,
            .tail_r0 = tail_r0,
            .tail_m = tail_m,
            .has_cand = has_cand,
            .residual = c.residual[0 .. @as(usize, tail_m) * residual_words_per_row],
            .premix = c.premix[0 .. @as(usize, tail_m) * premix_words_per_row],
            .tail_pool = c.pool[0..tail_m],
            .tail_keys = c.keys[0..tail_m],
            .candidates = if (has_cand) c.cand[0 .. @as(usize, tail_m) * cand_blocks] else null,
        };
    }

    /// Run a 1..16-row graphed decode/verify window on the front stage, piggybacking any pending keep to save 1 RTT.
    pub fn window(c: *Client, pos: u32, ids: []const u32, want_cand: bool) !WindowResult {
        if (ids.len == 0 or ids.len > stage.max_window) return error.BadWindow;
        const n: u32 = @intCast(ids.len);
        const prev_keep = c.pending_keep orelse no_keep;
        c.pending_keep = null;
        const req_len = encodeWindowReq(c.tx, pos, ids, want_cand, prev_keep);
        try c.ch.sendBytes(c.tx[0..req_len]);

        const rec = try c.ch.recvBytes();
        defer c.ch.release() catch {};
        if (rec.payload.len < 12) return error.FrontStageProtocol;
        const status = readU32(rec.payload, 0);
        if (status == @backingInt(Status.position_mismatch)) return error.PositionMismatch;
        if (status != @backingInt(Status.ok)) return error.FrontStageFailed;
        const got_n = readU32(rec.payload, 4);
        const got_cand = readU32(rec.payload, 8) != 0;
        if (got_n != n or got_cand != want_cand) return error.FrontStageProtocol;
        const p_bytes = @as(usize, n) * geo.cuda_record_bytes;
        const k_bytes = @as(usize, n) * geo.cuda_index_fp8_bytes;
        const r_bytes = @as(usize, n) * residual_bytes_per_row;
        const m_bytes = @as(usize, n) * premix_bytes_per_row;
        const c_bytes = if (want_cand) @as(usize, n) * cand_bytes_per_row else 0;
        if (rec.payload.len != 12 + p_bytes + k_bytes + r_bytes + m_bytes + c_bytes) return error.FrontStageProtocol;
        var off: usize = 12;
        @memcpy(std.mem.sliceAsBytes(c.pool[0..n]), rec.payload[off..][0..p_bytes]);
        off += p_bytes;
        @memcpy(std.mem.sliceAsBytes(c.keys[0..n]), rec.payload[off..][0..k_bytes]);
        off += k_bytes;
        @memcpy(std.mem.sliceAsBytes(c.residual[0 .. @as(usize, n) * residual_words_per_row]), rec.payload[off..][0..r_bytes]);
        off += r_bytes;
        @memcpy(std.mem.sliceAsBytes(c.premix[0 .. @as(usize, n) * premix_words_per_row]), rec.payload[off..][0..m_bytes]);
        off += m_bytes;
        if (want_cand) {
            @memcpy(std.mem.sliceAsBytes(c.cand[0 .. @as(usize, n) * cand_blocks]), rec.payload[off..][0..c_bytes]);
        }
        return .{
            .rows = n,
            .pool = c.pool[0..n],
            .keys = c.keys[0..n],
            .residual = c.residual[0 .. @as(usize, n) * residual_words_per_row],
            .premix = c.premix[0 .. @as(usize, n) * premix_words_per_row],
            .candidates = if (want_cand) c.cand[0 .. @as(usize, n) * cand_blocks] else null,
        };
    }

    /// Defer committing `accepted + 1` rows on the front stage until the next `window` RPC (1 RDMA RTT instead of 2).
    pub fn keep(c: *Client, accepted: u32) !u32 {
        if (c.pending_keep) |prev| try c.flushKeep(prev);
        c.pending_keep = accepted;
        return 0;
    }

    fn flushKeep(c: *Client, accepted: u32) !void {
        var req: [8]u8 = undefined;
        writeU32(&req, 0, @backingInt(Cmd.keep));
        writeU32(&req, 4, accepted);
        try c.ch.sendBytes(&req);
        const rec = try c.ch.recvBytes();
        defer c.ch.release() catch {};
        if (rec.payload.len < 8 or readU32(rec.payload, 0) != @backingInt(Status.ok)) return error.FrontStageFailed;
    }

    pub fn drop(c: *Client) !void {
        _ = try c.keep(std.math.maxInt(u32));
    }

    pub fn shutdown(c: *Client) !void {
        c.pending_keep = null;
        var req: [4]u8 = undefined;
        writeU32(&req, 0, @backingInt(Cmd.shutdown));
        try c.ch.sendBytes(&req);
    }
};

pub fn encodeWindowReq(dst: []u8, pos: u32, ids: []const u32, want_cand: bool, prev_keep: u32) usize {
    writeU32(dst, 0, @backingInt(Cmd.window));
    writeU32(dst, 4, pos);
    writeU32(dst, 8, @intCast(ids.len));
    writeU32(dst, 12, @intFromBool(want_cand));
    writeU32(dst, 16, prev_keep);
    const id_bytes = std.mem.sliceAsBytes(ids);
    @memcpy(dst[20..][0..id_bytes.len], id_bytes);
    return 20 + id_bytes.len;
}

test "EXL3 stage RPC parses link descriptors, selects peer, and frames piggybacked window keeps" {
    const t = std.testing;
    const raw =
        \\{
        \\  "library": "/opt/mcdma/libmcdma.so",
        \\  "rank": 0,
        \\  "ranks": 3,
        \\  "links": [
        \\    {"peer": 1, "device": "roce0", "via": "eth0/fe80::200:5eff:fe00:5302", "name": "pair-link", "port": 18610, "gid": 3, "mtu": 4096, "kind": "cx5"},
        \\    {"peer": 2, "device": "roce1", "via": "eth0/fe80::200:5eff:fe00:5303", "name": "mac-tail", "port": 18620, "peer_port": 18621, "kind": "tb5"}
        \\  ]
        \\}
    ;
    var cfg = try parseLinkConfigSlice(t.allocator, raw, null);
    defer cfg.deinit();
    try t.expectEqualStrings("/opt/mcdma/libmcdma.so", cfg.library);
    try t.expectEqual(@as(u32, 0), cfg.rank);
    try t.expectEqual(@as(u32, 3), cfg.ranks);
    try t.expectEqual(@as(u32, 2), cfg.peer);
    try t.expectEqual(@as(usize, 2), cfg.links.len);
    try t.expectEqual(fabric.rdma.LinkKind.cx5, cfg.links[0].kind.?);
    try t.expectEqual(fabric.rdma.LinkKind.tb5, cfg.links[1].kind.?);
    try t.expectEqual(@as(u16, 18621), cfg.links[1].peer_port);

    var overridden = try parseLinkConfigSlice(t.allocator, raw, 1);
    defer overridden.deinit();
    try t.expectEqual(@as(u32, 1), overridden.peer);

    try t.expectError(error.InvalidConfig, parseLinkConfigSlice(t.allocator, "{\"rank\":0,\"links\":[]}", null));

    var pkt: [64]u8 = undefined;
    const ids = [_]u32{ 11, 22, 33 };
    const len = encodeWindowReq(&pkt, 42, &ids, true, 3);
    try t.expectEqual(@as(usize, 32), len);
    try t.expectEqual(@backingInt(Cmd.window), readU32(&pkt, 0));
    try t.expectEqual(@as(u32, 42), readU32(&pkt, 4));
    try t.expectEqual(@as(u32, 3), readU32(&pkt, 8));
    try t.expectEqual(@as(u32, 1), readU32(&pkt, 12));
    try t.expectEqual(@as(u32, 3), readU32(&pkt, 16));
    try t.expectEqual(@as(u32, 11), readU32(&pkt, 20));
    try t.expectEqual(@as(u32, 33), readU32(&pkt, 28));
}
