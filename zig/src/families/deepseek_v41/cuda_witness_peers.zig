//! Two-host TP=2 DeepSeek-V4.1 CUDA execution witness peer facts and fail-closed cross-host agreement over PlanLink.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const dk = @import("dsv41_kernels");
const tp = @import("tp");
const sys = @import("sys");
const engram_pack = @import("engram_pack.zig");
const engram_tables = @import("engram_tables.zig");
const asset_names = @import("cuda_model.zig").asset_names;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const quiet = @import("builtin").is_test;

const exchange_timeout_ns = 30 * std.time.ns_per_s;
const peer_domain = "tensorfold deepseek_v41 cuda tp2 peers v1";

/// One rank's attestation facts exchanged over the authenticated, sealed PlanLink at TP=2 boot.
pub const Peer = extern struct {
    /// Running executable digest (must match across ranks).
    binary: [32]u8 = @splat(0),
    /// Embedded CUDA runtime + DeepSeek family fatbins + AOT cubin set digest (must match across ranks).
    kernels: [32]u8 = @splat(0),
    /// Checkpoint structure + full shard bytes + rope.bin + engram-token-map.bin digest (must match across ranks).
    weights: [32]u8 = @splat(0),
    /// This rank's Engram shard digest (`engram-l{L}-r{rank}of2.bin`; must be non-zero, folded per rank).
    engram: [32]u8 = @splat(0),
    /// Host boot id digest (must be non-zero; allowed to differ across two hosts, folded per rank).
    boot: [32]u8 = @splat(0),
    /// GPU name digest (must be non-zero, folded per rank).
    device: [32]u8 = @splat(0),
    capability: u64 = 0,
    driver: u64 = 0,
    sms: u64 = 0,
    /// Non-zero when this rank loaded prepared images (so rank 0 marks feature_excluded even if only rank 1 used them).
    prepared: u64 = 0,
};

/// Result of the TP=2 witness peer exchange on rank 0.
pub const Outcome = union(enum) {
    /// Complete, matching non-zero facts from both ranks on an authenticated, sealed link.
    agreed: [32]u8,
    /// Authenticated, sealed link where at least one rank loaded prepared images (source shards may be absent).
    prepared_excluded,
};

fn isZero(d: [32]u8) bool {
    const z: [32]u8 = @splat(0);
    return std.mem.eql(u8, &d, &z);
}

/// True only when rank 0 may request peer facts: witness active on an authenticated, sealed link.
pub fn shouldExchange(witness_on: bool, authenticated: bool, is_sealed: bool) bool {
    return witness_on and authenticated and is_sealed;
}

/// True only when a follower may compute and transmit peer facts: flag set on an authenticated, sealed link.
pub fn shouldFollow(flag: i64, authenticated: bool, is_sealed: bool) bool {
    return flag != 0 and authenticated and is_sealed;
}

/// Validates both ranks on an authenticated link and folds facts in rank order; null on any mismatch or missing digest.
pub fn agree(peers: []const Peer, authenticated: bool) ?[32]u8 {
    if (!authenticated or peers.len != 2) return null;
    for (peers) |p| {
        if (isZero(p.binary) or isZero(p.kernels) or isZero(p.weights) or isZero(p.engram) or isZero(p.boot) or isZero(p.device))
            return null;
    }
    if (!std.mem.eql(u8, &peers[0].binary, &peers[1].binary)) return null;
    if (!std.mem.eql(u8, &peers[0].kernels, &peers[1].kernels)) return null;
    if (!std.mem.eql(u8, &peers[0].weights, &peers[1].weights)) return null;
    var h = Sha256.init(.{});
    h.update(peer_domain);
    h.update(std.mem.sliceAsBytes(peers));
    return h.finalResult();
}

/// True when any rank in the TP=2 pair loaded prepared weight images.
pub fn anyPrepared(peers: []const Peer) bool {
    for (peers) |p| if (p.prepared != 0) return true;
    return false;
}

/// Evaluates an authenticated pair: matching facts yield `.agreed`; prepared ranks yield `.prepared_excluded`.
pub fn evaluate(peers: []const Peer, authenticated: bool) ?Outcome {
    if (!authenticated or peers.len != 2) return null;
    if (anyPrepared(peers)) {
        for (peers) |p| {
            if (isZero(p.binary) or isZero(p.kernels) or isZero(p.boot) or isZero(p.device)) return null;
        }
        if (!std.mem.eql(u8, &peers[0].binary, &peers[1].binary)) return null;
        if (!std.mem.eql(u8, &peers[0].kernels, &peers[1].kernels)) return null;
        return .prepared_excluded;
    }
    const d = agree(peers, authenticated) orelse return null;
    return .{ .agreed = d };
}

/// Exchanges TP=2 witness peer facts only when `authenticated` and sealed; otherwise sends zero without hashing.
pub fn exchange(
    plan: *tp.planlink.PlanLink,
    witness_on: bool,
    authenticated: bool,
    ctx: anytype,
    comptime makePeer: fn (@TypeOf(ctx)) Peer,
) !?Outcome {
    if (plan.world != 2) return null;
    const peer_fd = if (plan.rank == 0) plan.fds[1] else plan.fds[0];
    const is_sealed = tp.sock.isSealed(peer_fd);
    const deadline = tp.sock.nowNs() + exchange_timeout_ns;
    if (plan.rank == 0) {
        const active = shouldExchange(witness_on, authenticated, is_sealed);
        const flag = [1]i64{@intFromBool(active)};
        try tp.sock.sendBefore(peer_fd, std.mem.sliceAsBytes(&flag), deadline);
        if (!active) {
            if (witness_on and !quiet) std.log.warn("execution witness: TP=2 link is unauthenticated or unsealed; skipping peer facts (unsupported_path)", .{});
            return null;
        }
        const mine = makePeer(ctx);
        var peer: Peer = .{};
        tp.sock.recvExact(peer_fd, std.mem.asBytes(&peer), tp.sock.nowNs() + exchange_timeout_ns) catch {
            if (!quiet) std.log.warn("execution witness: follower peer facts missing; witness reads unsupported_path", .{});
            return null;
        };
        const both = [2]Peer{ mine, peer };
        const outcome = evaluate(&both, authenticated) orelse {
            if (!quiet) std.log.warn("execution witness: TP=2 peer facts did not agree or link was unauthenticated; witness reads unsupported_path", .{});
            return null;
        };
        return outcome;
    }
    var flag: [1]i64 = undefined;
    try tp.sock.recvExact(peer_fd, std.mem.sliceAsBytes(&flag), deadline);
    if (!shouldFollow(flag[0], authenticated, is_sealed)) return null;
    const mine = makePeer(ctx);
    try tp.sock.sendBefore(peer_fd, std.mem.asBytes(&mine), tp.sock.nowNs() + exchange_timeout_ns);
    return null;
}

/// Computes this rank's peer facts from the live booted model, assets, and Engram directory (zeroed on any read fa.
pub fn mineOf(m: anytype, gpa: Allocator, io: std.Io, pack_dir: []const u8, assets: []const u8) Peer {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var p: Peer = .{ .prepared = @intFromBool(m.prepared) };
    p.binary = sys.file_identity.running(a, io) catch @splat(0);
    p.kernels = kernelsDigest(a, io, assets) catch @splat(0);
    p.weights = weightsDigest(gpa, a, io, pack_dir, assets) catch @splat(0);
    if (sys.environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR")) |ed| {
        p.engram = engramDigest(a, io, ed, &m.cfg, m.tcfg.rank, m.tcfg.world) catch @splat(0);
    }
    if (bootId(a, io)) |id| {
        const trimmed = std.mem.trim(u8, id, " \r\n\t");
        if (trimmed.len > 0) Sha256.hash(trimmed, &p.boot, .{});
    }
    var name_buf: [256]u8 = undefined;
    Sha256.hash(m.ctx.name(&name_buf) catch "GPU", &p.device, .{});
    p.capability = m.ctx.capability() catch 0;
    p.driver = @intCast(m.ctx.d.version() catch 0);
    p.sms = @intCast(m.ctx.attribute(.multiprocessor_count) catch 0);
    return p;
}

/// Boot-time TP=2 peer exchange wired from `Model.boot`: populates `m.witness_peers` on rank 0 when witness is active.
pub fn exchangeBoot(m: anytype, gpa: Allocator, io: std.Io, pack_dir: []const u8, assets: []const u8, witness_on: bool) !void {
    if (m.tcfg.world != 2) return;
    const Ctx = struct { m: @TypeOf(m), gpa: Allocator, io: std.Io, pack_dir: []const u8, assets: []const u8 };
    const ctx: Ctx = .{ .m = m, .gpa = gpa, .io = io, .pack_dir = pack_dir, .assets = assets };
    const got = try exchange(&m.session.plan, witness_on, m.tcfg.secret.keyed, ctx, struct {
        fn build(c: Ctx) Peer {
            return mineOf(c.m, c.gpa, c.io, c.pack_dir, c.assets);
        }
    }.build);
    m.witness_peers = null;
    m.witness_peer_prepared = false;
    if (got) |g| switch (g) {
        .agreed => |d| m.witness_peers = d,
        .prepared_excluded => m.witness_peer_prepared = true,
    };
}

/// SHA-256 of embedded CUDA runtime kernels, DeepSeek family fatbins, and captured AOT cubins under `assets/aot`.
pub fn kernelsDigest(a: Allocator, io: std.Io, assets: []const u8) ![32]u8 {
    var h = Sha256.init(.{});
    h.update("dsv41-kernels-v1");
    inline for (comptime std.meta.declarations(cuda.kernels)) |d| {
        const v = @field(cuda.kernels, d);
        if (comptime @TypeOf(v) == []const u8) field(&h, v);
    }
    inline for (comptime std.meta.declarations(dk.images)) |d| {
        const v = @field(dk.images, d);
        if (comptime @TypeOf(v) == []const u8) field(&h, v);
    }
    field(&h, dk.lin2_image);
    const aot_dir = try std.fs.path.join(a, &.{ assets, asset_names.aot });
    var aot_h = Sha256.init(.{});
    try cuda.aot.identity.write(&aot_h, a, io, aot_dir);
    field(&h, &aot_h.finalResult());
    return h.finalResult();
}

/// SHA-256 of checkpoint identity, every shard byte, `rope.bin`, and `engram-token-map.bin`.
pub fn weightsDigest(gpa: Allocator, a: Allocator, io: std.Io, pack_dir: []const u8, assets: []const u8) ![32]u8 {
    var h = Sha256.init(.{});
    h.update("dsv41-weights-v1");
    field(&h, &try core.checkpoint_identity.identity(a, io, pack_dir));
    const content = try core.checkpoint_identity.Content.startWithOptions(gpa, io, pack_dir, false, null, .{ .storage_workers = 1 });
    content.wait();
    field(&h, &try content.finish());
    const buf = try a.alloc(u8, 1 << 20);
    for ([_][]const u8{ asset_names.rope, asset_names.token_map }) |name| {
        const p = try std.fs.path.join(a, &.{ assets, name });
        field(&h, name);
        field(&h, &try hashFile(io, p, buf));
    }
    return h.finalResult();
}

/// SHA-256 of this rank's Engram shards (`engram-l{L}-r{rank}of{world}.bin`).
pub fn engramDigest(a: Allocator, io: std.Io, dir: []const u8, cfg: *const @import("config.zig").Config, rank: u32, world: u32) ![32]u8 {
    if (cfg.engram_layers.len == 0) return error.NoEngramLayers;
    var h = Sha256.init(.{});
    h.update("dsv41-engram-v1");
    const buf = try a.alloc(u8, 1 << 20);
    for (cfg.engram_layers.items()) |layer| {
        const span = try engram_tables.rankRows(cfg, layer, rank, world);
        var nb: [64]u8 = undefined;
        const name = try engram_pack.shardName(&nb, layer, span);
        const p = try std.fs.path.join(a, &.{ dir, name });
        field(&h, name);
        field(&h, &try hashFile(io, p, buf));
    }
    return h.finalResult();
}

fn bootId(a: Allocator, io: std.Io) ?[]const u8 {
    const f = std.Io.Dir.cwd().openFile(io, "/proc/sys/kernel/random/boot_id", .{}) catch return null;
    defer f.close(io);
    var buf: [256]u8 = undefined;
    var r = f.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(256)) catch null;
}

fn hashFile(io: std.Io, path: []const u8, buf: []u8) ![32]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var h = Sha256.init(.{});
    var at: u64 = 0;
    while (true) {
        const n = try f.readPositional(io, &.{buf}, at);
        if (n == 0) break;
        h.update(buf[0..n]);
        at += n;
    }
    return h.finalResult();
}

fn field(h: *Sha256, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, bytes.len, .little);
    h.update(&len);
    h.update(bytes);
}
