//! Two-Mac Thunderbolt 5 RDMA EP=2 remote MoE transport for Ling-3.3 over Apple librdma (fabric.rdma_moe).
const std = @import("std");
const fabric = @import("fabric");
const shared = fabric.rdma_moe;
const vqp = fabric.verbs_qp;

pub const magic_req: u32 = 0x4C475230;
pub const magic_resp: u32 = 0x4C475231;
pub const magic_bye: u32 = 0x4C475246;
const magic_wire: u32 = 0x4C475150;
const magic_meta: u32 = 0x4C474D54;

pub const flag_ep: u32 = shared.flag_ep;
// 256x4096x4B FP32 payload = 4 MiB < 7 MiB; rx_ring_bytes / 4096 = 3584 <= 4095 QP receive slots.
pub const rdma_chunk_rows: u32 = 256;

pub const fp8_path_simd: u32 = 0;
pub const fp8_path_nax: u32 = 1;

pub const ReqHdr = shared.ReqHdr;
pub const RespHdr = shared.RespHdr;
pub const loadSecret = shared.loadSecret;
pub const authClient = shared.authClient;
pub const authServer = shared.authServer;
pub const sendSealed = shared.sendSealed;
pub const recvSealed = shared.recvSealed;
pub const connectTcp = shared.connectTcp;
pub const listenTcp = shared.listenTcp;

pub const EpMeta = extern struct {
    magic: u32 = magic_meta,
    version: u32 = 2,
    layers: u32,
    dense_layers: u32,
    hidden: u32,
    moe_inter: u32,
    experts: u32,
    topk: u32,
    expert_lo: u32,
    expert_hi: u32,
    fp8_path: u32,
    config_hash: [32]u8,

    comptime {
        if (@sizeOf(EpMeta) != 76) @compileError("EpMeta ABI size mismatch");
    }
};

/// Verify Rank 0 and Rank 1 agree on geometry, config hash, FP8 path, and exact half expert split.
pub fn validateEpPair(rank0: EpMeta, rank1: EpMeta) !void {
    if (rank0.magic != magic_meta or rank1.magic != magic_meta) return error.BadRdmaHandshake;
    if (rank0.version != 2 or rank1.version != 2) return error.BadRdmaHandshake;
    if (rank0.layers != rank1.layers or rank0.dense_layers != rank1.dense_layers) return error.BadRdmaHandshake;
    if (rank0.hidden != rank1.hidden or rank0.moe_inter != rank1.moe_inter) return error.BadRdmaHandshake;
    if (rank0.experts != rank1.experts or rank0.topk != rank1.topk) return error.BadRdmaHandshake;
    if (rank0.fp8_path != fp8_path_simd and rank0.fp8_path != fp8_path_nax) return error.BadRdmaHandshake;
    if (rank0.fp8_path != rank1.fp8_path) return error.BadRdmaHandshake;
    if (!std.mem.eql(u8, &rank0.config_hash, &rank1.config_hash)) return error.BadRdmaHandshake;
    if (rank0.experts < 2 or rank0.expert_lo != 0 or rank0.expert_hi != rank0.experts / 2) return error.BadRdmaHandshake;
    if (rank1.expert_lo != rank0.expert_hi or rank1.expert_hi != rank0.experts) return error.BadRdmaHandshake;
    if (rank0.expert_hi > 512 or (rank1.expert_hi - rank1.expert_lo) > 512) return error.BadRdmaHandshake;
}

pub const RdmaConfig = struct {
    device: []const u8 = "rdma_en3",
    peer_ip: []const u8 = "127.0.0.1",
    secret_file: ?[]const u8 = null,
    port: u16 = 29541,
    expert_split: u32 = 256,
    ep_mode: bool = true,
    gid: u8 = 1,
    kind: vqp.Kind = .uc,
};

pub fn parseSpeedUpJson(gpa: std.mem.Allocator, bytes: []const u8) !RdmaConfig {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(), bytes, .{}) catch return error.BadRdmaConfig;
    if (doc != .object) return error.BadRdmaConfig;
    const o = doc.object;
    const base = try shared.parseBaseFields(gpa, o, .{ .port = 29541, .ep_mode = true });
    errdefer shared.freeBaseFields(gpa, base);
    var cfg: RdmaConfig = .{
        .device = base.device,
        .peer_ip = base.peer_ip,
        .secret_file = base.secret_file,
        .port = base.port,
        .ep_mode = base.ep_mode,
        .gid = base.gid,
        .kind = base.kind,
    };
    if (o.get("expert_split")) |v| {
        if (v != .integer or v.integer < 1 or v.integer > std.math.maxInt(u32)) return error.BadRdmaConfig;
        cfg.expert_split = @intCast(v.integer);
    }
    return cfg;
}

const T = shared.Transport(.{
    .magic_req = magic_req,
    .magic_resp = magic_resp,
    .magic_bye = magic_bye,
    .magic_wire = magic_wire,
    .recv_timeout_s = 120,
});

pub const Client = struct {
    link: T.ClientLink,
    expert_split: u32,
    ep_mode: bool,

    pub fn connect(gpa: std.mem.Allocator, cfg: RdmaConfig, my_meta: EpMeta) !*Client {
        const c = try gpa.create(Client);
        errdefer gpa.destroy(c);
        c.link = try T.ClientLink.open(gpa, .{
            .device = cfg.device,
            .peer_ip = cfg.peer_ip,
            .secret_file = cfg.secret_file,
            .port = cfg.port,
            .ep_mode = cfg.ep_mode,
            .gid = cfg.gid,
            .kind = cfg.kind,
        }, my_meta.hidden, my_meta.topk, EpMeta, my_meta, validateEpPair);
        c.expert_split = cfg.expert_split;
        c.ep_mode = cfg.ep_mode;
        return c;
    }

    pub fn deinit(c: *Client) void {
        const gpa = c.link.gpa;
        c.link.deinit();
        gpa.destroy(c);
    }

    pub fn sendReq(c: *Client, layer: u32, rows: u32, flags: u32, pick: []const u32, wts: []const f32, x_norm_bytes: []const u8) !u32 {
        return c.link.sendReq(layer, rows, flags, pick, wts, x_norm_bytes);
    }

    pub fn recvResp(c: *Client, want_seq: u32, layer: u32, rows: u32, out_bytes: []u8) !void {
        return c.link.recvResp(want_seq, layer, rows, out_bytes);
    }
};

pub const WorkerConn = T.WorkerConnType(EpMeta, validateEpPair);

test "validateEpPair accepts matching half split and FP8 path and rejects mismatches" {
    const h0: [32]u8 = @splat(0x5A);
    const r0: EpMeta = .{
        .layers = 80,
        .dense_layers = 4,
        .hidden = 4096,
        .moe_inter = 1280,
        .experts = 512,
        .topk = 8,
        .expert_lo = 0,
        .expert_hi = 256,
        .fp8_path = fp8_path_nax,
        .config_hash = h0,
    };
    const r1: EpMeta = .{
        .layers = 80,
        .dense_layers = 4,
        .hidden = 4096,
        .moe_inter = 1280,
        .experts = 512,
        .topk = 8,
        .expert_lo = 256,
        .expert_hi = 512,
        .fp8_path = fp8_path_nax,
        .config_hash = h0,
    };
    try validateEpPair(r0, r1);

    var r0_simd = r0;
    var r1_simd = r1;
    r0_simd.fp8_path = fp8_path_simd;
    r1_simd.fp8_path = fp8_path_simd;
    try validateEpPair(r0_simd, r1_simd);

    // Reject Metal 4 NAX + Metal 3 SIMD mismatch and unknown path values.
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, r1_simd));
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0_simd, r1));
    var bad_path0 = r0;
    var bad_path1 = r1;
    bad_path0.fp8_path = 2;
    bad_path1.fp8_path = 2;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(bad_path0, bad_path1));

    // Reject complementary but non-half split ([0..200) + [200..512)).
    var non_half0 = r0;
    var non_half1 = r1;
    non_half0.expert_hi = 200;
    non_half1.expert_lo = 200;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(non_half0, non_half1));

    var bad_ver = r1;
    bad_ver.version = 1;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, bad_ver));

    var bad_hash = r1;
    bad_hash.config_hash[0] ^= 1;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, bad_hash));

    var gap = r1;
    gap.expert_lo = 257;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, gap));

    var overlap = r1;
    overlap.expert_lo = 255;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, overlap));

    var bad_geom = r1;
    bad_geom.layers = 72;
    try std.testing.expectError(error.BadRdmaHandshake, validateEpPair(r0, bad_geom));
}
