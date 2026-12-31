//! Two-Mac Thunderbolt 5 RDMA remote MoE transport over Apple librdma (fabric.rdma_moe).
const std = @import("std");
const fabric = @import("fabric");
const shared = fabric.rdma_moe;
const vqp = fabric.verbs_qp;

pub const magic_req: u32 = 0x474C5230;
pub const magic_resp: u32 = 0x474C5231;
pub const magic_bye: u32 = 0x474C5246;
const magic_wire: u32 = 0x474C5150;

pub const flag_ep: u32 = shared.flag_ep;
pub const flag_nax: u32 = 1 << 1;

pub const ReqHdr = shared.ReqHdr;
pub const RespHdr = shared.RespHdr;
pub const loadSecret = shared.loadSecret;
pub const authClient = shared.authClient;
pub const authServer = shared.authServer;
pub const sendSealed = shared.sendSealed;
pub const recvSealed = shared.recvSealed;
pub const connectTcp = shared.connectTcp;
pub const listenTcp = shared.listenTcp;

pub const RdmaConfig = struct {
    device: []const u8 = "rdma_en3",
    peer_ip: []const u8 = "127.0.0.1",
    secret_file: ?[]const u8 = null,
    port: u16 = 29540,
    split_layer: u32 = 39,
    ep_mode: bool = false,
    gid: u8 = 1,
    kind: vqp.Kind = .uc,
};

pub fn parseSpeedUpJson(gpa: std.mem.Allocator, bytes: []const u8) !RdmaConfig {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(), bytes, .{}) catch return error.BadRdmaConfig;
    if (doc != .object) return error.BadRdmaConfig;
    const o = doc.object;
    const base = try shared.parseBaseFields(gpa, o, .{ .port = 29540, .ep_mode = false });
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
    if (o.get("split_layer")) |v| {
        if (v != .integer or v.integer < 1 or v.integer >= 128) return error.BadRdmaConfig;
        cfg.split_layer = @intCast(v.integer);
    }
    return cfg;
}

const T = shared.Transport(.{
    .magic_req = magic_req,
    .magic_resp = magic_resp,
    .magic_bye = magic_bye,
    .magic_wire = magic_wire,
    .recv_timeout_s = 60,
});

pub const Client = struct {
    link: T.ClientLink,
    split_layer: u32,
    ep_mode: bool,

    pub fn connect(gpa: std.mem.Allocator, cfg: RdmaConfig, hidden: u32, topk: u32) !*Client {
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
        }, hidden, topk, void, {}, {});
        c.split_layer = cfg.split_layer;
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

    pub fn recvRespVar(c: *Client, want_seq: u32, layer: u32, rows: u32, out_buf: []u8) ![]u8 {
        return c.link.recvRespVar(want_seq, layer, rows, out_buf);
    }

    pub fn recvResp(c: *Client, want_seq: u32, layer: u32, rows: u32, out_bytes: []u8) !void {
        return c.link.recvResp(want_seq, layer, rows, out_bytes);
    }
};

pub const WorkerConn = T.WorkerConnType(void, {});
