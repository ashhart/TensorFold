//! `antseed-worker-e2e/v4` (AIP-8) X25519 + HKDF-SHA256 + AES-256-GCM AEAD codec and `GET /v1/e2e/key`.
const std = @import("std");
const platform = @import("sys");
const receipt = @import("witness_receipt.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const X25519 = std.crypto.dh.X25519;
const HkdfSha256 = std.crypto.kdf.hkdf.HkdfSha256;
const Aes256Gcm = std.crypto.aead.aes_gcm.Aes256Gcm;

pub const path = "/v1/e2e/key";
pub const protocol_version: u32 = 4;
pub const info_prefix = "antseed-worker-e2e/v4";
pub const resp_key_info = info_prefix ++ "|resp-key";
pub const key_domain = "tensorfold e2e key v4";
pub const key_ttl_s: u64 = 3600;
pub const tag_length = Aes256Gcm.tag_length;
pub const nonce_length = Aes256Gcm.nonce_length;
pub const salt_length = 16;
pub const key_msg_len: usize = (8 + key_domain.len) + (8 + 64) + (8 + 64) + (8 + 32) + (8 + 8) + (8 + 8);

pub const Error = error{ InvalidWitnessHex, InvalidModel, InvalidRoute, InvalidStatus, CiphertextTooShort, LengthOverflow, IdentityElement, AuthenticationFailed, InvalidFieldLength, InvalidHex, InvalidPublicKey };

fn memLock(ptr: *align(std.heap.page_size_min) const anyopaque, len: usize, lock: bool) bool {
    if (comptime platform.windows) return false;
    return if (lock) std.c.mlock(ptr, len) == 0 else (std.c.munlock(ptr, len) == 0);
}

/// Ephemeral RAM-only X25519 keypair on its own dedicated `mlock`ed OS page; zeroized and unmapped on `deinit`.
pub const State = struct {
    keypair: X25519.KeyPair,
    page_len: usize,
    locked: bool = false,

    pub fn init(io: std.Io) !*State {
        var seed: [X25519.seed_length]u8 = undefined;
        defer std.crypto.secureZero(u8, &seed);
        try io.randomSecure(&seed);
        return initDeterministic(seed);
    }

    pub fn initDeterministic(seed: [X25519.seed_length]u8) !*State {
        comptime std.debug.assert(@sizeOf(State) <= std.heap.page_size_min and @alignOf(State) <= std.heap.page_size_min);
        const page_len = std.heap.pageSize();
        const page = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), page_len);
        @memset(page, 0);
        var kp = X25519.KeyPair.generateDeterministic(seed);
        defer std.crypto.secureZero(u8, &kp.secret_key);
        const s: *State = @ptrCast(@alignCast(page.ptr));
        s.* = .{ .keypair = kp, .page_len = page_len };
        s.locked = memLock(page.ptr, page_len, true);
        return s;
    }

    pub fn deinit(s: *State) void {
        const page: []align(std.heap.page_size_min) u8 = @as([*]align(std.heap.page_size_min) u8, @ptrCast(@alignCast(s)))[0..s.page_len];
        const was_locked = s.locked;
        std.crypto.secureZero(u8, page);
        if (was_locked) _ = memLock(page.ptr, page.len, false);
        std.heap.page_allocator.free(page);
    }

    pub fn pubkeyHex(s: *const State) [64]u8 {
        return std.fmt.bytesToHex(s.keypair.public_key, .lower);
    }
};

pub const SessionKeys = struct {
    req_key: [32]u8,
    resp_key: [32]u8,

    pub fn zeroize(self: *SessionKeys) void {
        std.crypto.secureZero(u8, &self.req_key);
        std.crypto.secureZero(u8, &self.resp_key);
    }
};

pub const SealedRequestResult = struct { sealed: []u8, keys: SessionKeys };
pub const OpenedRequestResult = struct { plaintext: []u8, keys: SessionKeys };

pub fn zeroize(bytes: []volatile u8) void {
    std.crypto.secureZero(u8, bytes);
}

fn checkWitnessHex(witness_hex: []const u8) !void {
    if (witness_hex.len != 64 or !receipt.isLowerHex(witness_hex)) return error.InvalidWitnessHex;
}

pub fn nonceFor(seq: u64) [nonce_length]u8 {
    var nonce: [nonce_length]u8 = @splat(0);
    std.mem.writeInt(u64, nonce[4..12], seq, .big);
    return nonce;
}

/// AIP-8: derives `(req_key, resp_key)` via X25519 + HKDF-SHA256 bound to `model` and `witness_hex`.
pub fn deriveSessionKeys(a: Allocator, priv: [32]u8, peer_pub: [32]u8, buyer_epk: [32]u8, engine_pub: [32]u8, model: []const u8, witness_hex: []const u8) !SessionKeys {
    if (model.len == 0 or std.mem.indexOfScalar(u8, model, '|') != null) return error.InvalidModel;
    try checkWitnessHex(witness_hex);
    var shared = try X25519.scalarmult(priv, peer_pub);
    defer std.crypto.secureZero(u8, &shared);
    if (std.crypto.timing_safe.eql([32]u8, shared, @splat(0))) return error.IdentityElement;
    var salt: [64]u8 = undefined;
    @memcpy(salt[0..32], &buyer_epk);
    @memcpy(salt[32..64], &engine_pub);
    const info = try std.fmt.allocPrint(a, "{s}|{s}|{s}", .{ info_prefix, model, witness_hex });
    defer a.free(info);
    var prk = HkdfSha256.extract(&salt, &shared);
    defer std.crypto.secureZero(u8, &prk);
    var okm: [64]u8 = undefined;
    defer std.crypto.secureZero(u8, &okm);
    HkdfSha256.expand(&okm, info, prk);
    return .{ .req_key = okm[0..32].*, .resp_key = okm[32..64].* };
}

/// AIP-8: derives the per-response 32-byte AES-256-GCM key with `info = "antseed-worker-e2e/v4|resp-key"`.
pub fn deriveResponseSessionKey(resp_key: [32]u8, resp_salt: [salt_length]u8) [32]u8 {
    var prk = HkdfSha256.extract(&resp_salt, &resp_key);
    defer std.crypto.secureZero(u8, &prk);
    var out: [32]u8 = undefined;
    HkdfSha256.expand(&out, resp_key_info, prk);
    return out;
}

fn sealAead(a: Allocator, key: [32]u8, seq: u64, aad: []const u8, plaintext: []const u8) ![]u8 {
    const total = std.math.add(usize, plaintext.len, tag_length) catch return error.LengthOverflow;
    const out = try a.alloc(u8, total);
    var tag: [tag_length]u8 = undefined;
    Aes256Gcm.encrypt(out[0..plaintext.len], &tag, plaintext, aad, nonceFor(seq), key);
    @memcpy(out[plaintext.len..], &tag);
    return out;
}

fn openAead(a: Allocator, key: [32]u8, seq: u64, aad: []const u8, sealed: []const u8) ![]u8 {
    if (sealed.len < tag_length) return error.CiphertextTooShort;
    const pt_len = sealed.len - tag_length;
    const out = try a.alloc(u8, pt_len);
    errdefer a.free(out);
    const tag: [tag_length]u8 = sealed[pt_len..][0..tag_length].*;
    try Aes256Gcm.decrypt(out, sealed[0..pt_len], tag, aad, nonceFor(seq), key);
    return out;
}

/// AIP-8 buyer side (and tests): seals a request under `req_key`, binding `req_route`, `model`, and `witness_hex`.
pub fn sealRequest(a: Allocator, buyer_priv: [32]u8, buyer_epk: [32]u8, engine_pub: [32]u8, req_route: []const u8, model: []const u8, witness_hex: []const u8, plaintext: []const u8) !SealedRequestResult {
    if (req_route.len == 0 or std.mem.indexOfScalar(u8, req_route, '|') != null) return error.InvalidRoute;
    var keys = try deriveSessionKeys(a, buyer_priv, engine_pub, buyer_epk, engine_pub, model, witness_hex);
    errdefer keys.zeroize();
    const aad = try std.fmt.allocPrint(a, "{s}|req|{s}|{s}|{s}", .{ info_prefix, req_route, model, witness_hex });
    defer a.free(aad);
    return .{ .sealed = try sealAead(a, keys.req_key, 0, aad, plaintext), .keys = keys };
}

/// AIP-8 engine side: decrypts and authenticates a sealed request (`ct || tag[16]`), returning plaintext and keys.
pub fn openRequest(a: Allocator, engine_priv: [32]u8, engine_pub: [32]u8, buyer_epk: [32]u8, req_route: []const u8, model: []const u8, witness_hex: []const u8, sealed: []const u8) !OpenedRequestResult {
    if (req_route.len == 0 or std.mem.indexOfScalar(u8, req_route, '|') != null) return error.InvalidRoute;
    var keys = try deriveSessionKeys(a, engine_priv, buyer_epk, buyer_epk, engine_pub, model, witness_hex);
    errdefer keys.zeroize();
    const aad = try std.fmt.allocPrint(a, "{s}|req|{s}|{s}|{s}", .{ info_prefix, req_route, model, witness_hex });
    defer a.free(aad);
    return .{ .plaintext = try openAead(a, keys.req_key, 0, aad, sealed), .keys = keys };
}

fn formatRespAad(buf: []u8, status: u16, seq: u64, end: bool) ![]const u8 {
    if (status < 100 or status > 599) return error.InvalidStatus;
    return std.fmt.bufPrint(buf, "{s}|resp|{d}|{d}{s}", .{ info_prefix, status, seq, if (end) "|end" else "" }) catch unreachable;
}

/// AIP-8 engine side: seals one response body or SSE chunk (`ct || tag[16]`).
pub fn sealResponse(a: Allocator, resp_session_key: [32]u8, status: u16, seq: u64, end: bool, plaintext: []const u8) ![]u8 {
    var aad_buf: [96]u8 = undefined;
    return sealAead(a, resp_session_key, seq, try formatRespAad(&aad_buf, status, seq, end), plaintext);
}

/// AIP-8 buyer side (and tests): opens one sealed response chunk (`ct || tag[16]`).
pub fn openResponse(a: Allocator, resp_session_key: [32]u8, status: u16, seq: u64, end: bool, sealed: []const u8) ![]u8 {
    var aad_buf: [96]u8 = undefined;
    return openAead(a, resp_session_key, seq, try formatRespAad(&aad_buf, status, seq, end), sealed);
}

/// Canonical `witness_parts.field`-framed message signed for `GET /v1/e2e/key`.
pub fn keyAnnouncementMessage(witness_hex: []const u8, e2e_pubkey_hex: []const u8, instance_hex: []const u8, epoch: u64, expires_at: u64) ![key_msg_len]u8 {
    if (witness_hex.len != 64 or e2e_pubkey_hex.len != 64 or instance_hex.len != 32) return error.InvalidFieldLength;
    if (!receipt.isLowerHex(witness_hex) or !receipt.isLowerHex(e2e_pubkey_hex) or !receipt.isLowerHex(instance_hex)) return error.InvalidHex;
    var out: [key_msg_len]u8 = undefined;
    var pos: usize = 0;
    var ep: [8]u8 = undefined;
    var exp: [8]u8 = undefined;
    std.mem.writeInt(u64, &ep, epoch, .little);
    std.mem.writeInt(u64, &exp, expires_at, .little);
    receipt.appendField(&out, &pos, key_domain);
    receipt.appendField(&out, &pos, witness_hex);
    receipt.appendField(&out, &pos, e2e_pubkey_hex);
    receipt.appendField(&out, &pos, instance_hex);
    receipt.appendField(&out, &pos, &ep);
    receipt.appendField(&out, &pos, &exp);
    std.debug.assert(pos == key_msg_len);
    return out;
}

pub fn signKeyAnnouncement(kp: *const receipt.Ecdsa.KeyPair, witness_hex: []const u8, e2e_pubkey_hex: []const u8, instance_hex: []const u8, epoch: u64, expires_at: u64, noise: ?[receipt.Ecdsa.noise_length]u8) ![128]u8 {
    const msg = try keyAnnouncementMessage(witness_hex, e2e_pubkey_hex, instance_hex, epoch, expires_at);
    return std.fmt.bytesToHex((try kp.sign(&msg, noise)).toBytes(), .lower);
}

pub fn verifyKeyAnnouncement(signing_pubkey_hex: []const u8, sig_hex: []const u8, witness_hex: []const u8, e2e_pubkey_hex: []const u8, instance_hex: []const u8, epoch: u64, expires_at: u64) !void {
    const pk = try receipt.parsePubkeyHex(signing_pubkey_hex);
    const sig = try receipt.parseSigHex(sig_hex);
    const msg = try keyAnnouncementMessage(witness_hex, e2e_pubkey_hex, instance_hex, epoch, expires_at);
    try sig.verify(&msg, pk);
}

/// `GET /v1/e2e/key`: signed ephemeral X25519 pubkey bound to the live known execution witness.
pub fn route(srv: *Server, conn: *Conn, a: Allocator) void {
    const w_state = srv.witness orelse return routes.unknown(conn, a);
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");
    const model_switch = @import("model_switch.zig");
    const held = model_switch.lockRead(srv);
    defer model_switch.unlockRead(srv);
    if (held) return routes.waiting(conn, false, @import("wait_reason.zig").engine_switching);
    const snap = w_state.read(srv);
    const known = switch (snap.result) {
        .known => |k| k,
        .unknown => |u| return conn.sendJson(503, std.json.Stringify.valueAlloc(a, .{ .status = "unavailable", .reason = @tagName(u.reason) }, .{}) catch return),
    };
    const e2e_pub = (srv.e2e_v4 orelse w_state.e2e).pubkeyHex();
    const witness_hex = std.fmt.bytesToHex(known.witness, .lower);
    const instance_hex = std.fmt.bytesToHex(snap.instance, .lower);
    const now_s = std.Io.Clock.real.now(srv.io).toSeconds();
    const expires_at: u64 = (if (now_s > 0) @as(u64, @intCast(now_s)) else 0) +| key_ttl_s;
    const signing_pub = receipt.pubkeyHex(&w_state.signing);
    var noise: [receipt.Ecdsa.noise_length]u8 = undefined;
    defer std.crypto.secureZero(u8, &noise);
    const opt_noise: ?[receipt.Ecdsa.noise_length]u8 = if (srv.io.randomSecure(&noise)) |_| noise else |_| null;
    const sig_hex = signKeyAnnouncement(&w_state.signing, &witness_hex, &e2e_pub, &instance_hex, snap.epoch, expires_at, opt_noise) catch return;
    const body = std.json.Stringify.valueAlloc(a, .{
        .version = protocol_version,
        .e2e_pubkey = e2e_pub[0..],
        .witness = witness_hex[0..],
        .instance = instance_hex[0..],
        .epoch = snap.epoch,
        .expires_at = expires_at,
        .signing_pubkey = signing_pub[0..],
        .signature = sig_hex[0..],
    }, .{}) catch return;
    conn.sendJson(200, body);
}
