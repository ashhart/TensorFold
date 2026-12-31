//! A rank's TP settings from the environment: rank, master, port, backend, fail-fast knobs.
const std = @import("std");
const log = @import("log.zig");
const graph_cache = @import("cuda").graph_cache;
const nccl = @import("cuda").nccl;
const auth = @import("sys").rank_auth;
const link_seal = @import("link_seal.zig");

pub const Backend = enum {
    /// NCCL for everything (the default).
    nccl,
    /// Exchanges of at most `mailbox_max_bytes` a rank through the one-shot mailbox kernel, NCCL above that.
    mailbox,
    /// The same split between two hosts: the small exchanges over RoCE (doorbell + RDMA proxy), NCCL above.
    roce,
};

/// What `roce` does when its setup or load-time probe fails on any rank (TF_TP_ROCE_FALLBACK).
pub const Fallback = enum { nccl, @"error" };

pub const Error = error{BadSetting};

/// Where mailbox inboxes live (TF_TP_INBOX): host pinned region, IPC device memory, or auto with fallback.
pub const Inbox = enum { host, device, auto };

/// RoCE's per-write cap (roce_guard.max_write): on the roce backend a slot past it fails boot, never clamped.
pub const max_rdma_write: usize = @import("roce_guard.zig").max_write;

/// CPU pin policy (TF_TP_PLAN_PIN, TF_TP_ROCE_CPU): `auto` picks the highest cpu_capacity, else an explicit CPU.
pub const PlanPin = union(enum) { auto, cpu: u32 };

pub const Config = struct {
    world: u32 = 2,
    rank: u32 = 0,
    /// Rank 0's address as the other ranks reach it.
    master: []const u8 = "localhost",
    /// Where rank 0 listens (TF_TP_LISTEN); null: `master`, the link's address, never every interface unasked.
    listen: ?[]const u8 = null,
    /// The rendezvous port (TF_TP_PORT); the link listens on `link_port`.
    port: u16 = 29500,
    /// Rank 0 listens here: TF_TP_PLAN_PORT, else `port` + 7.
    link_port: u16 = 29507,
    /// How long rank 0 waits for the others and they keep retrying the connect (TF_TP_PLAN_TIMEOUT).
    connect_timeout_ns: u64 = 300 * std.time.ns_per_s,
    /// CUDA device ordinal this rank uses.
    device: u32 = 0,
    backend: Backend = .nccl,
    mailbox_max_bytes: usize = 256 * 1024,
    /// Most ranks `Session.open` gives the mailbox (2..mailbox.max_world); larger worlds use NCCL.
    mailbox_ranks: u32 = 2,
    /// TF_TP_ROCE_CHUNKED_KB: `allGatherV` strides up to this go RoCE in ops of at most a slot (0: off).
    roce_chunked_bytes: usize = 0,
    /// A mailbox wait for the peer gives up after this long and poisons the transport (fail-stop).
    mailbox_timeout_ns: u64 = 120 * std.time.ns_per_s,
    /// TF_TP_INBOX (Inbox): host keeps every existing family's region.
    mailbox_inbox: Inbox = .host,
    /// TF_TP_MAILBOX_LL_KB: two-rank calls up to this many bytes per rank use the LL kernel (0: off).
    mailbox_ll_bytes: usize = 0,
    /// TF_TP_MAILBOX_CE_KB: two-rank calls >= this size/rank use copy-engine (0 or > slot disables CE).
    mailbox_ce_bytes: usize = 1024 * 1024,
    failfast: bool = true,
    /// After a failure: time for the HTTP threads to answer before exit 70.
    grace_ns: u64 = std.time.ns_per_s,
    /// Rank 1's memory report period on the fate channel (also how fast it notices rank 0 hanging up).
    report_ns: u64 = std.time.ns_per_s / 2,
    nccl_lib: []const u8 = "libnccl.so.2",
    /// `name[:gid],...` RDMA devices for `roce` (null: active RoCE v2 ports on an IPv4 /24 the peer has, roce_pick).
    roce_hca: ?[]const u8 = null,
    /// TF_TP_LINK: the link a host-transport result names (`tcp-host`); a label only, not in `digest`.
    link: ?[]const u8 = null,
    /// Stripe over at most this many HCAs (auto detection only).
    roce_hcas: u8 = 2,
    roce_tc: u8 = 0,
    /// TF_TP_ROCE_FAST as the RoCE kernel's `opts` word: bit 0 on, bits 8-15 pollers, bits 16-31 stagger ns (local).
    roce_fast: u32 = 0,
    /// TF_TP_ROCE_BLOCKS: the largest RoCE grid, a power of two 1..16; launch shape only, the bytes are the same.
    roce_blocks: u32 = 16,
    /// TF_TP_ROCE_CPU: pin the proxy thread (it busy-spins one core between exchanges; auto: highest cpu_capacity).
    roce_cpu: ?PlanPin = null,
    /// `shm` runs the RoCE protocol on one host without RDMA (tests); `verbs` is the real wire.
    roce_wire: enum { verbs, shm } = .verbs,
    roce_fallback: Fallback = .nccl,
    /// serve --encrypt-link, never a variable: tensor traffic is sealed (`sealedLink`).
    encrypt_link: bool = false,
    /// Four-rank neighbour relay only (TF_TP_ROCE_RELAY); mesh and two-rank defaults keep their wire.
    roce_relay: bool = false,
    /// TF_TP_ROCE_RELAY_MAX_KB: per-op relay limit; chunked ops up to TF_TP_ROCE_CHUNKED_KB fit if slot_bytes fits.
    roce_relay_max_bytes: usize = 64 * 1024,
    /// TF_TP_PLAN_LINK=rdma: the follower polls the plan socket this long before blocking (TF_TP_PLAN_SPIN_US).
    plan_spin_ns: u64 = 0,
    plan_pin: ?PlanPin = null,
    /// The keyed graph cache settings a family builds with, set before `Session.open` (null: the family has none).
    graph_cache: ?graph_cache.Settings = null,
    /// TF_GRAPH_CACHE as read (`Cache.init` applies the same value); only its effect on `graph_cache` is compared.
    graph_cache_env: ?[]const u8 = null,
    /// A family's own rank-shared settings as bytes to compare at the bootstrap (empty: the family has none set).
    family_settings: []const u8 = "",
    /// TF_RANK_SECRET_FILE's key, proven on every bootstrap connection; none meets ranks on this host only.
    secret: auth.Secret = .none,
    /// Set by the settings reader when no key file is named: the links prove the account's own key, not `secret`.
    own_key: bool = false,

    /// Reads every setting from `get` (the environment in `fromEnv`); unset names keep the defaults.
    pub fn parse(get: *const fn ([]const u8) ?[]const u8) Error!Config {
        return read(get, null);
    }

    /// A family's actual rank/world take precedence over the standalone runner's TF_TP_RANK and TF_TP_WORLD.
    pub fn parseFor(get: *const fn ([]const u8) ?[]const u8, world: u32, rank: u32) Error!Config {
        return read(get, .{ .world = world, .rank = rank });
    }

    fn read(get: *const fn ([]const u8) ?[]const u8, place: ?struct { world: u32, rank: u32 }) Error!Config {
        var c: Config = .{};
        if (place) |p| {
            if (p.world < 1 or p.world > 64 or p.rank >= p.world) return error.BadSetting;
            c.world = p.world;
            c.rank = p.rank;
        } else {
            c.world = try int(u32, get, "TF_TP_WORLD", c.world, 1, 64);
            c.rank = try int(u32, get, "TF_TP_RANK", c.rank, 0, c.world - 1);
        }
        if (get("TF_TP_MASTER")) |m| c.master = m;
        if (get("TF_TP_LISTEN")) |l| c.listen = l;
        c.port = try int(u16, get, "TF_TP_PORT", c.port, 1, 65535 - 8);
        c.link_port = try int(u16, get, "TF_TP_PLAN_PORT", c.port + 7, 1, 65535);
        c.connect_timeout_ns = try seconds(get, "TF_TP_PLAN_TIMEOUT", 300, 0.1, 86400);
        c.device = try int(u32, get, "TF_TP_DEVICE", c.device, 0, 63);
        const backend = "TF_COMM_BACKEND";
        if (get(backend)) |b| c.backend = std.meta.stringToEnum(Backend, std.mem.trim(u8, b, " ")) orelse {
            log.warn("{s}={s}: expected nccl, mailbox or roce", .{ backend, b });
            return error.BadSetting;
        };
        c.mailbox_max_bytes = 1024 * try int(usize, get, "TF_TP_MAILBOX_MAX_KB", 256, 4, 16 * 1024);
        if (c.backend == .roce and c.mailbox_max_bytes > max_rdma_write) {
            log.warn("TF_TP_MAILBOX_MAX_KB={d}: a RoCE write is capped at {d} KiB; refusing to start", .{ c.mailbox_max_bytes / 1024, max_rdma_write / 1024 });
            return error.BadSetting;
        }
        c.roce_chunked_bytes = 1024 * try int(usize, get, "TF_TP_ROCE_CHUNKED_KB", 0, 0, 64 * 1024);
        c.mailbox_timeout_ns = try seconds(get, "TF_TP_MAILBOX_TIMEOUT_S", 120, 0.001, 86400);
        if (get("TF_TP_INBOX")) |v| c.mailbox_inbox = std.meta.stringToEnum(Inbox, std.mem.trim(u8, v, " ")) orelse {
            log.warn("TF_TP_INBOX={s}: expected host, device or auto", .{v});
            return error.BadSetting;
        };
        c.mailbox_ll_bytes = 1024 * try int(usize, get, "TF_TP_MAILBOX_LL_KB", 0, 0, 1024);
        c.mailbox_ce_bytes = 1024 * try int(usize, get, "TF_TP_MAILBOX_CE_KB", 1024, 0, 1 << 20);
        if (get("TF_TP_FAILFAST")) |v| c.failfast = !(std.mem.eql(u8, v, "0") or std.mem.eql(u8, v, "off"));
        c.grace_ns = try seconds(get, "TF_TP_FAILFAST_GRACE_S", 1.0, 0, 60);
        c.report_ns = try seconds(get, "TF_TP_PEER_MEM_S", 0.5, 0.01, 60);
        c.nccl_lib = nccl.Library.pathFrom(get("TF_NCCL_LIB")) catch return error.BadSetting;
        c.roce_hca = get("TF_TP_ROCE_HCA");
        c.link = get("TF_TP_LINK");
        c.roce_hcas = try int(u8, get, "TF_TP_ROCE_HCAS", 2, 1, 2);
        c.roce_tc = try int(u8, get, "TF_TP_ROCE_TC", try int(u8, get, "NCCL_IB_TC", 0, 0, 255), 0, 255);
        if (try int(u8, get, "TF_TP_ROCE_FAST", 0, 0, 1) == 1) {
            const pollers = try int(u32, get, "TF_TP_ROCE_POLLERS", 1, 1, 8);
            const stagger = try int(u32, get, "TF_TP_ROCE_STAGGER_NS", 150, 0, 65535);
            c.roce_fast = 1 | (pollers << 8) | (stagger << 16);
        }
        c.roce_relay = try int(u8, get, "TF_TP_ROCE_RELAY", 0, 0, 1) == 1;
        if (c.roce_relay and c.world != 4) {
            log.warn("TF_TP_ROCE_RELAY=1 needs a four-rank world (given {d})", .{c.world});
            return error.BadSetting;
        }
        c.roce_relay_max_bytes = 1024 * try int(usize, get, "TF_TP_ROCE_RELAY_MAX_KB", 64, 4, max_rdma_write / 1024);
        c.roce_blocks = try int(u32, get, "TF_TP_ROCE_BLOCKS", 16, 1, 16);
        if (c.roce_blocks & (c.roce_blocks - 1) != 0) {
            log.warn("TF_TP_ROCE_BLOCKS={d}: expected a power of two", .{c.roce_blocks});
            return error.BadSetting;
        }
        c.roce_cpu = try parsePin(get("TF_TP_ROCE_CPU"), "TF_TP_ROCE_CPU");
        if (get("TF_TP_ROCE_WIRE")) |w| c.roce_wire = std.meta.stringToEnum(@TypeOf(c.roce_wire), w) orelse {
            log.warn("TF_TP_ROCE_WIRE={s}: expected verbs or shm", .{w});
            return error.BadSetting;
        };
        const fallback = "TF_TP_ROCE_FALLBACK";
        if (get(fallback)) |f| c.roce_fallback = std.meta.stringToEnum(Fallback, f) orelse {
            log.warn("{s}={s}: expected nccl or error", .{ fallback, f });
            return error.BadSetting;
        };
        if (get("TF_TP_PLAN_LINK")) |l| {
            const mode = std.mem.trim(u8, l, " ");
            if (std.mem.eql(u8, mode, "rdma")) {
                c.plan_spin_ns = 1000 * try int(u64, get, "TF_TP_PLAN_SPIN_US", 5000, 0, 10_000_000);
            } else if (!std.mem.eql(u8, mode, "tcp") and !std.mem.eql(u8, mode, "nccl")) {
                log.warn("TF_TP_PLAN_LINK={s}: expected nccl, tcp or rdma", .{l});
                return error.BadSetting;
            }
        }
        c.plan_pin = try parsePin(get("TF_TP_PLAN_PIN"), "TF_TP_PLAN_PIN");
        c.graph_cache_env = get("TF_GRAPH_CACHE");
        const secret_path = @import("sys").environment.path("TF_RANK_SECRET_FILE", get("TF_RANK_SECRET_FILE")) catch {
            log.warn("{s}: expected a key-file path without control characters", .{auth.env_name});
            return error.BadSetting;
        };
        if (secret_path) |path| {
            c.secret = keyFile(path) catch |e| {
                log.warn("{s}: {s}", .{ auth.env_name, auth.explain(e) orelse @errorName(e) });
                return error.BadSetting;
            };
        } else c.own_key = true;
        return c;
    }

    pub fn fromEnv() Error!Config {
        return parse(&envGet);
    }

    pub fn fromEnvFor(world: u32, rank: u32) Error!Config {
        return parseFor(&envGet, world, rank);
    }

    /// --encrypt-link's settings whatever the variables say: RoCE, chunked, no NCCL fallback, fail-fast; or a refusal.
    /// `hardware` is injectable so a test can exercise both the sealed and the no-AES refusal path on one build;
    /// real callers pass `link_seal.hardware`, the comptime-detected value for the binary's own CPU target.
    pub fn sealedLink(c: Config, kernel_image: bool, force_host: bool, hardware: bool) Error!Config {
        if (link_seal.refusal(.{ .world = c.world, .keyed = c.secret.keyed, .secret_file = !c.own_key, .kernel_image = kernel_image, .force_host = force_host, .relay = c.roce_relay, .slot_bytes = c.mailbox_max_bytes, .max_write = max_rdma_write, .hardware = hardware })) |why| {
            log.warn("--encrypt-link: refusing to start: {s}", .{why});
            return error.BadSetting;
        }
        var out = c;
        out.backend = .roce;
        out.roce_fallback = .@"error";
        out.roce_chunked_bytes = std.math.maxInt(usize);
        out.failfast = true;
        return out;
    }

    pub fn resolved(c: Config) Config {
        var out = c;
        if (out.graph_cache_env == null) out.graph_cache_env = envGet("TF_GRAPH_CACHE");
        return out;
    }

    /// The settings both ranks must share (everything but rank, device and timeouts), as bytes to compare.
    pub fn digest(c: Config) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(std.mem.asBytes(&c.world));
        h.update(std.mem.asBytes(&c.backend));
        h.update(std.mem.asBytes(&c.mailbox_max_bytes));
        if (c.mailbox_ranks != 2) {
            h.update("mailbox-ranks");
            h.update(std.mem.asBytes(&c.mailbox_ranks));
        }
        h.update(std.mem.asBytes(&c.roce_chunked_bytes));
        h.update(std.mem.asBytes(&c.failfast));
        h.update(std.mem.asBytes(&c.roce_wire));
        h.update(std.mem.asBytes(&c.roce_fallback));
        if (c.roce_relay) {
            h.update("four-rank-relay");
            h.update(std.mem.asBytes(&c.roce_relay_max_bytes));
        }
        if (c.family_settings.len != 0) {
            h.update("family-settings");
            h.update(std.mem.asBytes(&c.family_settings.len));
            h.update(c.family_settings);
        }
        if (c.graph_cache) |g| h.update(&g.effective(c.graph_cache_env).digest());
        if (c.encrypt_link) h.update("encrypt-link"); // a rank without it would read sealed bytes as tensors
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// Resolves `roce_cpu` to an explicit CPU or `auto`'s highest cpu_capacity (avoiding explicit `plan_pin`).
    pub fn resolvedRoceCpu(c: Config) ?u32 {
        const want = c.roce_cpu orelse return null;
        return switch (want) {
            .cpu => |cpu| cpu,
            .auto => blk: {
                if (comptime @import("builtin").os.tag != .linux) break :blk null;
                const avoid: ?u32 = if (c.plan_pin) |pp| switch (pp) {
                    .cpu => |cpu| cpu,
                    .auto => null,
                } else null;
                const picked = @import("planlink.zig").bestCpu(avoid);
                if (picked == null) {
                    log.info("[tensorfold] tp: TF_TP_ROCE_CPU=auto: no cpu_capacity differs among the allowed CPUs; the RoCE proxy stays unpinned", .{});
                }
                break :blk picked;
            },
        };
    }

    /// TF_TP_LINK with quotes, backslashes and control bytes replaced, so a RESULT line stays JSON.
    pub fn linkLabel(c: Config, buf: []u8) []const u8 {
        const s = c.link orelse "unnamed link (set TF_TP_LINK)";
        var n = @min(s.len, buf.len);
        if (n < s.len) while (n > 0 and s[n] & 0xc0 == 0x80) : (n -= 1) {}; // a cut name ends on a whole character
        for (s[0..n], buf[0..n]) |ch, *o| o.* = if (ch == '"' or ch == '\\' or ch < 0x20) '?' else ch;
        return buf[0..n];
    }
};

fn keyFile(path: []const u8) auth.key.Error!auth.Secret {
    var buf: [4096]u8 = undefined;
    if (path.len >= buf.len) return error.SecretUnreadable;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return auth.Secret.fromFile(buf[0..path.len :0]);
}

fn envGet(name: []const u8) ?[]const u8 {
    var buf: [64]u8 = undefined;
    if (name.len >= buf.len) return null;
    @memcpy(buf[0..name.len], name);
    buf[name.len] = 0;
    const v = (@import("sys").environment.Process{}).get(buf[0..name.len :0]) orelse return null;
    return if (v.len == 0) null else v;
}

fn parsePin(raw: ?[]const u8, name: []const u8) Error!?PlanPin {
    const s = raw orelse return null;
    const v = std.mem.trim(u8, s, " ");
    if (std.mem.eql(u8, v, "auto")) return .auto;
    if (std.mem.eql(u8, v, "-1") or std.mem.eql(u8, v, "off")) return null;
    const cpu = std.fmt.parseInt(u32, v, 10) catch {
        log.warn("{s}={s}: expected an integer", .{ name, s });
        return error.BadSetting;
    };
    if (cpu > 4095) {
        log.warn("{s}={d}: expected 0..4095", .{ name, cpu });
        return error.BadSetting;
    }
    return .{ .cpu = cpu };
}

fn int(comptime T: type, get: *const fn ([]const u8) ?[]const u8, name: []const u8, default: T, lo: T, hi: T) Error!T {
    const raw = get(name) orelse return default;
    const v = std.fmt.parseInt(T, std.mem.trim(u8, raw, " "), 10) catch {
        log.warn("{s}={s}: expected an integer", .{ name, raw });
        return error.BadSetting;
    };
    if (v < lo or v > hi) {
        log.warn("{s}={d}: expected {d}..{d}", .{ name, v, lo, hi });
        return error.BadSetting;
    }
    return v;
}

fn seconds(get: *const fn ([]const u8) ?[]const u8, name: []const u8, default: f64, lo: f64, hi: f64) Error!u64 {
    const v = if (get(name)) |raw| std.fmt.parseFloat(f64, std.mem.trim(u8, raw, " ")) catch {
        log.warn("{s}={s}: expected seconds", .{ name, raw });
        return error.BadSetting;
    } else default;
    if (!(v >= lo and v <= hi)) {
        log.warn("{s}={d}: expected {d}..{d} s", .{ name, v, lo, hi });
        return error.BadSetting;
    }
    return @intFromFloat(v * std.time.ns_per_s);
}

const Fake = struct {
    var pairs: []const [2][]const u8 = &.{};
    fn get(name: []const u8) ?[]const u8 {
        for (pairs) |p| if (std.mem.eql(u8, p[0], name)) return p[1];
        return null;
    }
};

test "family settings join the agreement digest: equal ones agree, a different or missing one does not" {
    const t = std.testing;
    const a: Config = .{ .family_settings = "TF_DSV41_PREFILL=cone" };
    const b: Config = .{ .family_settings = "TF_DSV41_PREFILL=cone" };
    const c: Config = .{ .family_settings = "TF_DSV41_PREFILL=full" };
    try t.expectEqualSlices(u8, &a.digest(), &b.digest());
    try t.expect(!std.mem.eql(u8, &a.digest(), &c.digest()));
    try t.expect(!std.mem.eql(u8, &a.digest(), &(Config{}).digest()));
    // a family without settings keeps the digest it had
    try t.expectEqualSlices(u8, &(Config{}).digest(), &(Config{ .family_settings = "" }).digest());
}

test "defaults: the plan link 7 ports past the rendezvous, NCCL, fail-fast on" {
    Fake.pairs = &.{ .{ "TF_TP_RANK", "1" }, .{ "TF_TP_PORT", "29600" } };
    const c = try Config.parse(&Fake.get);
    try std.testing.expectEqual(@as(u32, 1), c.rank);
    try std.testing.expectEqual(@as(u16, 29607), c.link_port);
    try std.testing.expectEqual(Backend.nccl, c.backend);
    try std.testing.expectEqual(std.time.ns_per_s, c.grace_ns);
    try std.testing.expectEqual(std.time.ns_per_s / 2, c.report_ns);
}

test "rank 0 listens on the link's address (TF_TP_MASTER) unless TF_TP_LISTEN names another" {
    Fake.pairs = &.{.{ "TF_TP_MASTER", "192.0.2.7" }};
    try std.testing.expect((try Config.parse(&Fake.get)).listen == null);
    Fake.pairs = &.{ .{ "TF_TP_MASTER", "192.0.2.7" }, .{ "TF_TP_LISTEN", "0.0.0.0" } };
    try std.testing.expectEqualStrings("0.0.0.0", (try Config.parse(&Fake.get)).listen.?);
}

test "TF_NCCL_LIB follows the loader's rule: a path is kept, blank keeps libnccl.so.2, a control byte is refused" {
    Fake.pairs = &.{.{ "TF_NCCL_LIB", "/fixture/nccl/libnccl.so.2" }};
    try std.testing.expectEqualStrings("/fixture/nccl/libnccl.so.2", (try Config.parse(&Fake.get)).nccl_lib);
    Fake.pairs = &.{.{ "TF_NCCL_LIB", " \t" }};
    try std.testing.expectEqualStrings("libnccl.so.2", (try Config.parse(&Fake.get)).nccl_lib);
    Fake.pairs = &.{.{ "TF_NCCL_LIB", "libnccl.so.2\n" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
}

test "bad settings are refused and the digest ignores the rank" {
    Fake.pairs = &.{.{ "TF_TP_RANK", "2" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{.{ "TF_COMM_BACKEND", "rdma" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{ .{ "TF_COMM_BACKEND", "roce" }, .{ "TF_TP_ROCE_HCA", "rocep1s0f1,roceP2p1s0f1" }, .{ "NCCL_IB_TC", "106" } };
    const r = try Config.parse(&Fake.get);
    try std.testing.expectEqual(Backend.roce, r.backend);
    try std.testing.expectEqual(@as(u8, 106), r.roce_tc);
    try std.testing.expectEqualStrings("rocep1s0f1,roceP2p1s0f1", r.roce_hca.?);
    Fake.pairs = &.{ .{ "TF_COMM_BACKEND", "mailbox" }, .{ "TF_TP_MAILBOX_MAX_KB", "64" }, .{ "TF_TP_FAILFAST_GRACE_S", "0.25" } };
    const a = try Config.parse(&Fake.get);
    try std.testing.expectEqual(@as(usize, 64 * 1024), a.mailbox_max_bytes);
    try std.testing.expectEqual(std.time.ns_per_s / 4, a.grace_ns);
    var b = a;
    b.rank = 1;
    try std.testing.expectEqualSlices(u8, &a.digest(), &b.digest());
    b.mailbox_max_bytes = 1024;
    try std.testing.expect(!std.mem.eql(u8, &a.digest(), &b.digest()));
}

test "the plan link's spin and pin, the RoCE grid cap" {
    Fake.pairs = &.{ .{ "TF_COMM_BACKEND", "roce" }, .{ "TF_TP_MAILBOX_MAX_KB", "1024" }, .{ "TF_TP_ROCE_FALLBACK", "error" }, .{ "TF_TP_PLAN_LINK", "rdma" }, .{ "TF_TP_PLAN_PIN", "auto" } };
    const p = try Config.parse(&Fake.get);
    try std.testing.expectEqual(Backend.roce, p.backend);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), p.mailbox_max_bytes);
    try std.testing.expectEqual(Fallback.@"error", p.roce_fallback);
    try std.testing.expectEqual(@as(u64, 5000 * 1000), p.plan_spin_ns);
    try std.testing.expectEqual(PlanPin.auto, p.plan_pin.?);
    Fake.pairs = &.{ .{ "TF_TP_PLAN_LINK", "tcp" }, .{ "TF_TP_PLAN_PIN", "7" } }; // tcp blocks at once; an explicit CPU
    const o = try Config.parse(&Fake.get);
    try std.testing.expectEqual(@as(u64, 0), o.plan_spin_ns);
    try std.testing.expectEqual(PlanPin{ .cpu = 7 }, o.plan_pin.?);
    Fake.pairs = &.{ .{ "TF_TP_PLAN_LINK", "rdma" }, .{ "TF_TP_PLAN_SPIN_US", "200" }, .{ "TF_TP_PLAN_PIN", "-1" } };
    const s = try Config.parse(&Fake.get);
    try std.testing.expectEqual(@as(u64, 200 * 1000), s.plan_spin_ns);
    try std.testing.expect(s.plan_pin == null);
    Fake.pairs = &.{.{ "TF_TP_PLAN_LINK", "udp" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{}; // the RoCE grid cap: 16 unset, powers of two only
    try std.testing.expectEqual(@as(u32, 16), (try Config.parse(&Fake.get)).roce_blocks);
    Fake.pairs = &.{.{ "TF_TP_ROCE_BLOCKS", "4" }};
    try std.testing.expectEqual(@as(u32, 4), (try Config.parse(&Fake.get)).roce_blocks);
    Fake.pairs = &.{.{ "TF_TP_ROCE_BLOCKS", "12" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{.{ "TF_TP_ROCE_CPU", "auto" }};
    try std.testing.expectEqual(PlanPin.auto, (try Config.parse(&Fake.get)).roce_cpu.?);
    Fake.pairs = &.{.{ "TF_TP_ROCE_CPU", "18" }};
    try std.testing.expectEqual(PlanPin{ .cpu = 18 }, (try Config.parse(&Fake.get)).roce_cpu.?);
    Fake.pairs = &.{.{ "TF_TP_ROCE_CPU", "off" }};
    try std.testing.expect((try Config.parse(&Fake.get)).roce_cpu == null);
    Fake.pairs = &.{.{ "TF_TP_ROCE_CPU", "-1" }};
    try std.testing.expect((try Config.parse(&Fake.get)).roce_cpu == null);
    Fake.pairs = &.{.{ "TF_TP_ROCE_CPU", "bad" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{};
}

test "resolvedRoceCpu honors explicit CPU, disables on null, and avoids collision with plan_pin on auto" {
    const explicit: Config = .{ .roce_cpu = .{ .cpu = 7 } };
    try std.testing.expectEqual(@as(?u32, 7), explicit.resolvedRoceCpu());
    const unpinned: Config = .{};
    try std.testing.expectEqual(@as(?u32, null), unpinned.resolvedRoceCpu());
    const both_auto: Config = .{ .roce_cpu = .auto, .plan_pin = .auto };
    const picked = both_auto.resolvedRoceCpu();
    if (@import("builtin").os.tag == .linux) {
        if (picked) |roce_cpu| {
            // Hybrid host (e.g. GB10): RoCE proxy and PlanLink resolve to distinct high-capacity CPUs.
            if (@import("planlink.zig").bestCpu(roce_cpu)) |plan_cpu| {
                try std.testing.expect(plan_cpu != roce_cpu);
            }
            // Explicit plan_pin on that CPU makes auto RoCE pick a different CPU when available.
            const avoid_plan: Config = .{ .roce_cpu = .auto, .plan_pin = .{ .cpu = roce_cpu } };
            if (avoid_plan.resolvedRoceCpu()) |alt_cpu| {
                try std.testing.expect(alt_cpu != roce_cpu);
            }
        }
    } else {
        try std.testing.expectEqual(@as(?u32, null), picked);
    }
}

test "the digest holds the graph cache's effective settings: 0, off and OFF agree, on and off differ" {
    Fake.pairs = &.{.{ "TF_GRAPH_CACHE", "0" }};
    var zero = try Config.parse(&Fake.get);
    Fake.pairs = &.{.{ "TF_GRAPH_CACHE", "OFF" }};
    var upper = try Config.parse(&Fake.get);
    Fake.pairs = &.{.{ "TF_GRAPH_CACHE", "1" }};
    var one = try Config.parse(&Fake.get);
    Fake.pairs = &.{};
    var unset = try Config.parse(&Fake.get);
    try std.testing.expectEqualSlices(u8, &zero.digest(), &unset.digest()); // no cache installed: not compared
    for ([_]*Config{ &zero, &upper, &one, &unset }) |c| c.graph_cache = .{};
    var max0 = unset;
    max0.graph_cache = .{ .max = 0 };
    try std.testing.expectEqualSlices(u8, &zero.digest(), &upper.digest());
    try std.testing.expectEqualSlices(u8, &zero.digest(), &max0.digest());
    try std.testing.expectEqualSlices(u8, &one.digest(), &unset.digest());
    try std.testing.expect(!std.mem.eql(u8, &zero.digest(), &unset.digest()));
    var family = unset;
    family.graph_cache = .{ .max = 8, .hold = true };
    try std.testing.expect(!std.mem.eql(u8, &family.digest(), &unset.digest()));
    var family_off = upper;
    family_off.graph_cache = family.graph_cache;
    try std.testing.expectEqualSlices(u8, &zero.digest(), &family_off.digest());
}

test "relay setting is opt-in, agreed in the digest, and refuses other worlds" {
    Fake.pairs = &.{};
    const plain = try Config.parse(&Fake.get);
    try std.testing.expect(!plain.roce_relay);
    Fake.pairs = &.{ .{ "TF_TP_WORLD", "4" }, .{ "TF_TP_ROCE_RELAY", "1" } };
    const ring = try Config.parse(&Fake.get);
    try std.testing.expect(ring.roce_relay);
    var mesh = ring;
    mesh.roce_relay = false;
    try std.testing.expect(!std.mem.eql(u8, &ring.digest(), &mesh.digest()));
    Fake.pairs = &.{.{ "TF_TP_ROCE_RELAY", "1" }};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{ .{ "TF_TP_WORLD", "3" }, .{ "TF_TP_ROCE_RELAY", "1" } };
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{ .{ "TF_TP_WORLD", "4" }, .{ "TF_TP_ROCE_RELAY", "2" } };
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    Fake.pairs = &.{};
}

test "relay family world: actual family placement wins over the standalone defaults or overrides" {
    Fake.pairs = &.{.{ "TF_TP_ROCE_RELAY", "1" }};
    const family = try Config.parseFor(&Fake.get, 4, 3);
    try std.testing.expectEqual(@as(u32, 4), family.world);
    try std.testing.expectEqual(@as(u32, 3), family.rank);
    try std.testing.expectError(error.BadSetting, Config.parseFor(&Fake.get, 3, 0));
    try std.testing.expectError(error.BadSetting, Config.parseFor(&Fake.get, 2, 0));
    Fake.pairs = &.{ .{ "TF_TP_ROCE_RELAY", "1" }, .{ "TF_TP_WORLD", "2" }, .{ "TF_TP_RANK", "1" } };
    try std.testing.expectEqual(@as(u32, 3), (try Config.parseFor(&Fake.get, 4, 3)).rank);
    try std.testing.expectError(error.BadSetting, Config.parseFor(&Fake.get, 2, 0));
    Fake.pairs = &.{};
}

test "relay ceiling: default, named validation, slot independence and rank agreement" {
    Fake.pairs = &.{ .{ "TF_TP_ROCE_RELAY", "1" }, .{ "TF_TP_WORLD", "4" } };
    const a = try Config.parse(&Fake.get);
    try std.testing.expectEqual(@as(usize, 64 * 1024), a.roce_relay_max_bytes);
    try std.testing.expectEqual(@as(usize, 256 * 1024), a.mailbox_max_bytes);
    Fake.pairs = &.{ .{ "TF_TP_ROCE_RELAY", "1" }, .{ "TF_TP_WORLD", "4" }, .{ "TF_TP_ROCE_RELAY_MAX_KB", "128" } };
    const b = try Config.parse(&Fake.get);
    try std.testing.expectEqual(@as(usize, 128 * 1024), b.roce_relay_max_bytes);
    try std.testing.expect(!std.mem.eql(u8, &a.digest(), &b.digest()));
    for ([_][]const u8{ "0", "3", "1025", "-1", "invalid" }) |bad| {
        Fake.pairs = &.{.{ "TF_TP_ROCE_RELAY_MAX_KB", bad }};
        try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
    }
    Fake.pairs = &.{};
}

test "the link label: quotes, backslashes and control bytes become ?, and a cut name ends on a whole character" {
    var buf: [8]u8 = undefined;
    // an 8-byte buffer: é and € across the cut, and € ending exactly at it
    const cases = [_][2][]const u8{
        .{ "a\"b\\c\td", "a?b?c?d" },
        .{ "abcdefgh!", "abcdefgh" },
        .{ "abcdefg\u{e9}", "abcdefg" },
        .{ "abcdef\u{20ac}", "abcdef" },
        .{ "abcde\u{20ac}", "abcde\u{20ac}" },
    };
    for (cases) |p| try std.testing.expectEqualStrings(p[1], (Config{ .link = p[0] }).linkLabel(&buf));
    var wide: [64]u8 = undefined;
    Fake.pairs = &.{.{ "TF_TP_LINK", "cable \"2\"" }};
    try std.testing.expectEqualStrings("cable ?2?", (try Config.parse(&Fake.get)).linkLabel(&wide));
    Fake.pairs = &.{};
    try std.testing.expectEqualStrings("unnamed link (set TF_TP_LINK)", (try Config.parse(&Fake.get)).linkLabel(&wide));
}

test "rank secret settings: unset and blank select no secret" {
    defer Fake.pairs = &.{};
    for ([_][]const [2][]const u8{ &.{}, &.{.{ "TF_RANK_SECRET_FILE", "" }}, &.{.{ "TF_RANK_SECRET_FILE", " \t" }} }) |pairs| {
        Fake.pairs = pairs;
        const c = try Config.parse(&Fake.get);
        try std.testing.expect(!c.secret.keyed and c.own_key);
    }
}

test "rank secret settings: validate control bytes before reading an existing key file" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "rank\nkey", .{ .permissions = .fromMode(0o600) });
    file.close(io);
    try tmp.dir.writeFile(io, .{ .sub_path = "rank\nkey", .data = "a fictional group key of32 bytes!!" });
    const path = try tmp.dir.realPathFileAlloc(io, "rank\nkey", a);
    Fake.pairs = &.{.{ "TF_RANK_SECRET_FILE", path }};
    defer Fake.pairs = &.{};
    try std.testing.expectError(error.BadSetting, Config.parse(&Fake.get));
}
