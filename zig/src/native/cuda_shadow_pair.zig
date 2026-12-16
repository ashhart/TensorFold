//! Production multi-GPU CUDA shadow-prefill pairing, portable-image gating, and execution identity.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const nemotron = @import("nemotron");
const cuda_disk = @import("cuda_disk.zig");
const disk_identity = @import("disk_identity.zig");
const pc = api.prompt_cache;
const PeerShadowOwner = api.LaneHost.Remote.shadow_owner.PeerShadowOwner;

/// Whether a CUDA family exposes a self-contained portable rows.Image contract without attach-only globals.
pub fn supportsPortableFamily(comptime F: type) bool {
    if (F == nemotron.native) return true;
    if (comptime cuda_disk.keptDisk(F)) |K| {
        return !@hasDecl(K, "attach");
    }
    return false;
}

/// Complete execution, math, overlay, device, and checkpoint parameters bound into snapshot compatibility.
pub const IdentityParams = struct {
    o: api.Open,
    device_name: []const u8 = "GPU",
    capability: u32 = 0,
    driver_version: u64 = 0,
    window: u64 = 0,
    segments: u32 = 1,
    rows: u32 = 0,
    prefill_step: u32 = 0,
    exact_width: u32 = 0,
    kernels: ?[]const u8 = null,
    loaded_family_key: u64 = 0,
    bind_files: bool = false,
};

/// Explicit CUDA environment switch enabling opt-in peer-GPU shadow-prefill pairing (default off).
pub const env_name = "TF_PEER_SHADOW_PREFILL";

/// Returns whether peer-GPU shadow-prefill pairing was explicitly requested via Open or env.
pub fn optInEnabled(o: api.Open) !bool {
    if (o.peer_shadow_prefill) return true;
    return @import("sys").environment.read(bool, env_name, false);
}

/// Returns whether an open configuration is explicitly opted in and eligible for portable peer pairing.
pub fn isEligibleOpen(o: api.Open, store: ?*const pc.Store) bool {
    if (!o.peer_shadow_prefill) return false;
    const s = store orelse return false;
    if (s.family.vtable.rows == null or s.confidential_keep or s.disk != null) return false;
    if (o.tp > 1 or o.slide or o.learn_conversations or o.confidential_keep_seconds > 0) return false;
    if (o.vision != null or o.drafter != null or o.glp != null or o.record != null) return false;
    if (o.remote_prefill.on() or o.remote_prefill.produce != null) return false;
    if (o.myelin or o.ssd_experts_gib != null or o.ple_on_ssd or o.hc_cascade != null) return false;
    return true;
}

/// Binds the family's loaded target facts (including looped adapter digest/config, YaRN, EXLR8) and policy.
pub fn familyLoadedKey(
    comptime F: type,
    a: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    o: api.Open,
    kernels: ?[]const u8,
    loaded: anytype,
) !u64 {
    const profile: disk_identity.Profile = .{ .family = F.model_type, .backend = "cuda" };
    if (F == nemotron.native) {
        const id = try cuda_disk.identityOf(a, io, ctx, o.dir, kernels, &[_]u64{@intFromBool(loaded.target.head != null)}, 0, profile);
        return cuda_disk.withPolicy(id, loaded.target.e);
    }
    if (comptime cuda_disk.keptDisk(F)) |K| {
        if (comptime @hasDecl(K, "attach")) return error.UnsupportedFamily;
        const id = try cuda_disk.keptKey(K, a, io, ctx, o.dir, kernels, loaded.target, 0, profile);
        return if (comptime @hasDecl(K, "prompted")) try K.prompted(a, io, o, id) else id;
    }
    return error.UnsupportedFamily;
}

/// Per-Host shadow pairing state owned by native/cuda.zig:Host; inert unless explicitly opted in.
pub const Slot = struct {
    enabled: bool = false,
    compat_id: u64 = 0,
    device: i32 = -1,
    as_primary: ?*PeerShadowOwner = null,
    as_peer: ?*PeerShadowOwner = null,

    /// Gates on explicit opt-in and portable family support, then binds loaded target and profile identity.
    pub fn prepareFamily(
        s: *Slot,
        comptime F: type,
        a: std.mem.Allocator,
        io: std.Io,
        g: anytype,
        kernels: ?[]const u8,
        loaded: anytype,
        o: api.Open,
        device: anytype,
        device_name: []const u8,
        capability: anytype,
        window: anytype,
        segments: anytype,
        rows: anytype,
        prefill_step: u32,
        exact_width: u32,
        store: ?*const pc.Store,
    ) void {
        s.device = @intCast(device);
        s.enabled = optInEnabled(o) catch false;
        if (!s.enabled) {
            s.compat_id = 0;
            return;
        }
        var opt = o;
        opt.peer_shadow_prefill = true;
        if (comptime !supportsPortableFamily(F)) {
            s.enabled = false;
            s.compat_id = 0;
            return;
        }
        if (!isEligibleOpen(opt, store)) {
            s.enabled = false;
            s.compat_id = 0;
            return;
        }
        if (comptime cuda_disk.keptDisk(F)) |K| {
            if (comptime @hasDecl(K, "bind")) K.bind(loaded.target, &g.ctx);
        }
        const loaded_key = familyLoadedKey(F, a, io, &g.ctx, o, kernels, loaded) catch {
            s.enabled = false;
            s.compat_id = 0;
            return;
        };
        const drv: u64 = @intCast(g.driver.version() catch 0);
        s.compat_id = compatDigest(a, io, .{
            .o = o,
            .device_name = device_name,
            .capability = @intCast(capability),
            .driver_version = drv,
            .window = @intCast(window),
            .segments = @intCast(segments),
            .rows = @intCast(rows),
            .prefill_step = prefill_step,
            .exact_width = exact_width,
            .kernels = kernels,
            .loaded_family_key = loaded_key,
            .bind_files = true,
        }) catch 0;
    }
};

fn hashSlice(h: *std.hash.Wyhash, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, @intCast(bytes.len), .little);
    h.update(&len);
    h.update(bytes);
}

fn hashOptSlice(h: *std.hash.Wyhash, opt: ?[]const u8) void {
    if (opt) |v| {
        h.update(&.{1});
        hashSlice(h, v);
    } else {
        h.update(&.{0});
    }
}

fn hashOptVal(h: *std.hash.Wyhash, comptime T: type, opt: ?T) void {
    if (opt) |v| {
        h.update(&.{1});
        h.update(std.mem.asBytes(&v));
    } else {
        h.update(&.{0});
    }
}

fn hashOptTag(h: *std.hash.Wyhash, opt: anytype) void {
    if (opt) |v| {
        h.update(&.{1});
        hashSlice(h, @tagName(v));
    } else {
        h.update(&.{0});
    }
}

/// Non-zero compatibility digest over checkpoint, binary, kernels, device, all math options, and profile.
pub fn compatDigest(a: std.mem.Allocator, io: std.Io, p: IdentityParams) !u64 {
    var h = std.hash.Wyhash.init(0x5446_5348_4144_4f57);
    if (p.bind_files) {
        const binary = try @import("sys").file_identity.running(a, io);
        @import("sys").file_identity.bind(&h, binary);
        try disk_identity.checkpoint(&h, a, io, p.o.dir);
        if (p.kernels) |kdir| {
            const kdigest = try cuda.aot.identity.hash(a, io, kdir);
            h.update(&.{1});
            h.update(std.mem.asBytes(&kdigest));
        } else {
            h.update(&.{0});
        }
    } else {
        hashSlice(&h, p.o.dir);
        hashOptSlice(&h, p.kernels);
    }
    hashSlice(&h, p.o.model_type);
    hashSlice(&h, p.device_name);
    const nums = [_]u64{
        p.capability,
        p.driver_version,
        p.window,
        p.segments,
        p.rows,
        p.prefill_step,
        p.exact_width,
        @intFromBool(p.o.drafts),
        @intFromBool(p.o.kv8),
        @intFromBool(p.o.prompt_int8),
        p.o.drafter_bits,
        p.loaded_family_key,
    };
    h.update(std.mem.sliceAsBytes(&nums));
    hashOptSlice(&h, p.o.variant);
    hashOptTag(&h, p.o.precision);
    hashOptTag(&h, p.o.embedding_residency);
    hashOptVal(&h, f64, p.o.rope_yarn);
    hashOptVal(&h, u32, p.o.loops);
    hashOptSlice(&h, p.o.loop_adapter);
    hashOptVal(&h, u32, p.o.loop_passes);
    hashOptVal(&h, f32, p.o.loop_cd_omega);
    hashOptVal(&h, bool, p.o.loop_cd_ref_first);
    hashOptVal(&h, u32, p.o.mtp_drafts);
    hashOptVal(&h, f64, p.o.mtp_confidence);
    hashSlice(&h, p.o.policy);
    hashOptSlice(&h, p.o.speed_up);
    hashOptSlice(&h, p.o.hc_cascade);
    hashOptVal(&h, bool, p.o.hc_cascade_phase_gated);
    disk_identity.profile(&h, .{ .family = p.o.model_type, .backend = "cuda" });
    const digest = h.final();
    return if (digest == 0) 1 else digest;
}

const max_registered: usize = 64;

const Candidate = struct {
    host_ptr: *anyopaque,
    lane_host: *api.LaneHost,
    snapshots: pc.Snapshots,
    compat_id: u64,
    device: i32,
    as_peer: *?*PeerShadowOwner,
};

var registry_mutex: std.Io.Mutex = .init;
var candidates: [max_registered]?Candidate = @splat(null);

/// Registers a serving CUDA Host and auto-pairs it with an idle portable-snapshot peer on a distinct GPU.
pub fn registerAndPair(h: anytype, io: std.Io, info: api.Info) !void {
    if (!h.shadow.enabled or h.shadow.compat_id == 0) return;
    const store = h.store orelse return;
    if (store.family.vtable.rows == null or store.confidential_keep or store.disk != null) return;
    const self_ptr: *anyopaque = @ptrCast(h);

    var peer_idx: ?usize = null;
    var peer_lane: *api.LaneHost = undefined;
    var peer_snaps: pc.Snapshots = undefined;
    var peer_compat: u64 = 0;
    var peer_rank: u32 = 1;
    var peer_slot: *?*PeerShadowOwner = undefined;

    registry_mutex.lockUncancelable(io);
    defer registry_mutex.unlock(io);

    for (candidates, 0..) |maybe, i| {
        const c = maybe orelse continue;
        if (c.host_ptr == self_ptr) continue;
        if (c.compat_id != h.shadow.compat_id) continue;
        if (c.as_peer.* != null) continue;
        if (c.snapshots.vtable.rows == null) continue;
        if (c.device >= 0 and h.shadow.device >= 0 and c.device == h.shadow.device) continue;
        peer_idx = i;
        peer_lane = c.lane_host;
        peer_snaps = c.snapshots;
        peer_compat = c.compat_id;
        peer_rank = if (c.device >= 0) @intCast(c.device) else 1;
        peer_slot = c.as_peer;
        break;
    }

    if (peer_idx != null) {
        const chunk_grid: u32 = if (info.prefill_step > 0) info.prefill_step else 256;
        const owner = try PeerShadowOwner.attachPair(h.gpa, io, &h.host, peer_lane, peer_snaps, .{
            .cfg = .{ .chunk_grid = chunk_grid },
            .primary_compat_id = h.shadow.compat_id,
            .peer_compat_id = peer_compat,
            .peer_rank = peer_rank,
        });
        h.shadow.as_primary = owner;
        peer_slot.* = owner;
        return;
    }

    // No compatible idle peer yet: register this host as an available peer candidate.
    for (&candidates) |*slot| {
        if (slot.* == null) {
            slot.* = .{
                .host_ptr = self_ptr,
                .lane_host = &h.host,
                .snapshots = store.family,
                .compat_id = h.shadow.compat_id,
                .device = h.shadow.device,
                .as_peer = &h.shadow.as_peer,
            };
            return;
        }
    }
}

/// Removes a stopping CUDA Host from the candidate pool and detaches primary/peer owners safely.
pub fn unregisterAndClose(h: anytype) void {
    if (!h.shadow.enabled and h.shadow.compat_id == 0 and h.shadow.as_primary == null and h.shadow.as_peer == null) return;
    const self_ptr: *anyopaque = @ptrCast(h);
    var as_primary: ?*PeerShadowOwner = null;
    var as_peer: ?*PeerShadowOwner = null;

    registry_mutex.lockUncancelable(h.host.io);
    for (&candidates) |*slot| {
        if (slot.*) |c| if (c.host_ptr == self_ptr) {
            slot.* = null;
        };
    }
    as_primary = h.shadow.as_primary;
    h.shadow.as_primary = null;
    as_peer = h.shadow.as_peer;
    h.shadow.as_peer = null;
    registry_mutex.unlock(h.host.io);

    if (as_primary) |owner| owner.detachPrimary();
    if (as_peer) |owner| owner.detachPeer();
}
