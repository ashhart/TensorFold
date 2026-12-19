//! Production PeerShadowOwner: validates portable snapshot support, arbitrates peer load, and enforces teardown.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const shadow = @import("peer_shadow_prefill.zig");
const worker = @import("peer_shadow_worker.zig");
const transport = @import("peer_shadow_transport.zig");
const remote = @import("lane_remote.zig");

/// Bridges live peer LaneHost scheduler state onto PeerLoad atomics and immediate worker preemption.
pub const PeerWatcher = struct {
    load: *transport.PeerLoad,
    runtime: *worker.Runtime,

    pub fn syncFromHost(w: *PeerWatcher, available: bool, active_streams: u32, queued_foreground: u32) void {
        w.load.available.store(available, .release);
        w.load.active_streams.store(active_streams, .release);
        w.load.queued_foreground.store(queued_foreground, .release);
        const busy = !available or active_streams > 0 or queued_foreground > 0;
        w.runtime.notifyPeerForeground(busy);
    }
};

pub const Options = struct {
    cfg: shadow.Config = .{},
    max_entries: usize = 8,
    primary_compat_id: u64 = 0,
    peer_compat_id: u64 = 0,
    peer_rank: u32 = 1,
};

pub const AttachError = error{
    SameHost,
    SnapshotIncompatible,
    SnapshotNotPortable,
    UnsupportedPeerPolicy,
    InvalidChunkGrid,
    InvalidMaxAnswerTokens,
} || std.mem.Allocator.Error || std.Thread.SpawnError;

/// Owns the peer transport, scheduler load watcher, and worker runtime across primary/peer teardown orders.
pub const PeerShadowOwner = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    primary_host: *LaneHost,
    peer_host: *LaneHost,
    compat_id: u64,
    load: transport.PeerLoad,
    peer_transport: transport.BackendPeerTransport,
    runtime: ?*worker.Runtime,
    watcher: PeerWatcher,
    detach_mutex: std.Io.Mutex = .init,
    primary_attached: bool = true,
    peer_attached: bool = true,
    refs: usize = 2,

    /// Validates portable image contract and policy, binds idle-park exclusion, and attaches runtime to primary.
    pub fn attachPair(
        gpa: std.mem.Allocator,
        io: std.Io,
        primary: *LaneHost,
        peer: *LaneHost,
        peer_snapshots: pc.Snapshots,
        opts: Options,
    ) AttachError!*PeerShadowOwner {
        if (primary == peer) return error.SameHost;
        if (opts.primary_compat_id != opts.peer_compat_id) return error.SnapshotIncompatible;
        if (opts.cfg.chunk_grid == 0) return error.InvalidChunkGrid;
        if (opts.cfg.max_answer_tokens == 0) return error.InvalidMaxAnswerTokens;

        // Require an explicit portable rows.Image contract on BOTH receiving primary and producing peer.
        const primary_store = primary.cache orelse return error.SnapshotNotPortable;
        if (primary_store.family.vtable.rows == null or peer_snapshots.vtable.rows == null) {
            return error.SnapshotNotPortable;
        }
        // Refuse confidential-keep hosts where shadow prefixes cannot carry per-request retention/expiry.
        if (primary_store.confidential_keep) return error.UnsupportedPeerPolicy;
        if (peer.cache) |ps| if (ps.confidential_keep) return error.UnsupportedPeerPolicy;

        const owner = try gpa.create(PeerShadowOwner);
        errdefer gpa.destroy(owner);

        peer.mutex.lockUncancelable(io);
        const init_avail = !peer.closing.load(.acquire) and !peer.stale.load(.acquire);
        const init_active: u32 = @intCast(peer.admitted.items.len);
        var init_fg_queued: u32 = 0;
        for (peer.queued.items) |job| if (!job.request.background) {
            init_fg_queued += 1;
        };
        const thread_bind: ?transport.ThreadBind = if (peer.on_thread) |ot| .{ .ctx = ot.ctx, .run = ot.run } else null;
        peer.handoff.peer_shadow_detached = false;
        peer.handoff.peer_engine_idle = false;
        peer.handoff.peer_shadow_active = false;
        peer.handoff.peer_drop_waiting = 0;
        peer.handoff.peer_drop_granted = false;
        peer.mutex.unlock(io);

        owner.* = .{
            .gpa = gpa,
            .io = io,
            .primary_host = primary,
            .peer_host = peer,
            .compat_id = opts.primary_compat_id,
            .load = .{
                .peer_rank = opts.peer_rank,
                .available = .init(init_avail),
                .active_streams = .init(init_active),
                .queued_foreground = .init(init_fg_queued),
            },
            .peer_transport = .{
                .gpa = gpa,
                .io = io,
                .peer_host = peer,
                .backend = peer.core.backend,
                .snapshots = peer_snapshots,
                .load = undefined,
                .on_thread = thread_bind,
            },
            .runtime = null,
            .watcher = undefined,
        };
        owner.peer_transport.load = &owner.load;
        const rt = try worker.Runtime.init(gpa, io, opts.cfg, owner.peer_transport.transport(), opts.max_entries);
        errdefer rt.deinit();
        owner.runtime = rt;

        owner.watcher = .{ .load = &owner.load, .runtime = rt };
        if (!init_avail or init_active > 0 or init_fg_queued > 0) rt.notifyPeerForeground(true);

        peer.mutex.lockUncancelable(io);
        peer.handoff.shadow_peer = &owner.watcher;
        // Wake an already-sleeping idle peer so it immediately marks peer_engine_idle past maintenance.
        peer.wake.signal(io);
        peer.mutex.unlock(io);
        errdefer {
            peer.mutex.lockUncancelable(io);
            if (peer.handoff.shadow_peer == &owner.watcher) peer.handoff.shadow_peer = null;
            peer.handoff.peer_shadow_detached = true;
            peer.handoff.peer_engine_park_cond.broadcast(io);
            peer.mutex.unlock(io);
        }

        remote.attachShadow(&primary.handoff, rt);
        return owner;
    }

    fn quiescePeerSideLocked(owner: *PeerShadowOwner) void {
        if (!owner.peer_attached) return;
        owner.peer_attached = false;
        owner.peer_host.mutex.lockUncancelable(owner.io);
        owner.peer_host.handoff.peer_shadow_detached = true;
        owner.peer_host.handoff.peer_engine_park_cond.broadcast(owner.io);
        owner.peer_host.wake.signal(owner.io);
        owner.peer_host.mutex.unlock(owner.io);
        if (owner.runtime) |rt| rt.quiescePeer();
        owner.peer_host.mutex.lockUncancelable(owner.io);
        if (owner.peer_host.handoff.shadow_peer == &owner.watcher) {
            owner.peer_host.handoff.shadow_peer = null;
        }
        owner.peer_host.handoff.peer_engine_idle = false;
        owner.peer_host.handoff.peer_engine_park_cond.broadcast(owner.io);
        owner.peer_host.mutex.unlock(owner.io);
    }

    /// Called by the peer host before tearing down its backend/snapshots; safe while primary stays live.
    pub fn detachPeer(owner: *PeerShadowOwner) void {
        owner.detach_mutex.lockUncancelable(owner.io);
        owner.quiescePeerSideLocked();
        owner.refs -= 1;
        const destroy_now = owner.refs == 0;
        const rt = if (destroy_now) blk: {
            const r = owner.runtime;
            owner.runtime = null;
            break :blk r;
        } else null;
        owner.detach_mutex.unlock(owner.io);
        if (rt) |r| {
            r.drain();
            r.deinit();
        }
        if (destroy_now) owner.gpa.destroy(owner);
    }

    /// Called by the primary host after primary.stop(); drains and joins worker before teardown.
    pub fn detachPrimary(owner: *PeerShadowOwner) void {
        owner.detach_mutex.lockUncancelable(owner.io);
        if (owner.primary_attached) {
            owner.primary_attached = false;
            owner.quiescePeerSideLocked();
            if (owner.runtime) |r| {
                if (owner.primary_host.handoff.shadow == r) {
                    remote.detachShadow(&owner.primary_host.handoff);
                }
                owner.runtime = null;
                r.drain();
                r.deinit();
            }
        }
        owner.refs -= 1;
        const destroy_now = owner.refs == 0;
        owner.detach_mutex.unlock(owner.io);
        if (destroy_now) owner.gpa.destroy(owner);
    }

    /// Releases both primary and peer references for callers that own both hosts directly.
    pub fn close(owner: *PeerShadowOwner) void {
        owner.detachPrimary();
        owner.detachPeer();
    }
};
