//! Idle Metal keepalive state for Muse Glimmer 1.5 (residency set + tiny shared blit buffer).
const mtl = @import("metal");
const api = @import("engine_api");

/// Holds the shared blit buffer and residency set reference ticked while Muse Glimmer is idle.
pub const Keepalive = struct {
    scratch: ?mtl.Buffer = null,
    sets: [1]mtl.ResidencySet = undefined,
    target: ?mtl.keepalive.Target = null,

    pub fn arm(k: *Keepalive, dev: mtl.Device, queue: mtl.Queue, res: ?mtl.ResidencySet, host: *api.LaneHost) !void {
        k.scratch = dev.buffer(64, mtl.ResourceOptions.shared) catch null;
        if (res) |r| {
            if (k.scratch) |b| {
                r.add(b);
                r.commit();
            }
            k.sets[0] = r;
        }
        k.target = .{ .queue = queue, .sets = k.sets[0..@intFromBool(res != null)], .scratch = k.scratch };
        host.keepalive_target = .{ .ctx = &k.target.?, .tick = mtl.keepalive.Target.tick };
        k.target.?.drain() catch |err| {
            k.target = null;
            k.disarm(res, host);
            return err;
        };
    }

    pub fn disarm(k: *Keepalive, res: ?mtl.ResidencySet, host: ?*api.LaneHost) void {
        if (host) |lh| lh.keepalive_target = null;
        if (k.target) |*w| {
            w.drain() catch {};
            k.target = null;
        }
        if (k.scratch) |b| {
            if (res) |r| {
                r.remove(b);
                r.commit();
            }
            b.deinit();
            k.scratch = null;
        }
    }
};
