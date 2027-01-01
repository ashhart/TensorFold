//! Backend-neutral budget remainder shared by bounded expert caches.
const std = @import("std");
const cfg = @import("config.zig");

/// What `o.budget` leaves for any bounded expert cache beside everything else, less a 160 MiB margin.
pub fn budgetSlack(c: *const cfg.Config, kind: @import("native_admission.zig").Backend, base_bytes: u64, o: @import("native_admission.zig").Options, emb: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    var probe_opts = o;
    probe_opts.budget = std.math.maxInt(u64);
    probe_opts.embedding = emb;
    const base_plan = try @import("native_admission.zig").Plan.make(c, kind, base_bytes, probe_opts, p);
    const non_expert = base_plan.device + (if (o.shared_pool) emb.pinned else 0);
    return o.budget -| non_expert -| (160 * 1024 * 1024);
}
