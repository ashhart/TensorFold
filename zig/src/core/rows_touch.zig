//! Durable-point lookup and metadata-only touch, kept separate from the write queue.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const chain = @import("rows_chain.zig");
const store = @import("rows_store.zig");
const Rows = store.Rows;

/// The exact durable state a kept entry already names, touching it and returning its name.
pub fn durableName(r: *Rows, e: *pc.Entry, starts: []const u32) ?chain.Name {
    const own = store.startsBelow(r, r.gpa, starts, e.at) catch return null;
    defer r.gpa.free(own);
    const name = chain.state(r.keying, e.tokens, e.decode_spans, own, e.at);
    if (r.find(name)) |i| {
        r.touch(i);
        return name;
    }
    return null;
}

pub const Touch = enum { found, missing, pending };

/// Touch a durable state by its internal point name without restoring rows or invoking a family operator.
pub fn touchPoint(r: *Rows, name: chain.Name) Touch {
    if (r.find(name)) |i| {
        r.touch(i);
        return .found;
    }
    return if (pendingPoint(r, name)) .pending else .missing;
}

fn pendingPoint(r: *const Rows, name: chain.Name) bool {
    if (r.stopped) return false;
    if (r.worker) |w| if (w.names(name)) return true;
    if (r.sliced.active) |act| if (std.mem.eql(u8, &act.job.name, &name)) return true;
    if (r.job) |j| if (std.mem.eql(u8, &j.name, &name)) return true;
    for (r.queue.items) |q| if (std.mem.eql(u8, &q.name, &name)) return r.spill != .evicted or r.flush_clock != null;
    return false;
}
