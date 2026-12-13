//! The native disk owner survives invalidation of the cache's borrowed disk pointer.
pub fn attach(comptime Rows: type, h: anytype, store: anytype, options: Rows.Options) !*Rows.Rows {
    const disk = try Rows.attach(h.gpa, store, options);
    h.disk_owner = disk;
    return disk;
}

pub fn close(h: anytype, store: anytype) void {
    store.deinit();
    if (h.disk_owner) |disk| disk.deinit();
    h.disk_owner = null;
}
