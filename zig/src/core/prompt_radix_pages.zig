//! Adapt an owner's page holds to the radix store's page interface.
const Pages = @import("prompt_radix_tree.zig").Pages;

/// An owner's pages as the store holds them: `T` has retain, release, holders, available and maybe hold (kv_pool.Pool).
pub fn pagesOf(comptime T: type, owner: *T, bytes: u64) Pages {
    const V = struct {
        fn of(p: *anyopaque) *T {
            return @ptrCast(@alignCast(p));
        }
        fn retain(p: *anyopaque, id: u32) void {
            of(p).retain(id);
        }
        fn release(p: *anyopaque, id: u32) void {
            of(p).release(id);
        }
        fn holders(p: *anyopaque, id: u32) u32 {
            return of(p).holders(id);
        }
        fn available(p: *anyopaque) usize {
            return of(p).available();
        }
        fn hold(p: *anyopaque, out: []u32) bool {
            return of(p).hold(out);
        }
    };
    const has_hold = @hasDecl(T, "hold");
    return .{ .ptr = owner, .bytes = bytes, .vtable = &.{ .retain = V.retain, .release = V.release, .holders = V.holders, .available = V.available, .hold = if (has_hold) V.hold else null } };
}
