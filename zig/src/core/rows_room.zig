//! A save's room under --learn-gib: this store's own states by value; other identities only when opted in.
const std = @import("std");
const rows = @import("rows_store.zig");
const dirs = @import("lanes").learned_dirs;
const Rows = rows.Rows;

/// Room for `bytes` more: with `reclaim_others` other identities go first (least recently opened), then own states.
pub fn room(r: *Rows, bytes: u64) bool {
    var bad: ?u64 = null;
    const others = if (r.reclaim_others) r.over.total(dirs.sizeOthers(r.root, r.dir, &bad), &bad) orelse return false else 0;
    r.over = .weigh(others, r.held(), bytes, r.cap);
    var over = (others + r.held() + bytes) -| r.cap;
    if (over == 0) return true;
    if (r.reclaim_others) over = reclaim(r, over) orelse return false;
    while (over > 0) {
        const i = r.victim() orelse return r.over.none();
        const before = r.held();
        r.remove(i);
        over -|= before - r.held();
        r.counts.evicted += 1;
    }
    return true;
}

/// Other identities' directories removed, least recently opened first, until `over` is met; what is still over.
fn reclaim(r: *Rows, over_: u64) ?u64 {
    var over = over_;
    const Old = struct { id: u64, used: u64 };
    var olds: std.ArrayList(Old) = .empty;
    defer olds.deinit(r.gpa);
    var cursor: ?u64 = null;
    while (dirs.next(r.root, r.dir, cursor) catch null) |id| {
        olds.append(r.gpa, .{ .id = id, .used = dirs.used(r.root, id) catch 0 }) catch return null;
        cursor = id;
    }
    std.mem.sort(Old, olds.items, {}, struct {
        fn older(_: void, x: Old, y: Old) bool {
            return x.used < y.used;
        }
    }.older);
    for (olds.items) |o| {
        if (over == 0) break;
        const b = r.over.step(u64, dirs.otherBytes(r.root, r.dir, o.id), o.id) orelse continue;
        rows.write.fence(r);
        r.over.step(void, dirs.removeOther(r.root, r.dir, o.id), o.id) orelse continue;
        over -|= b;
    }
    return over;
}
