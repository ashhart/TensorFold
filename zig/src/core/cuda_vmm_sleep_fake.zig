//! A host-memory VMM driver for sleep/wake tests: one reservation, handles as byte buffers, planted driver faults.
const std = @import("std");
const vmm = @import("cuda_vmm_sleep.zig");

const Map = struct { va: u64, len: usize, handle: u64 };

pub const Fake = struct {
    gpa: std.mem.Allocator,
    base: u64 = 0x7f00_0000_0000,
    reserved: ?struct { va: u64, len: usize } = null,
    handles: std.AutoHashMapUnmanaged(u64, []u8) = .empty,
    maps: std.ArrayList(Map) = .empty,
    next_handle: u64 = 1,
    reserves: usize = 0,
    frees: usize = 0,
    creates: usize = 0,
    maps_made: usize = 0,
    accesses: usize = 0,
    unmaps: usize = 0,
    releases: usize = 0,
    /// The zero-based create, map, set_access or unmap call that fails (planted driver faults).
    fail_create: ?usize = null,
    fail_map: ?usize = null,
    fail_access: ?usize = null,
    fail_unmap: ?usize = null,
    /// A chunk address whose every unmap fails while set (a persistent driver fault), and the free_va call that fails.
    stuck_unmap: ?u64 = null,
    fail_free: ?usize = null,
    /// The zero-based release call that fails, and a chunk address whose handle's every release fails while set.
    fail_release: ?usize = null,
    stuck_release: ?u64 = null,
    /// The handle last unmapped from `stuck_release`: the one CUDA keeps refusing to release.
    doomed: ?u64 = null,
    /// A device address whose byte the next write covering it stores flipped.
    flip_write: ?u64 = null,
    /// Set by a call CUDA would refuse: a mapped handle released, an overlapping map, a range outside the reservation.
    misuse: bool = false,

    pub fn init(gpa: std.mem.Allocator) Fake {
        return .{ .gpa = gpa };
    }

    pub fn deinit(f: *Fake) void {
        var it = f.handles.valueIterator();
        while (it.next()) |b| f.gpa.free(b.*);
        f.handles.deinit(f.gpa);
        f.maps.deinit(f.gpa);
    }

    pub fn driver(f: *Fake) vmm.Driver {
        return .{ .ctx = f, .vt = &vt };
    }

    /// Physical handles alive: created and not yet released.
    pub fn live(f: *const Fake) usize {
        return f.handles.count();
    }

    const vt: vmm.Driver.VTable = .{
        .reserve = reserve,
        .free_va = freeVa,
        .create = create,
        .release = release,
        .map = map,
        .set_access = setAccess,
        .unmap = unmap,
        .write = write,
        .read = read,
    };

    fn self(ctx: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ctx));
    }

    fn hit(count: *usize, fail: ?usize) bool {
        const n = count.*;
        count.* += 1;
        return fail != null and fail.? == n;
    }

    fn reserve(ctx: *anyopaque, len: usize, alignment: usize) ?u64 {
        const f = self(ctx);
        f.reserves += 1;
        if (f.reserved != null) f.misuse = true;
        const va = std.mem.alignForward(u64, f.base, alignment);
        f.reserved = .{ .va = va, .len = len };
        return va;
    }

    fn freeVa(ctx: *anyopaque, va: u64, len: usize) bool {
        const f = self(ctx);
        if (hit(&f.frees, f.fail_free)) return false;
        const r = f.reserved orelse {
            f.misuse = true;
            return false;
        };
        if (r.va != va or r.len != len or f.maps.items.len != 0) f.misuse = true;
        f.reserved = null;
        return true;
    }

    fn create(ctx: *anyopaque, len: usize) ?u64 {
        const f = self(ctx);
        if (hit(&f.creates, f.fail_create)) return null;
        const bytes = f.gpa.alloc(u8, len) catch return null;
        @memset(bytes, 0xCD);
        const h = f.next_handle;
        f.next_handle += 1;
        f.handles.put(f.gpa, h, bytes) catch {
            f.gpa.free(bytes);
            return null;
        };
        return h;
    }

    fn release(ctx: *anyopaque, handle: u64) bool {
        const f = self(ctx);
        for (f.maps.items) |m| if (m.handle == handle) {
            f.misuse = true;
        };
        if (hit(&f.releases, f.fail_release) or (f.stuck_release != null and f.doomed == handle)) return false;
        const kv = f.handles.fetchRemove(handle) orelse {
            f.misuse = true;
            return false;
        };
        f.gpa.free(kv.value);
        return true;
    }

    fn map(ctx: *anyopaque, va: u64, len: usize, handle: u64) bool {
        const f = self(ctx);
        if (hit(&f.maps_made, f.fail_map)) return false;
        const r = f.reserved orelse return false;
        const bytes = f.handles.get(handle) orelse return false;
        if (bytes.len != len or va < r.va or va + len > r.va + r.len) {
            f.misuse = true;
            return false;
        }
        for (f.maps.items) |m| if (va < m.va + m.len and m.va < va + len) {
            f.misuse = true;
            return false;
        };
        f.maps.append(f.gpa, .{ .va = va, .len = len, .handle = handle }) catch return false;
        return true;
    }

    fn setAccess(ctx: *anyopaque, va: u64, len: usize) bool {
        const f = self(ctx);
        _ = .{ va, len };
        return !hit(&f.accesses, f.fail_access);
    }

    fn unmap(ctx: *anyopaque, va: u64, len: usize) bool {
        const f = self(ctx);
        if (hit(&f.unmaps, f.fail_unmap) or f.stuck_unmap == va) return false;
        for (f.maps.items, 0..) |m, i| if (m.va == va and m.len == len) {
            if (f.stuck_release == va) f.doomed = m.handle;
            _ = f.maps.swapRemove(i);
            return true;
        };
        f.misuse = true;
        return false;
    }

    /// The mapped bytes at `va`, at most `want` of them; null where nothing is mapped.
    fn at(f: *Fake, va: u64, want: usize) ?[]u8 {
        for (f.maps.items) |m| if (va >= m.va and va < m.va + m.len) {
            const bytes = f.handles.get(m.handle).?;
            const off: usize = @intCast(va - m.va);
            return bytes[off..@min(bytes.len, off + want)];
        };
        return null;
    }

    fn write(ctx: *anyopaque, va: u64, src: []const u8) bool {
        const f = self(ctx);
        var done: usize = 0;
        while (done < src.len) {
            const dst = f.at(va + done, src.len - done) orelse return false;
            @memcpy(dst, src[done..][0..dst.len]);
            if (f.flip_write) |flip| if (flip >= va + done and flip < va + done + dst.len) {
                dst[@intCast(flip - va - done)] ^= 0x01;
                f.flip_write = null;
            };
            done += dst.len;
        }
        return true;
    }

    fn read(ctx: *anyopaque, va: u64, out: []u8) bool {
        const f = self(ctx);
        var done: usize = 0;
        while (done < out.len) {
            const src = f.at(va + done, out.len - done) orelse return false;
            @memcpy(out[done..][0..src.len], src);
            done += src.len;
        }
        return true;
    }

    /// The device bytes at `va` as a graph exec reads them; false where any byte is unmapped.
    pub fn peek(f: *Fake, va: u64, out: []u8) bool {
        return read(f, va, out);
    }

    /// A raw device write, as a decode step writes KV.
    pub fn poke(f: *Fake, va: u64, bytes: []const u8) bool {
        return write(f, va, bytes);
    }
};
