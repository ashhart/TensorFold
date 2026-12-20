//! Paged KV prefix snapshots for Qwen3-VL, carrying KV cache blocks plus accumulated mRoPE position delta.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const Stream = @import("lanes").Stream;
const mdl = @import("cuda_model.zig");

const pages = dense.pages;

pub const Saved = struct {
    at: u32,
    delta: i32,
    buf: cuda.DeviceBuffer,
};

fn stateBytes(m: *const dense.model.Model, at: u32) u64 {
    return @as(u64, at) * m.g.layers * 2 * m.g.kvWidth() * 2;
}

fn blank(m: *const dense.model.Model, at: u32) !*Saved {
    if (at == 0 or at > m.context) return error.NotAtMark;
    const saved = try m.gpa.create(Saved);
    errdefer m.gpa.destroy(saved);
    saved.* = .{ .at = at, .delta = 0, .buf = try cuda.DeviceBuffer.alloc(m.d, stateBytes(m, at)) };
    return saved;
}

pub fn save(m: *const dense.model.Model, stream: cuda.Stream, slot: usize, at: u32, delta: i32) !*Saved {
    const saved = try blank(m, at);
    saved.delta = delta;
    errdefer m.gpa.destroy(saved);
    errdefer saved.buf.free();
    errdefer cuda.completion.drain(m.d, stream, "qwen3_vl prefix save did not drain before freeing buffer");
    try transfer(m, stream, slot, saved, true);
    return saved;
}

pub fn restore(m: *const dense.model.Model, stream: cuda.Stream, slot: usize, saved: *const Saved) !void {
    try transfer(m, stream, slot, saved, false);
}

pub fn drop(m: *const dense.model.Model, stream: cuda.Stream, saved: *Saved) void {
    cuda.completion.drain(m.d, stream, "qwen3_vl prefix copies did not drain before freeing buffer");
    saved.buf.free();
    m.gpa.destroy(saved);
}

fn transfer(m: *const dense.model.Model, stream: cuda.Stream, slot: usize, saved: *const Saved, outward: bool) !void {
    const at = saved.at;
    if (slot >= m.slots or at == 0 or at > m.context or at > m.caps[slot]) return error.NotAtMark;
    const table = m.ids[slot * m.perSlot() ..][0..pages.pagesOf(at)];
    const page_bytes = m.pageBytes();
    for (table, 0..) |id, page| {
        const dev = m.arena + id * page_bytes;
        const kept = saved.buf.ptr + page * page_bytes;
        const src, const dst = if (outward) .{ dev, kept } else .{ kept, dev };
        const rows = @min(pages.page_rows, at - page * pages.page_rows);
        if (rows == pages.page_rows) {
            try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst, src, page_bytes, stream.handle), "cuMemcpyDtoDAsync");
        } else {
            const row = m.g.kvWidth() * 2;
            const full = pages.page_rows * row;
            const partial = rows * row;
            const cp: cuda.abi.Memcpy2D = .{
                .src = src,
                .dst = dst,
                .src_pitch = if (outward) full else partial,
                .dst_pitch = if (outward) partial else full,
                .width = partial,
                .height = 2 * m.g.layers,
            };
            try m.d.check(m.d.api.cuMemcpy2DAsync_v2(&cp, stream.handle), "cuMemcpy2DAsync");
        }
    }
}

/// Native prompt-cache snapshot callbacks for host store integration.
pub fn Hooks(comptime D: type) type {
    return struct {
        pub const View = struct {
            pub const Target = D;
            pub const State = Saved;
            pub const probe_seed: u64 = 0x5133564c;
            pub const one_rank = true;

            pub fn parts(t: *const D, at: u32, out: anytype, a: std.mem.Allocator) !void {
                try out.append(a, .{ .bytes = stateBytes(&t.m.base, at) });
            }

            pub fn buffers(st: *const State) [2]?cuda.DeviceBuffer {
                return .{ st.buf, null };
            }

            pub const blank = blankState;
            pub const save = saveForLane;
            pub const drop = dropState;

            pub fn drafts(_: *const D) bool {
                return false;
            }

            pub fn context(t: *const D) usize {
                return t.m.base.context;
            }

            pub fn stream(t: *const D) cuda.Stream {
                return t.e.s;
            }

            pub fn facts(t: *const D) [5]u64 {
                return .{ 1, t.m.base.g.layers, t.m.base.g.kvWidth(), pages.page_rows, t.m.base.context };
            }
        };

        fn target(ptr: *anyopaque) *D {
            return @ptrCast(@alignCast(ptr));
        }

        fn blankState(t: *D, at: u32) !*Saved {
            return blank(&t.m.base, at);
        }

        fn saveForLane(t: *D, s: *const Stream, at: u32) !*Saved {
            const l = t.lanes.getPtr(s) orelse return error.UnknownStream;
            if ((l.fill orelse l.len) != at) return error.NotAtMark;
            return save(&t.m.base, t.e.s, l.slot, at, l.delta);
        }

        fn dropState(t: *D, state: *Saved) void {
            drop(&t.m.base, t.e.s, state);
        }

        pub fn bytes(ptr: *anyopaque, at: u32) u64 {
            return stateBytes(&target(ptr).m.base, at);
        }

        pub fn saveOpaque(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            return @ptrCast(try saveForLane(target(ptr), s, at));
        }

        pub fn restoreOpaque(ptr: *anyopaque, owner: ?*anyopaque, raw: *anyopaque) anyerror!void {
            const t = target(ptr);
            const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
            const l = t.lanes.getPtr(s) orelse return error.UnknownStream;
            const state: *const Saved = @ptrCast(@alignCast(raw));
            try restore(&t.m.base, t.e.s, l.slot, state);
            l.len = state.at;
            l.delta = state.delta;
        }

        pub fn dropOpaque(ptr: *anyopaque, raw: *anyopaque) void {
            dropState(target(ptr), @ptrCast(@alignCast(raw)));
        }
    };
}
