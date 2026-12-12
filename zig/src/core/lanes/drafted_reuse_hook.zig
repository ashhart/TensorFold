//! Prompt reuse marks held through a drafted target step; `fire` hands the original hook the mark after absorption.
const Stream = @import("stream.zig").Stream;
const Hook = @FieldType(@FieldType(Stream, "reuse"), "hook");
const Step = *const fn (*anyopaque, *Stream, u32) anyerror!bool;

pub const Deferred = struct {
    orig: Hook,
    mark: ?u32 = null,

    /// The target's step with its marks held here; the stream's own hook is back on return or failure.
    pub fn step(d: *Deferred, f: Step, ptr: *anyopaque, stream: *Stream, max_rows: u32) anyerror!bool {
        if (d.orig == null) return f(ptr, stream, max_rows); // nothing held: the target fires its marks itself
        stream.reuse.hook = .{ .ptr = d, .at = at, .interrupted = interrupted };
        defer stream.reuse.hook = d.orig;
        return f(ptr, stream, max_rows);
    }

    /// Every successful return after the step passes through here, so no retained-span return drops a mark.
    pub fn fire(d: *const Deferred, stream: *Stream, done: bool) bool {
        if (d.mark) |mark| if (d.orig) |hook| hook.at(hook.ptr, stream, mark);
        return done;
    }

    fn at(p: *anyopaque, _: *Stream, pos: u32) void {
        const d: *Deferred = @ptrCast(@alignCast(p));
        d.mark = pos;
    }

    fn interrupted(p: *anyopaque, stream: *Stream, pos: u32) void {
        const d: *Deferred = @ptrCast(@alignCast(p));
        const orig = d.orig orelse return;
        stream.reuse.hook = orig;
        (orig.interrupted orelse orig.at)(orig.ptr, stream, pos);
    }
};
