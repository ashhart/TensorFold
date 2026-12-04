//! Verify-only explanation parity over the shared recording fixture.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const core = @import("core").explain;
const fixture = @import("qwen35_verify_host.zig");

test "TF_EXPLAIN leaves real affine projection dispatch byte-for-byte unchanged" {
    core.resetForTest();
    defer core.resetForTest();
    var d: cuda.Driver = undefined;
    var e = fixture.engine(&d, true);
    for ([_]usize{ 1, 17, 37, 129 }) |rows| {
        core.setEnabledForTest(false);
        try fixture.project(&e, rows, 4096);
        const off_count = fixture.Trace.count;
        const off = fixture.Trace.calls;
        core.resetForTest();
        core.setEnabledForTest(true);
        try fixture.project(&e, rows, 4096);
        try t.expectEqual(off_count, fixture.Trace.count);
        try t.expectEqualDeep(off[0..off_count], fixture.Trace.calls[0..fixture.Trace.count]);
        core.resetForTest();
    }
}

test {
    _ = fixture;
}
