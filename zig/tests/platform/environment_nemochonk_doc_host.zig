//! Repo-root docs coverage for NemoChonk registry rows (run only with setCwd(.)).
const std = @import("std");
const nc = @import("environment_nemochonk");
const t = std.testing;

test "docs/environment.md lists every NemoChonk registry flag" {
    const doc = try std.Io.Dir.cwd().readFileAlloc(t.io, "docs/environment.md", t.allocator, .limited(8 * 1024 * 1024));
    defer t.allocator.free(doc);
    for (nc.rules) |r| try t.expect(std.mem.indexOf(u8, doc, r.name) != null);
}
