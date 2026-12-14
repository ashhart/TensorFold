const std = @import("std");

pub fn verifySharedFlag(gpa: std.mem.Allocator, h: anytype, model: anytype, raw: ?[]const u8, problem: *[]const u8) ?bool {
    return @import("sys").environment.value(bool, "TF_STEP5_VERIFY_SHARED", raw, false) catch {
        problem.* = "TF_STEP5_VERIFY_SHARED is not 0 or 1: set exactly 0 or 1, or unset it for the existing per-window forwards";
        model.deinit();
        gpa.destroy(h); // a normal-null refusal does not run open's errdefer
        return null;
    };
}

test "step5 host: verify malformed refusal balances model and Host allocations" {
    const Owned = struct {
        const Host = struct { byte: u8 };
        const Model = struct {
            closed: *bool,
            fn deinit(m: *@This()) void {
                m.closed.* = true;
                std.testing.allocator.destroy(m);
            }
        };
    };
    var closed = false;
    const h = try std.testing.allocator.create(Owned.Host);
    const model = try std.testing.allocator.create(Owned.Model);
    model.* = .{ .closed = &closed };
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(?bool, null), verifySharedFlag(std.testing.allocator, h, model, "2", &problem));
    try std.testing.expect(closed);
    try std.testing.expectEqualStrings("TF_STEP5_VERIFY_SHARED is not 0 or 1: set exactly 0 or 1, or unset it for the existing per-window forwards", problem);
}
