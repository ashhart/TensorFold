const std = @import("std");
const a = std.testing.allocator;
const env = @import("sys").env;
const names = [_][:0]const u8{
    "TF_DSV41_PREPARED_ONLY",  "TF_DSV41_PREPARED_KEY",    "TF_DSV41_PREPARED",
    "TF_DSV41_PREPARED_WRITE", "TF_DSV41_PREPARED_VERIFY", "TF_LOAD_DIRECT",
};

pub const Scope = struct {
    values: [names.len]?[:0]u8 = @splat(null),

    pub fn init() !Scope {
        // Zig 0.17's debug Io must scan its startup environment before libc unsetenv inserts a null entry.
        _ = std.debug.lockStderr(&.{});
        std.debug.unlockStderr();
        var scope: Scope = .{};
        errdefer for (scope.values) |value| {
            if (value) |raw| a.free(raw);
        };
        for (names, &scope.values) |name, *value| {
            if (@import("sys").getenv(name)) |raw| value.* = try a.dupeSentinel(u8, raw, 0);
        }
        errdefer scope.restore();
        for (names) |name| try unset(name);
        return scope;
    }

    pub fn deinit(scope: *Scope) void {
        scope.restore();
        for (scope.values) |value| if (value) |raw| a.free(raw);
    }

    fn restore(scope: *const Scope) void {
        for (names, scope.values) |name, value| {
            const rc = if (value) |raw| env.setenv(name, raw, 1) else env.unsetenv(name);
            if (rc != 0) @panic("failed to restore prepared test environment");
        }
    }
};

pub fn set(name: [:0]const u8, value: [:0]const u8) !void {
    try std.testing.expectEqual(@as(c_int, 0), env.setenv(name, value, 1));
}

pub fn unset(name: [:0]const u8) !void {
    try std.testing.expectEqual(@as(c_int, 0), env.unsetenv(name));
}
