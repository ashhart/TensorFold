//! Measured resource audits and optional bringup exports have distinct input sets.
pub const Scope = enum { measured, bringup };
pub const measured = [_][]const u8{ "gfx1030", "gfx1100", "gfx1151", "gfx1201" };
pub const bringup = measured ++ [_][]const u8{"gfx942"};

pub fn arches(scope: Scope) []const []const u8 {
    return switch (scope) {
        .measured => &measured,
        .bringup => &bringup,
    };
}
