//! Root of the async video host tests: the store, its routes and the real auth chain.
test {
    _ = @import("video_jobs_test.zig");
    if (comptime @import("builtin").os.tag != .windows) {
        _ = @import("videos_generations_test.zig");
        _ = @import("videos_auth_test.zig");
    }
}
