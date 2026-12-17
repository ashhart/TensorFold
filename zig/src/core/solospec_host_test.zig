//! Host test root anchored at core/ so solospec submodules resolve sibling core files.
test {
    _ = @import("solospec/root.zig");
}
