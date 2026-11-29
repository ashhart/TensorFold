//! Cortheon host checks through the scripted server and fake web.
test {
    _ = @import("cortheon/cortheon.zig");
    _ = @import("cortheon/cortheon_test.zig");
    _ = @import("cortheon/gate_test.zig");
    _ = @import("cortheon/gate_http_test.zig");
}
