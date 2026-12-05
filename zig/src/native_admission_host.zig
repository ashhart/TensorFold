//! The production Metal admission helpers executed without device opens.
test {
    _ = @import("native/spark25_admission.zig");
    _ = @import("native/inkling2_admission.zig");
}
