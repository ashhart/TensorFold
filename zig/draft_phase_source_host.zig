test "phase exact: Metal replay source adaptation and host table layout" {
    try @import("engine").draft_phase_compile.sourceChecks(@import("std").testing.allocator);
}

test "phase exact: EXL3 DFlash2 stream release keeps the loaded drafter's table for every other stream" {
    try @import("engine").draft_phase_owner.exl3Streams(@import("std").testing.allocator);
}
