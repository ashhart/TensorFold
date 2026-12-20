//! Code-generate the actual native Metal allocation and residency lifecycle without SDK links or a device.
const engine = @import("tensorfold");
const Metal = engine.nemotron.backend.Metal;

export fn metalIdleRelease(b: *Metal, slots: bool) bool {
    b.reclaimIdle(slots) catch return false;
    return true;
}
export fn metalIdleRestore(b: *Metal) bool {
    b.restoreIdle() catch return false;
    return true;
}
export fn metalIdleClose(b: *Metal) void {
    b.deinit();
}
