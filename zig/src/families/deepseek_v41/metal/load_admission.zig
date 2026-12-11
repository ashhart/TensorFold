//! Metadata admission shared by the served boot and the DSpark loader, before device allocation.
const Config = @import("dsv41").config.Config;

pub fn checkDrafts(c: *const Config, enabled: bool) error{DsparkOnExl3}!void {
    if (enabled and c.mtp_layers > 0 and c.format == .exl3) return error.DsparkOnExl3;
}
