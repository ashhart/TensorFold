pub const probe = @import("probe.zig");
pub const telemetry = @import("telemetry.zig");
pub const ProbeSpec = probe.ProbeSpec;
pub const Probe = probe.Probe;
pub const OptionalProbe = probe.OptionalProbe;
pub const Mode = probe.Mode;
pub const Readout = probe.Readout;
pub const validate = probe.validate;
pub const contentDigest = probe.contentDigest;
pub const observe = probe.observe;
pub const Ring = telemetry.Ring;
pub const Record = telemetry.Record;

test {
    _ = @import("weight_readout_test.zig");
}
