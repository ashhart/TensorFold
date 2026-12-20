//! A DeepSeek-V4.1 rank's place among the ranks, named by serve's --tp, --rank, --master and --master-port.
const tp = @import("tp");

pub const Place = struct {
    world: u32,
    rank: u32,
    master: ?[]const u8 = null,
    port: u16,

    /// The transport's settings at this place; TF_TP_PORT and TF_TP_PLAN_PORT still name their ports (as ERNIE's).
    pub fn config(p: Place) !tp.Config {
        var c = try tp.Config.fromEnvFor(p.world, p.rank);
        if (p.master) |m| c.master = m;
        if (@import("sys").environment.Process.get(.{}, "TF_TP_PORT") == null) {
            if (p.port < 1 or p.port > 65535 - 8) return error.BadSetting;
            c.port = p.port;
            if (@import("sys").environment.Process.get(.{}, "TF_TP_PLAN_PORT") == null) c.link_port = p.port + 7;
        }
        return c;
    }
};
