//! A DeepSeek-V4.1 rank's place among the ranks, named by serve's --tp, --rank, --master and --master-port.
const std = @import("std");
const api = @import("engine_api");
const tp = @import("tp");

pub const Place = struct {
    world: u32,
    rank: u32,
    master: ?[]const u8 = null,
    port: u16,
    encrypt_link: bool = false,

    /// The place serve's flags name (--tp, --rank or --confidential, one rank); null: the TF_TP_* settings as before.
    pub fn of(o: api.Open) ?Place {
        if (!o.given.tp and !o.given.rank and !o.confidential and !o.encrypt_link) return null; // the transport's own default is two ranks
        return .{ .world = o.tp, .rank = o.rank, .master = if (o.master.len > 0) o.master else null, .port = o.master_port, .encrypt_link = o.encrypt_link };
    }

    /// --master without --tp or --rank: the TF_TP_* place would drop it, so it is refused by name.
    pub fn refusal(o: api.Open) ?[]const u8 {
        return if (o.master.len > 0 and of(o) == null) "--master names rank 0 with --tp and --rank; without them TF_TP_MASTER does" else null;
    }

    /// The transport's settings at this place; TF_TP_PORT and TF_TP_PLAN_PORT still name their ports (as ERNIE's).
    pub fn config(p: Place) !tp.Config {
        var c = try tp.Config.fromEnvFor(p.world, p.rank);
        if (p.master) |m| c.master = m;
        c.encrypt_link = p.encrypt_link;
        if (@import("sys").environment.Process.get(.{}, "TF_TP_PORT") == null) {
            if (p.port < 1 or p.port > 65535 - 8) return error.BadSetting;
            c.port = p.port;
            if (@import("sys").environment.Process.get(.{}, "TF_TP_PLAN_PORT") == null) c.link_port = p.port + 7;
        }
        return c;
    }
};

/// TF_TP_KERNEL_IMAGE's RoCE kernels; unset: none, or under --encrypt-link the built-in ones (no TF_* there).
pub fn kernelImage(a: std.mem.Allocator, io: std.Io, encrypt_link: bool, staged: bool) ![]const u8 {
    // their own links are not sealed
    if (encrypt_link and staged) return error.EncryptLinkPipelineStage;
    if (@import("sys").environment.Process.get(.{}, "TF_TP_KERNEL_IMAGE")) |p|
        return std.Io.Dir.cwd().readFileAllocOptions(io, p, a, .limited(1 << 26), .@"16", null);
    return if (encrypt_link) @import("tp_kernel").mailbox else &.{};
}

test "DeepSeek rank place: serve's rank flags name it, and without them the TF_TP_* settings do" {
    const env = @import("sys").environment.Process{};
    if (env.get("TF_TP_PORT") != null or env.get("TF_TP_PLAN_PORT") != null) return error.SkipZigTest; // they name the ports
    try std.testing.expectEqual(@as(?Place, null), Place.of(.{ .dir = "d", .model_type = "deepseek_v41" }));
    const p = Place.of(.{ .dir = "d", .model_type = "deepseek_v41", .tp = 2, .rank = 1, .given = .{ .tp = true, .rank = true }, .master = "10.0.0.1", .master_port = 29600 }).?;
    try std.testing.expectEqual(@as(u32, 2), p.world);
    try std.testing.expectEqual(@as(u32, 1), p.rank);
    try std.testing.expectEqualStrings("10.0.0.1", p.master.?);
    const c = try p.config();
    try std.testing.expectEqual(@as(u32, 2), c.world);
    try std.testing.expectEqual(@as(u32, 1), c.rank);
    try std.testing.expectEqualStrings("10.0.0.1", c.master);
    try std.testing.expectEqual(@as(u16, 29600), c.port);
    try std.testing.expectEqual(@as(u16, 29607), c.link_port);
    // --tp alone serves one rank at rank 0, and no master keeps the transport's own
    const one = Place.of(.{ .dir = "d", .model_type = "deepseek_v41", .given = .{ .tp = true } }).?;
    try std.testing.expectEqual(@as(u32, 1), (try one.config()).world);
    try std.testing.expectEqual(@as(?[]const u8, null), one.master);
    // --confidential admits one rank, so with neither flag it opens one, not the transport's default of two
    const confidential = Place.of(.{ .dir = "d", .model_type = "deepseek_v41", .confidential = true }).?;
    try std.testing.expectEqual(@as(u32, 1), (try confidential.config()).world);
    try std.testing.expectEqual(@as(u32, 0), (try confidential.config()).rank);
    // --encrypt-link reaches the transport, and alone places one rank, which the transport then refuses
    const sealed = Place.of(.{ .dir = "d", .model_type = "deepseek_v41", .encrypt_link = true }).?;
    try std.testing.expect((try sealed.config()).encrypt_link);
    try std.testing.expectEqual(@as(u32, 1), (try sealed.config()).world);
    // a rank outside the world is refused by the transport's own check
    try std.testing.expectError(error.BadSetting, (Place{ .world = 1, .rank = 1, .port = 29551 }).config());
    // --master alone would be dropped for the TF_TP_* place: refused by name, and taken with --tp
    try std.testing.expect(std.mem.indexOf(u8, Place.refusal(.{ .dir = "d", .model_type = "deepseek_v41", .master = "10.0.0.1" }).?, "--master") != null);
    try std.testing.expectEqual(@as(?[]const u8, null), Place.refusal(.{ .dir = "d", .model_type = "deepseek_v41", .master = "10.0.0.1", .given = .{ .tp = true } }));
}
