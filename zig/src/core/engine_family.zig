/// A native family's model type, weight formats and explicit raw-text capability.
pub const Family = struct {
    model_type: []const u8,
    formats: []const []const u8,
    raw_text: bool = true,
    /// Formats it serves only for decisions (a readout head beside the checkpoint), not for chat.
    decision_formats: []const []const u8 = &.{},
};
