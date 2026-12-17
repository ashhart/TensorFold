//! The production Metal engine and Qwen4 facade must share the same metadata types.
const engine = @import("tensorfold");
const family = @import("family_core");

export fn metadataOwner(diag: *engine.draft_metadata.Diagnostic) usize {
    const forwarded: *family.draft_metadata.Diagnostic = diag;
    return @sizeOf(@TypeOf(forwarded.*));
}
