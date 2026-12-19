//! Local Ed25519 release attestation and recipe pack-pin integrity verifier with injected clock.
pub const pin_table = @import("pin_table.zig");
pub const attestation = @import("attestation.zig");

pub const manifest_format = pin_table.manifest_format;
pub const PinEntry = pin_table.PinEntry;
pub const PinTable = pin_table.PinTable;
pub const validateRepoId = pin_table.validateRepoId;
pub const validateRevision = pin_table.validateRevision;
pub const validateRelPath = pin_table.validateRelPath;
pub const parseByteSize = pin_table.parseByteSize;
pub const parseHexBytes = pin_table.parseHexBytes;
pub const parseHexDigest = pin_table.parseHexDigest;
pub const formatHexBytes = pin_table.formatHexBytes;
pub const formatHexDigest = pin_table.formatHexDigest;
pub const parseManifest = pin_table.parseManifest;
pub const validatePinTable = pin_table.validate;
pub const canonicalSerialize = pin_table.canonicalSerialize;
pub const computePinDigest = pin_table.computeDigest;

pub const default_domain = attestation.default_domain;
pub const attestation_format = attestation.attestation_format;
pub const ReleaseAttestation = attestation.ReleaseAttestation;
pub const OwnedAttestation = attestation.OwnedAttestation;
pub const TrustedKey = attestation.TrustedKey;
pub const TrustStore = attestation.TrustStore;
pub const VerifyPolicy = attestation.VerifyPolicy;
pub const VerificationReceipt = attestation.VerificationReceipt;
pub const validateKeyId = attestation.validateKeyId;
pub const encodeSigningPayload = attestation.encodeSigningPayload;
pub const buildSigningPayload = attestation.buildSigningPayload;
pub const signReleaseAttestation = attestation.signReleaseAttestation;
pub const serializeAttestation = attestation.serializeAttestation;
pub const parseAttestation = attestation.parseAttestation;
pub const verifyReleaseAttestation = attestation.verifyReleaseAttestation;
pub const verifyPackDirectory = attestation.verifyPackDirectory;

test {
    _ = pin_table;
    _ = attestation;
    _ = @import("pack_integrity_test.zig");
}
