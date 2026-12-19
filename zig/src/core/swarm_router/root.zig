pub const peer = @import("peer.zig");
pub const audit_header = @import("audit_header.zig");
pub const router = @import("router.zig");

pub const Backend = peer.Backend;
pub const Digest = peer.Digest;
pub const Peer = peer.Peer;
pub const PeerRegistry = peer.PeerRegistry;
pub const RegistryOptions = peer.RegistryOptions;
pub const RegistryError = peer.RegistryError;
pub const zero_digest = peer.zero_digest;
pub const max_kv_hit_ratio_bps = peer.max_kv_hit_ratio_bps;
pub const isSealedDigest = peer.isSealedDigest;
pub const validatePeerId = peer.validatePeerId;

pub const Header = audit_header.Header;
pub const AuditDirectives = audit_header.AuditDirectives;
pub const ParseError = audit_header.ParseError;
pub const bypass_cache_header = audit_header.bypass_cache_header;
pub const require_seal_header = audit_header.require_seal_header;
pub const parseBypassCache = audit_header.parseBypassCache;
pub const parseRequireSeal = audit_header.parseRequireSeal;
pub const parseOptionalRequireSeal = audit_header.parseOptionalRequireSeal;
pub const parseHeaders = audit_header.parseHeaders;
pub const formatSealHeader = audit_header.formatSealHeader;

pub const RoutingPolicy = router.RoutingPolicy;
pub const RouteRequest = router.RouteRequest;
pub const RouteDecision = router.RouteDecision;
pub const Lease = router.Lease;
pub const RouteError = router.RouteError;
pub const AcquireError = router.AcquireError;
pub const HeaderAcquireError = router.HeaderAcquireError;
pub const ReleaseError = router.ReleaseError;
pub const SwarmRouter = router.SwarmRouter;
pub const computeServingScore = router.computeServingScore;

test {
    _ = @import("swarm_router_test.zig");
}
