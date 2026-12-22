// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.24;

import {IERC20Minimal, SafeERC20Minimal} from "./IERC20Minimal.sol";

/// @title ForgeEscrow
/// @notice Isolated per-job USDC (6-decimal integer base units) escrow with multi-verifier EIP-712
///         quorum verification, permissionless worker self-claim, pause symmetry, and optional
///         slashable Byzantine worker stakes.
contract ForgeEscrow {
    using SafeERC20Minimal for IERC20Minimal;

    uint64 public constant CLAIM_GRACE_PERIOD = 24 hours;
    uint256 public constant MAX_VERIFIERS = 32;

    // Upper bound for canonical low-s secp256k1 signatures (secp256k1.n / 2).
    uint256 internal constant SECP256K1N_HALF =
        0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0;

    string public constant EIP712_NAME = "AntseedForgeEscrow";
    string public constant EIP712_VERSION = "1";

    bytes32 public constant EIP712_DOMAIN_TYPEHASH =
        keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)");
    bytes32 public constant VERIFY_SLOT_TYPEHASH = keccak256(
        "VerifySlot(bytes32 jobId,bytes32 slotHash,bytes32 artifactHash,address payoutRecipient,uint256 amountUsdc,uint64 expiry)"
    );
    bytes32 public constant SLASH_WORKER_TYPEHASH = keccak256(
        "SlashWorker(bytes32 jobId,bytes32 workerKeyHash,bytes32 evidenceHash,uint64 expiry)"
    );

    bytes32 internal constant _NAME_HASH = keccak256(bytes(EIP712_NAME));
    bytes32 internal constant _VERSION_HASH = keccak256(bytes(EIP712_VERSION));

    uint256 private constant _NOT_ENTERED = 1;
    uint256 private constant _ENTERED = 2;

    IERC20Minimal public immutable usdc;
    address public immutable slashSink;
    uint256 internal immutable _CACHED_CHAIN_ID;
    bytes32 internal immutable _CACHED_DOMAIN_SEPARATOR;

    address public owner;
    address public pendingOwner;
    bool public newJobsPaused;
    uint256 public totalEscrowedUsdc;
    uint256 public totalStakedUsdc;
    uint256 private _reentrancyStatus;

    struct CreateJobParams {
        bytes32 jobSpecHash;
        bytes32 salt;
        uint256 totalBudget;
        uint256 maxPayoutPerSlot;
        uint256 minWorkerStake;
        uint64 deadline;
        uint8 quorumM;
        address[] verifiers;
    }

    struct Job {
        address sponsor;
        uint64 deadline;
        uint8 quorumM;
        uint8 verifierCount;
        bool exists;
        uint256 totalBudget;
        uint256 slashedBudget;
        uint256 paidBudget;
        uint256 reclaimedBudget;
        uint256 remainingBudget;
        uint256 maxPayoutPerSlot;
        uint256 minWorkerStake;
        bytes32 jobSpecHash;
    }

    struct VerifySlotReceipt {
        bytes32 jobId;
        bytes32 slotHash;
        bytes32 artifactHash;
        address payoutRecipient;
        uint256 amountUsdc;
        uint64 expiry;
    }

    struct SlashWorkerReceipt {
        bytes32 jobId;
        bytes32 workerKeyHash;
        bytes32 evidenceHash;
        uint64 expiry;
    }

    struct WorkerStake {
        address staker;
        uint256 amount;
        bool slashed;
        bool withdrawn;
    }

    mapping(bytes32 jobId => Job) private _jobs;
    mapping(bytes32 jobId => mapping(address verifier => bool)) public isJobVerifier;
    mapping(bytes32 jobId => mapping(bytes32 slotHash => bool)) public claimedSlots;
    mapping(bytes32 jobId => mapping(bytes32 workerKeyHash => WorkerStake)) private _workerStakes;
    mapping(bytes32 jobId => mapping(bytes32 workerKeyHash => mapping(bytes32 evidenceHash => bool))) public
        processedSlashes;

    error ZeroAddress();
    error InvalidToken();
    error InvalidSlashSink();
    error OnlyOwner();
    error OnlyPendingOwner();
    error OnlySponsor();
    error OnlyStaker();
    error Reentrancy();
    error NewJobsPaused();
    error InvalidJobSpecHash();
    error JobAlreadyExists();
    error JobNotFound();
    error JobExpired();
    error ZeroBudget();
    error InvalidMaxPayout();
    error InvalidDeadline();
    error InvalidVerifierSet();
    error InvalidQuorum();
    error DuplicateVerifier();
    error SponsorCannotBeVerifier();
    error InvalidSlotHash();
    error InvalidArtifactHash();
    error InvalidRecipient();
    error ZeroPayout();
    error PayoutExceedsMax();
    error InsufficientJobBudget();
    error ReceiptExpired();
    error SlotAlreadyClaimed();
    error InsufficientSignatures();
    error TooManySignatures();
    error InvalidSignatureLength();
    error InvalidSignatureS();
    error InvalidSignatureV();
    error InvalidSignature();
    error InvalidSignatureOrder();
    error UnauthorizedVerifier();
    error GracePeriodNotElapsed();
    error NothingToReclaim();
    error StakeNotRequired();
    error InvalidWorkerKeyHash();
    error InvalidEvidenceHash();
    error AlreadyStaked();
    error StakeNotFound();
    error StakeAlreadySlashed();
    error StakeAlreadyWithdrawn();
    error SlashAlreadyProcessed();

    event OwnershipTransferStarted(address indexed previousOwner, address indexed newOwner);
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);
    event NewJobsPausedUpdated(bool paused);
    event JobCreated(
        bytes32 indexed jobId,
        address indexed sponsor,
        bytes32 indexed jobSpecHash,
        uint256 totalBudget,
        uint256 maxPayoutPerSlot,
        uint256 minWorkerStake,
        uint64 deadline,
        uint8 quorumM,
        uint8 verifierCount
    );
    event SlotPayoutClaimed(
        bytes32 indexed jobId,
        bytes32 indexed slotHash,
        bytes32 indexed artifactHash,
        address payoutRecipient,
        uint256 amountUsdc,
        address caller
    );
    event BudgetReclaimed(bytes32 indexed jobId, address indexed sponsor, uint256 amountUsdc);
    event WorkerStaked(
        bytes32 indexed jobId,
        bytes32 indexed workerKeyHash,
        address indexed staker,
        uint256 amountUsdc
    );
    event WorkerUnstaked(
        bytes32 indexed jobId,
        bytes32 indexed workerKeyHash,
        address indexed staker,
        uint256 amountUsdc
    );
    event WorkerSlashed(
        bytes32 indexed jobId,
        bytes32 indexed workerKeyHash,
        bytes32 indexed evidenceHash,
        uint256 slashedAmountUsdc,
        address caller
    );

    modifier onlyOwner() {
        if (msg.sender != owner) revert OnlyOwner();
        _;
    }

    modifier nonReentrant() {
        if (_reentrancyStatus == _ENTERED) revert Reentrancy();
        _reentrancyStatus = _ENTERED;
        _;
        _reentrancyStatus = _NOT_ENTERED;
    }

    constructor(address usdc_, address owner_, address slashSink_) {
        if (usdc_ == address(0) || owner_ == address(0) || slashSink_ == address(0)) {
            revert ZeroAddress();
        }
        if (usdc_.code.length == 0) revert InvalidToken();
        if (slashSink_ == address(this) || slashSink_ == usdc_) revert InvalidSlashSink();

        usdc = IERC20Minimal(usdc_);
        slashSink = slashSink_;
        owner = owner_;
        _reentrancyStatus = _NOT_ENTERED;

        _CACHED_CHAIN_ID = block.chainid;
        _CACHED_DOMAIN_SEPARATOR = _computeDomainSeparator(block.chainid);

        emit OwnershipTransferred(address(0), owner_);
    }

    function computeJobId(address sponsor, bytes32 jobSpecHash, bytes32 salt)
        public
        pure
        returns (bytes32)
    {
        return keccak256(abi.encode(sponsor, jobSpecHash, salt));
    }

    function DOMAIN_SEPARATOR() public view returns (bytes32) {
        if (block.chainid == _CACHED_CHAIN_ID) {
            return _CACHED_DOMAIN_SEPARATOR;
        }
        return _computeDomainSeparator(block.chainid);
    }

    function hashVerifySlot(VerifySlotReceipt calldata receipt) public pure returns (bytes32) {
        return keccak256(
            abi.encode(
                VERIFY_SLOT_TYPEHASH,
                receipt.jobId,
                receipt.slotHash,
                receipt.artifactHash,
                receipt.payoutRecipient,
                receipt.amountUsdc,
                receipt.expiry
            )
        );
    }

    function hashSlashWorker(SlashWorkerReceipt calldata receipt) public pure returns (bytes32) {
        return keccak256(
            abi.encode(
                SLASH_WORKER_TYPEHASH,
                receipt.jobId,
                receipt.workerKeyHash,
                receipt.evidenceHash,
                receipt.expiry
            )
        );
    }

    function digestVerifySlot(VerifySlotReceipt calldata receipt) external view returns (bytes32) {
        return _hashTypedData(hashVerifySlot(receipt));
    }

    function digestSlashWorker(SlashWorkerReceipt calldata receipt) external view returns (bytes32) {
        return _hashTypedData(hashSlashWorker(receipt));
    }

    function getJob(bytes32 jobId) external view returns (Job memory) {
        return _jobs[jobId];
    }

    function getWorkerStake(bytes32 jobId, bytes32 workerKeyHash)
        external
        view
        returns (WorkerStake memory)
    {
        return _workerStakes[jobId][workerKeyHash];
    }

    function reclaimUnlockTime(bytes32 jobId) external view returns (uint64) {
        Job storage job = _jobs[jobId];
        if (!job.exists) revert JobNotFound();
        return job.deadline + CLAIM_GRACE_PERIOD;
    }

    /// @notice Pauses or unpauses new job creation ONLY; payouts, unstaking, and post-grace
    ///         reclaims remain permanently open.
    function setNewJobsPaused(bool paused) external onlyOwner {
        newJobsPaused = paused;
        emit NewJobsPausedUpdated(paused);
    }

    function transferOwnership(address newOwner) external onlyOwner {
        if (newOwner == address(0)) revert ZeroAddress();
        pendingOwner = newOwner;
        emit OwnershipTransferStarted(owner, newOwner);
    }

    function acceptOwnership() external {
        if (msg.sender != pendingOwner) revert OnlyPendingOwner();
        address previousOwner = owner;
        owner = msg.sender;
        pendingOwner = address(0);
        emit OwnershipTransferred(previousOwner, owner);
    }

    /// @notice Funds a new isolated escrow job in integer 6-decimal USDC base units.
    function createJob(CreateJobParams calldata params) external nonReentrant returns (bytes32 jobId) {
        if (newJobsPaused) revert NewJobsPaused();
        if (msg.sender == slashSink) revert InvalidSlashSink();
        if (params.jobSpecHash == bytes32(0)) revert InvalidJobSpecHash();
        jobId = computeJobId(msg.sender, params.jobSpecHash, params.salt);
        if (_jobs[jobId].exists) revert JobAlreadyExists();
        if (params.totalBudget == 0) revert ZeroBudget();
        if (params.maxPayoutPerSlot == 0 || params.totalBudget < params.maxPayoutPerSlot) {
            revert InvalidMaxPayout();
        }
        if (
            params.deadline == 0 || params.deadline <= block.timestamp
                || params.deadline > type(uint64).max - CLAIM_GRACE_PERIOD
        ) {
            revert InvalidDeadline();
        }

        uint256 verifierLen = params.verifiers.length;
        if (verifierLen == 0 || verifierLen > MAX_VERIFIERS) revert InvalidVerifierSet();
        if (params.quorumM == 0 || params.quorumM > verifierLen) revert InvalidQuorum();

        // Safe cast: verifierLen is bounded by MAX_VERIFIERS (32).
        // forge-lint: disable-next-line(unsafe-typecast)
        uint8 verifierCount = uint8(verifierLen);

        for (uint256 i = 0; i < verifierLen;) {
            address verifier = params.verifiers[i];
            if (verifier == address(0)) revert ZeroAddress();
            if (verifier == msg.sender) revert SponsorCannotBeVerifier();
            if (verifier == slashSink) revert InvalidSlashSink();
            if (isJobVerifier[jobId][verifier]) revert DuplicateVerifier();
            isJobVerifier[jobId][verifier] = true;
            unchecked {
                ++i;
            }
        }

        _jobs[jobId] = Job({
            sponsor: msg.sender,
            deadline: params.deadline,
            quorumM: params.quorumM,
            verifierCount: verifierCount,
            exists: true,
            totalBudget: params.totalBudget,
            slashedBudget: 0,
            paidBudget: 0,
            reclaimedBudget: 0,
            remainingBudget: params.totalBudget,
            maxPayoutPerSlot: params.maxPayoutPerSlot,
            minWorkerStake: params.minWorkerStake,
            jobSpecHash: params.jobSpecHash
        });
        totalEscrowedUsdc += params.totalBudget;

        emit JobCreated(
            jobId,
            msg.sender,
            params.jobSpecHash,
            params.totalBudget,
            params.maxPayoutPerSlot,
            params.minWorkerStake,
            params.deadline,
            params.quorumM,
            verifierCount
        );

        usdc.safeTransferFromExact(msg.sender, address(this), params.totalBudget);
    }

    /// @notice Permissionless worker self-claim escape hatch using quorum-signed EIP-712 receipts.
    function claimSlotPayout(VerifySlotReceipt calldata receipt, bytes[] calldata signatures)
        external
        nonReentrant
    {
        Job storage job = _jobs[receipt.jobId];
        if (!job.exists) revert JobNotFound();
        if (receipt.slotHash == bytes32(0)) revert InvalidSlotHash();
        if (receipt.artifactHash == bytes32(0)) revert InvalidArtifactHash();
        if (receipt.payoutRecipient == address(0)) revert ZeroAddress();
        if (receipt.payoutRecipient == address(this)) revert InvalidRecipient();
        if (receipt.amountUsdc == 0) revert ZeroPayout();
        if (receipt.amountUsdc > job.maxPayoutPerSlot) revert PayoutExceedsMax();
        if (receipt.amountUsdc > job.remainingBudget) revert InsufficientJobBudget();
        if (receipt.expiry == 0 || block.timestamp > receipt.expiry) revert ReceiptExpired();
        if (claimedSlots[receipt.jobId][receipt.slotHash]) revert SlotAlreadyClaimed();

        bytes32 digest = _hashTypedData(hashVerifySlot(receipt));
        _verifyQuorum(receipt.jobId, job.quorumM, job.verifierCount, digest, signatures);

        claimedSlots[receipt.jobId][receipt.slotHash] = true;
        job.remainingBudget -= receipt.amountUsdc;
        job.paidBudget += receipt.amountUsdc;
        totalEscrowedUsdc -= receipt.amountUsdc;

        emit SlotPayoutClaimed(
            receipt.jobId,
            receipt.slotHash,
            receipt.artifactHash,
            receipt.payoutRecipient,
            receipt.amountUsdc,
            msg.sender
        );

        usdc.safeTransfer(receipt.payoutRecipient, receipt.amountUsdc);
    }

    /// @notice Reclaims remaining job budget back to the sponsor after deadline + CLAIM_GRACE_PERIOD.
    function reclaimExpiredBudget(bytes32 jobId) external nonReentrant {
        Job storage job = _jobs[jobId];
        if (!job.exists) revert JobNotFound();
        if (msg.sender != job.sponsor) revert OnlySponsor();

        uint256 unlockTime = uint256(job.deadline) + uint256(CLAIM_GRACE_PERIOD);
        if (block.timestamp < unlockTime) revert GracePeriodNotElapsed();

        uint256 amount = job.remainingBudget;
        if (amount == 0) revert NothingToReclaim();

        job.remainingBudget = 0;
        job.reclaimedBudget += amount;
        totalEscrowedUsdc -= amount;

        emit BudgetReclaimed(jobId, job.sponsor, amount);

        usdc.safeTransfer(job.sponsor, amount);
    }

    /// @notice Locks optional Byzantine worker stake (`job.minWorkerStake`) for a job before deadline.
    function stakeForJob(bytes32 jobId, bytes32 workerKeyHash) external nonReentrant {
        Job storage job = _jobs[jobId];
        if (!job.exists) revert JobNotFound();
        if (job.minWorkerStake == 0) revert StakeNotRequired();
        if (workerKeyHash == bytes32(0)) revert InvalidWorkerKeyHash();
        if (block.timestamp >= job.deadline) revert JobExpired();
        if (job.remainingBudget == 0) revert InsufficientJobBudget();

        WorkerStake storage stake = _workerStakes[jobId][workerKeyHash];
        if (stake.staker != address(0)) revert AlreadyStaked();

        uint256 amount = job.minWorkerStake;
        stake.staker = msg.sender;
        stake.amount = amount;
        totalStakedUsdc += amount;

        emit WorkerStaked(jobId, workerKeyHash, msg.sender, amount);

        usdc.safeTransferFromExact(msg.sender, address(this), amount);
    }

    /// @notice Withdraws unslashed worker stake after deadline + CLAIM_GRACE_PERIOD (never blocked by pause).
    function unstakeAfterJob(bytes32 jobId, bytes32 workerKeyHash) external nonReentrant {
        Job storage job = _jobs[jobId];
        if (!job.exists) revert JobNotFound();

        uint256 unlockTime = uint256(job.deadline) + uint256(CLAIM_GRACE_PERIOD);
        if (block.timestamp < unlockTime) revert GracePeriodNotElapsed();

        WorkerStake storage stake = _workerStakes[jobId][workerKeyHash];
        if (stake.staker == address(0)) revert StakeNotFound();
        if (msg.sender != stake.staker) revert OnlyStaker();
        if (stake.slashed) revert StakeAlreadySlashed();
        if (stake.withdrawn || stake.amount == 0) revert StakeAlreadyWithdrawn();

        uint256 amount = stake.amount;
        stake.amount = 0;
        stake.withdrawn = true;
        totalStakedUsdc -= amount;

        emit WorkerUnstaked(jobId, workerKeyHash, msg.sender, amount);

        usdc.safeTransfer(msg.sender, amount);
    }

    /// @notice Slashes a Byzantine worker's stake to `slashSink` upon quorum-signed proof.
    function slashByzantineWorker(
        SlashWorkerReceipt calldata receipt,
        bytes[] calldata signatures
    ) external nonReentrant {
        Job storage job = _jobs[receipt.jobId];
        if (!job.exists) revert JobNotFound();
        if (receipt.workerKeyHash == bytes32(0)) revert InvalidWorkerKeyHash();
        if (receipt.evidenceHash == bytes32(0)) revert InvalidEvidenceHash();
        if (receipt.expiry == 0 || block.timestamp > receipt.expiry) revert ReceiptExpired();
        if (processedSlashes[receipt.jobId][receipt.workerKeyHash][receipt.evidenceHash]) {
            revert SlashAlreadyProcessed();
        }

        WorkerStake storage stake = _workerStakes[receipt.jobId][receipt.workerKeyHash];
        if (stake.staker == address(0)) revert StakeNotFound();
        if (stake.slashed) revert StakeAlreadySlashed();
        if (stake.withdrawn || stake.amount == 0) revert StakeAlreadyWithdrawn();

        bytes32 digest = _hashTypedData(hashSlashWorker(receipt));
        _verifyQuorum(receipt.jobId, job.quorumM, job.verifierCount, digest, signatures);

        uint256 slashedAmount = stake.amount;
        processedSlashes[receipt.jobId][receipt.workerKeyHash][receipt.evidenceHash] = true;
        stake.amount = 0;
        stake.slashed = true;
        job.slashedBudget += slashedAmount;
        totalStakedUsdc -= slashedAmount;

        emit WorkerSlashed(
            receipt.jobId,
            receipt.workerKeyHash,
            receipt.evidenceHash,
            slashedAmount,
            msg.sender
        );

        usdc.safeTransfer(slashSink, slashedAmount);
    }

    function _computeDomainSeparator(uint256 chainId) private view returns (bytes32) {
        return keccak256(
            abi.encode(EIP712_DOMAIN_TYPEHASH, _NAME_HASH, _VERSION_HASH, chainId, address(this))
        );
    }

    function _hashTypedData(bytes32 structHash) private view returns (bytes32) {
        return keccak256(abi.encodePacked("\x19\x01", DOMAIN_SEPARATOR(), structHash));
    }

    // Requires strictly ascending recovered verifier addresses to prevent duplicate-signature attacks in O(k).
    function _verifyQuorum(
        bytes32 jobId,
        uint8 quorumM,
        uint8 verifierCount,
        bytes32 digest,
        bytes[] calldata signatures
    ) private view {
        uint256 sigCount = signatures.length;
        if (sigCount < quorumM) revert InsufficientSignatures();
        if (sigCount > verifierCount) revert TooManySignatures();

        address lastSigner = address(0);
        for (uint256 i = 0; i < sigCount;) {
            address signer = _recoverSigner(digest, signatures[i]);
            if (!isJobVerifier[jobId][signer]) revert UnauthorizedVerifier();
            if (signer <= lastSigner) revert InvalidSignatureOrder();
            lastSigner = signer;
            unchecked {
                ++i;
            }
        }
    }

    function _recoverSigner(bytes32 digest, bytes calldata sig) private pure returns (address) {
        if (sig.length != 65) revert InvalidSignatureLength();
        bytes32 r;
        bytes32 s;
        uint8 v;
        assembly {
            r := calldataload(sig.offset)
            s := calldataload(add(sig.offset, 32))
            v := byte(0, calldataload(add(sig.offset, 64)))
        }
        if (uint256(s) == 0 || uint256(s) > SECP256K1N_HALF) revert InvalidSignatureS();
        if (v != 27 && v != 28) revert InvalidSignatureV();

        address signer = ecrecover(digest, v, r, s);
        if (signer == address(0)) revert InvalidSignature();
        return signer;
    }
}
