// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.24;

import {ForgeEscrow} from "../src/ForgeEscrow.sol";
import {IERC20Minimal, SafeERC20Minimal} from "../src/IERC20Minimal.sol";

interface Vm {
    function addr(uint256 privateKey) external pure returns (address keyAddr);
    function sign(uint256 privateKey, bytes32 digest) external pure returns (uint8 v, bytes32 r, bytes32 s);
    function prank(address msgSender) external;
    function startPrank(address msgSender) external;
    function stopPrank() external;
    function warp(uint256 newTimestamp) external;
    function chainId(uint256 newChainId) external;
    function expectRevert(bytes4 revertData) external;
    function expectRevert(bytes calldata revertData) external;
}

contract MockUSDC is IERC20Minimal {
    string public constant name = "USD Coin";
    string public constant symbol = "USDC";
    uint8 public constant decimals = 6;

    mapping(address => uint256) public override balanceOf;
    mapping(address => mapping(address => uint256)) public override allowance;

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
    }

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        return true;
    }

    function transfer(address to, uint256 amount) public virtual override returns (bool) {
        require(balanceOf[msg.sender] >= amount, "INSUFFICIENT_BALANCE");
        balanceOf[msg.sender] -= amount;
        balanceOf[to] += amount;
        return true;
    }

    function transferFrom(address from, address to, uint256 amount) public virtual override returns (bool) {
        uint256 allowed = allowance[from][msg.sender];
        require(allowed >= amount, "INSUFFICIENT_ALLOWANCE");
        require(balanceOf[from] >= amount, "INSUFFICIENT_BALANCE");
        if (allowed != type(uint256).max) {
            allowance[from][msg.sender] = allowed - amount;
        }
        balanceOf[from] -= amount;
        balanceOf[to] += amount;
        return true;
    }
}

/// @dev USDT-style ERC-20 that returns no boolean data on transfer / transferFrom.
contract VoidReturnUSDC {
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
    }

    function approve(address spender, uint256 amount) external {
        allowance[msg.sender][spender] = amount;
    }

    function transfer(address to, uint256 amount) external {
        require(balanceOf[msg.sender] >= amount, "INSUFFICIENT_BALANCE");
        balanceOf[msg.sender] -= amount;
        balanceOf[to] += amount;
    }

    function transferFrom(address from, address to, uint256 amount) external {
        uint256 allowed = allowance[from][msg.sender];
        require(allowed >= amount, "INSUFFICIENT_ALLOWANCE");
        require(balanceOf[from] >= amount, "INSUFFICIENT_BALANCE");
        allowance[from][msg.sender] = allowed - amount;
        balanceOf[from] -= amount;
        balanceOf[to] += amount;
    }
}

/// @dev Fee-on-transfer token that burns 1% on transferFrom to verify exact-receipt guard.
contract FeeOnTransferToken is MockUSDC {
    function transferFrom(address from, address to, uint256 amount) public override returns (bool) {
        uint256 allowed = allowance[from][msg.sender];
        require(allowed >= amount, "INSUFFICIENT_ALLOWANCE");
        require(balanceOf[from] >= amount, "INSUFFICIENT_BALANCE");
        allowance[from][msg.sender] = allowed - amount;
        balanceOf[from] -= amount;
        uint256 fee = amount / 100;
        balanceOf[to] += amount - fee;
        return true;
    }
}

/// @dev Malicious ERC-20 that attempts reentry into ForgeEscrow during transfer or transferFrom.
contract ReentrantToken is MockUSDC {
    ForgeEscrow public target;
    bytes public attackCalldata;
    bool public armed;
    bool public armOnTransferFrom;
    bool public bubbleRevert;
    bool public reentryAttempted;
    bool public reentrySucceeded;
    bytes4 public reentryRevertSelector;

    function configureAttack(ForgeEscrow target_, bytes calldata attackCalldata_, bool bubbleRevert_) external {
        target = target_;
        attackCalldata = attackCalldata_;
        armed = true;
        armOnTransferFrom = false;
        bubbleRevert = bubbleRevert_;
        reentryAttempted = false;
        reentrySucceeded = false;
        reentryRevertSelector = bytes4(0);
    }

    function configureTransferFromAttack(
        ForgeEscrow target_,
        bytes calldata attackCalldata_,
        bool bubbleRevert_
    ) external {
        target = target_;
        attackCalldata = attackCalldata_;
        armed = true;
        armOnTransferFrom = true;
        bubbleRevert = bubbleRevert_;
        reentryAttempted = false;
        reentrySucceeded = false;
        reentryRevertSelector = bytes4(0);
    }

    function _attemptReentry() internal {
        armed = false;
        reentryAttempted = true;
        (bool reOk, bytes memory ret) = address(target).call(attackCalldata);
        reentrySucceeded = reOk;
        if (!reOk && ret.length >= 4) {
            bytes4 sel;
            assembly {
                sel := mload(add(ret, 32))
            }
            reentryRevertSelector = sel;
        }
        if (!reOk && bubbleRevert) {
            assembly {
                revert(add(ret, 32), mload(ret))
            }
        }
    }

    function transfer(address to, uint256 amount) public override returns (bool) {
        bool ok = super.transfer(to, amount);
        if (armed && !armOnTransferFrom) {
            _attemptReentry();
        }
        return ok;
    }

    function transferFrom(address from, address to, uint256 amount) public override returns (bool) {
        bool ok = super.transferFrom(from, to, amount);
        if (armed && armOnTransferFrom) {
            _attemptReentry();
        }
        return ok;
    }
}

contract ForgeEscrowTest {
    Vm internal constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));

    uint256 internal constant SECP256K1N =
        0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141;

    uint256 internal constant ONE_USDC = 1_000_000;
    uint64 internal constant BASE_TIME = 1_750_000_000;

    uint256 internal constant VERIFIER_PK_1 = 0xA11CE01;
    uint256 internal constant VERIFIER_PK_2 = 0xA11CE02;
    uint256 internal constant VERIFIER_PK_3 = 0xA11CE03;
    uint256 internal constant ROGUE_PK = 0xBAD0001;

    address internal owner = address(0x1001);
    address internal sponsor = address(0x2001);
    address internal stealthWorker = address(0x3001);
    address internal honestWorker = address(0x3002);
    address internal byzantineWorker = address(0x3003);
    address internal byzantineWorker2 = address(0x3004);
    address internal relayer = address(0x4001);
    address internal slashSink = address(0x5001);
    address internal frontRunner = address(0x6001);

    address internal verifier1;
    address internal verifier2;
    address internal verifier3;
    address internal rogueSigner;

    MockUSDC internal usdc;
    ForgeEscrow internal escrow;

    function setUp() public {
        vm.warp(BASE_TIME);

        verifier1 = vm.addr(VERIFIER_PK_1);
        verifier2 = vm.addr(VERIFIER_PK_2);
        verifier3 = vm.addr(VERIFIER_PK_3);
        rogueSigner = vm.addr(ROGUE_PK);

        usdc = new MockUSDC();
        escrow = new ForgeEscrow(address(usdc), owner, slashSink);

        usdc.mint(sponsor, 10_000 * ONE_USDC);
        usdc.mint(honestWorker, 1_000 * ONE_USDC);
        usdc.mint(byzantineWorker, 1_000 * ONE_USDC);
        usdc.mint(byzantineWorker2, 1_000 * ONE_USDC);
        usdc.mint(frontRunner, 1_000 * ONE_USDC);

        vm.prank(sponsor);
        usdc.approve(address(escrow), type(uint256).max);
        vm.prank(honestWorker);
        usdc.approve(address(escrow), type(uint256).max);
        vm.prank(byzantineWorker);
        usdc.approve(address(escrow), type(uint256).max);
        vm.prank(byzantineWorker2);
        usdc.approve(address(escrow), type(uint256).max);
        vm.prank(frontRunner);
        usdc.approve(address(escrow), type(uint256).max);
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    function _assertEq(uint256 a, uint256 b, string memory msg_) internal pure {
        require(a == b, msg_);
    }

    function _assertEq(address a, address b, string memory msg_) internal pure {
        require(a == b, msg_);
    }

    function _assertEq(bytes32 a, bytes32 b, string memory msg_) internal pure {
        require(a == b, msg_);
    }

    function _assertEqBytes4(bytes4 a, bytes4 b, string memory msg_) internal pure {
        require(a == b, msg_);
    }

    function _assertTrue(bool cond, string memory msg_) internal pure {
        require(cond, msg_);
    }

    function _oneVerifier() internal view returns (address[] memory v) {
        v = new address[](1);
        v[0] = verifier1;
    }

    function _threeVerifiers() internal view returns (address[] memory v) {
        v = new address[](3);
        v[0] = verifier1;
        v[1] = verifier2;
        v[2] = verifier3;
    }

    function _signRaw(uint256 pk, bytes32 digest) internal pure returns (bytes memory) {
        (uint8 v, bytes32 r, bytes32 s) = vm.sign(pk, digest);
        return abi.encodePacked(r, s, v);
    }

    function _signOrderedPair(uint256 pkA, uint256 pkB, bytes32 digest)
        internal
        pure
        returns (bytes[] memory sigs)
    {
        address addrA = vm.addr(pkA);
        address addrB = vm.addr(pkB);
        sigs = new bytes[](2);
        if (addrA < addrB) {
            sigs[0] = _signRaw(pkA, digest);
            sigs[1] = _signRaw(pkB, digest);
        } else {
            sigs[0] = _signRaw(pkB, digest);
            sigs[1] = _signRaw(pkA, digest);
        }
    }

    function _signReverseOrderedPair(uint256 pkA, uint256 pkB, bytes32 digest)
        internal
        pure
        returns (bytes[] memory sigs)
    {
        address addrA = vm.addr(pkA);
        address addrB = vm.addr(pkB);
        sigs = new bytes[](2);
        if (addrA > addrB) {
            sigs[0] = _signRaw(pkA, digest);
            sigs[1] = _signRaw(pkB, digest);
        } else {
            sigs[0] = _signRaw(pkB, digest);
            sigs[1] = _signRaw(pkA, digest);
        }
    }

    function _defaultJobParams(bytes32 salt, uint8 quorumM, address[] memory verifiers)
        internal
        pure
        returns (ForgeEscrow.CreateJobParams memory)
    {
        return ForgeEscrow.CreateJobParams({
            jobSpecHash: keccak256("spec-v1"),
            salt: salt,
            totalBudget: 100 * ONE_USDC,
            maxPayoutPerSlot: 25 * ONE_USDC,
            minWorkerStake: 0,
            deadline: BASE_TIME + 2 hours,
            quorumM: quorumM,
            verifiers: verifiers
        });
    }

    // -------------------------------------------------------------------------
    // EIP-712 constants & constructor validation
    // -------------------------------------------------------------------------

    function test_Eip712TypehashesMatchSpec() public view {
        _assertEq(
            escrow.EIP712_DOMAIN_TYPEHASH(),
            bytes32(0x8b73c3c69bb8fe3d512ecc4cf759cc79239f7b179b0ffacaa9a75d522b39400f),
            "domain typehash literal mismatch"
        );
        _assertEq(
            escrow.EIP712_DOMAIN_TYPEHASH(),
            keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"),
            "domain typehash mismatch"
        );
        _assertEq(
            escrow.VERIFY_SLOT_TYPEHASH(),
            bytes32(0xfc8614381cf1177a259deec7eae6595966e792b43bb8244d7b2cef174e7daf23),
            "verify slot typehash literal mismatch"
        );
        _assertEq(
            escrow.VERIFY_SLOT_TYPEHASH(),
            keccak256(
                "VerifySlot(bytes32 jobId,bytes32 slotHash,bytes32 artifactHash,address payoutRecipient,uint256 amountUsdc,uint64 expiry)"
            ),
            "verify slot typehash mismatch"
        );
        _assertEq(
            escrow.SLASH_WORKER_TYPEHASH(),
            bytes32(0x2b024db0b55feea2f05bae971c8baf7b36c5bde9b1682c6cb8f24ce769b87013),
            "slash worker typehash literal mismatch"
        );
        _assertEq(
            escrow.SLASH_WORKER_TYPEHASH(),
            keccak256(
                "SlashWorker(bytes32 jobId,bytes32 workerKeyHash,bytes32 evidenceHash,uint64 expiry)"
            ),
            "slash worker typehash mismatch"
        );

        bytes32 expectedDomain = keccak256(
            abi.encode(
                escrow.EIP712_DOMAIN_TYPEHASH(),
                keccak256(bytes("AntseedForgeEscrow")),
                keccak256(bytes("1")),
                block.chainid,
                address(escrow)
            )
        );
        _assertEq(escrow.DOMAIN_SEPARATOR(), expectedDomain, "domain separator mismatch");
    }

    function test_ConstructorGuards() public {
        vm.expectRevert(ForgeEscrow.ZeroAddress.selector);
        new ForgeEscrow(address(0), owner, slashSink);

        vm.expectRevert(ForgeEscrow.ZeroAddress.selector);
        new ForgeEscrow(address(usdc), address(0), slashSink);

        vm.expectRevert(ForgeEscrow.ZeroAddress.selector);
        new ForgeEscrow(address(usdc), owner, address(0));

        vm.expectRevert(ForgeEscrow.InvalidToken.selector);
        new ForgeEscrow(address(0x9999), owner, slashSink);

        vm.expectRevert(ForgeEscrow.InvalidSlashSink.selector);
        new ForgeEscrow(address(usdc), owner, address(usdc));

        SelfSinkDeployerProbe probe = new SelfSinkDeployerProbe();
        address predictedSelf = address(
            uint160(uint256(keccak256(abi.encodePacked(bytes2(0xd694), address(probe), bytes1(0x01)))))
        );
        vm.expectRevert(ForgeEscrow.InvalidSlashSink.selector);
        probe.deploy(address(usdc), owner, predictedSelf);
    }

    // -------------------------------------------------------------------------
    // createJob validation
    // -------------------------------------------------------------------------

    function test_CreateJobValidation() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("j-bad"), 1, _oneVerifier());

        // Zero jobSpecHash
        p.jobSpecHash = bytes32(0);
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidJobSpecHash.selector);
        escrow.createJob(p);
        p.jobSpecHash = keccak256("spec-v1");

        // Zero budget
        p.totalBudget = 0;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.ZeroBudget.selector);
        escrow.createJob(p);
        p.totalBudget = 100 * ONE_USDC;

        // Zero maxPayoutPerSlot
        p.maxPayoutPerSlot = 0;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidMaxPayout.selector);
        escrow.createJob(p);

        // budget < maxPayoutPerSlot
        p.maxPayoutPerSlot = 101 * ONE_USDC;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidMaxPayout.selector);
        escrow.createJob(p);
        p.maxPayoutPerSlot = 25 * ONE_USDC;

        // Zero deadline
        p.deadline = 0;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidDeadline.selector);
        escrow.createJob(p);

        // Deadline <= block.timestamp
        p.deadline = BASE_TIME;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidDeadline.selector);
        escrow.createJob(p);

        // Deadline overflowing deadline + CLAIM_GRACE_PERIOD
        p.deadline = type(uint64).max;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidDeadline.selector);
        escrow.createJob(p);
        p.deadline = BASE_TIME + 2 hours;

        // Empty verifier list
        p.verifiers = new address[](0);
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidVerifierSet.selector);
        escrow.createJob(p);

        // Zero verifier
        address[] memory zeroV = new address[](1);
        zeroV[0] = address(0);
        p.verifiers = zeroV;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.ZeroAddress.selector);
        escrow.createJob(p);

        // Sponsor listed as verifier
        address[] memory selfV = new address[](2);
        selfV[0] = verifier1;
        selfV[1] = sponsor;
        p.verifiers = selfV;
        p.quorumM = 1;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.SponsorCannotBeVerifier.selector);
        escrow.createJob(p);

        // Duplicate verifier
        address[] memory dupV = new address[](2);
        dupV[0] = verifier1;
        dupV[1] = verifier1;
        p.verifiers = dupV;
        p.quorumM = 2;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.DuplicateVerifier.selector);
        escrow.createJob(p);

        // Invalid quorum == 0
        p.verifiers = _threeVerifiers();
        p.quorumM = 0;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidQuorum.selector);
        escrow.createJob(p);

        // Invalid quorum > verifiers.length
        p.quorumM = 4;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidQuorum.selector);
        escrow.createJob(p);

        // Over MAX_VERIFIERS (33)
        address[] memory tooManyV = new address[](33);
        for (uint256 i = 0; i < 33; ++i) {
            tooManyV[i] = address(uint160(0x5000 + i));
        }
        p.verifiers = tooManyV;
        p.quorumM = 1;
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidVerifierSet.selector);
        escrow.createJob(p);

        // Valid creation + deterministic jobId + duplicate (sponsor, spec, salt) rejection
        p.verifiers = _threeVerifiers();
        p.quorumM = 2;
        vm.prank(sponsor);
        bytes32 createdId = escrow.createJob(p);
        _assertEq(
            createdId,
            escrow.computeJobId(sponsor, p.jobSpecHash, p.salt),
            "computed jobId mismatch"
        );

        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.JobAlreadyExists.selector);
        escrow.createJob(p);
    }

    // -------------------------------------------------------------------------
    // claimSlotPayout happy paths (1-of-1 and 2-of-3 quorum + stealth payout)
    // -------------------------------------------------------------------------

    function test_ClaimSlotPayout_OneOfOne_AndStealthRecipient() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-1of1"), 1, _oneVerifier()));

        uint256 amount = 12_345_678; // 12.345678 USDC exact integer base units
        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-1"),
            artifactHash: keccak256("artifact-sha256-1"),
            payoutRecipient: stealthWorker,
            amountUsdc: amount,
            expiry: BASE_TIME + 1 hours
        });

        bytes32 digest = escrow.digestVerifySlot(receipt);
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, digest);

        // Permissionless third-party relayer submits; funds land at stealthWorker
        vm.prank(relayer);
        escrow.claimSlotPayout(receipt, sigs);

        _assertEq(usdc.balanceOf(stealthWorker), amount, "stealth payout balance mismatch");
        _assertEq(usdc.balanceOf(address(escrow)), 100 * ONE_USDC - amount, "escrow balance mismatch");
        _assertEq(escrow.totalEscrowedUsdc(), 100 * ONE_USDC - amount, "totalEscrowedUsdc mismatch");

        ForgeEscrow.Job memory job = escrow.getJob(jobId);
        _assertEq(job.paidBudget, amount, "paidBudget mismatch");
        _assertEq(job.remainingBudget, 100 * ONE_USDC - amount, "remainingBudget mismatch");
        _assertTrue(escrow.claimedSlots(jobId, receipt.slotHash), "slot should be marked claimed");
    }

    function test_ClaimSlotPayout_TwoOfThreeQuorum() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-2of3"), 2, _threeVerifiers()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-2of3-a"),
            artifactHash: keccak256("artifact-2of3-a"),
            payoutRecipient: stealthWorker,
            amountUsdc: 25 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });

        bytes32 digest = escrow.digestVerifySlot(receipt);
        bytes[] memory sigs = _signOrderedPair(VERIFIER_PK_1, VERIFIER_PK_3, digest);

        // Anyone (stealthWorker directly) can self-claim without coordinator
        vm.prank(stealthWorker);
        escrow.claimSlotPayout(receipt, sigs);

        _assertEq(usdc.balanceOf(stealthWorker), 25 * ONE_USDC, "2-of-3 payout mismatch");
        ForgeEscrow.Job memory job = escrow.getJob(jobId);
        _assertEq(job.paidBudget, 25 * ONE_USDC, "paidBudget mismatch");
        _assertEq(job.remainingBudget, 75 * ONE_USDC, "remainingBudget mismatch");
    }

    // -------------------------------------------------------------------------
    // Replay, signature ordering, unauthorized signer, expiry, bounds, malleability
    // -------------------------------------------------------------------------

    function test_ReplayProtection_SlotAlreadyClaimed() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-replay"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-dup"),
            artifactHash: keccak256("artifact-dup"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(receipt));

        escrow.claimSlotPayout(receipt, sigs);

        vm.expectRevert(ForgeEscrow.SlotAlreadyClaimed.selector);
        escrow.claimSlotPayout(receipt, sigs);
    }

    function test_DuplicateAndUnsortedVerifierSignaturesRejected() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-order"), 2, _threeVerifiers()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-order"),
            artifactHash: keccak256("artifact-order"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes32 digest = escrow.digestVerifySlot(receipt);

        // Duplicate same verifier signature twice -> InvalidSignatureOrder
        bytes[] memory dupSigs = new bytes[](2);
        dupSigs[0] = _signRaw(VERIFIER_PK_1, digest);
        dupSigs[1] = _signRaw(VERIFIER_PK_1, digest);

        vm.expectRevert(ForgeEscrow.InvalidSignatureOrder.selector);
        escrow.claimSlotPayout(receipt, dupSigs);

        // Descending order of two distinct valid verifiers -> InvalidSignatureOrder
        bytes[] memory descSigs = _signReverseOrderedPair(VERIFIER_PK_1, VERIFIER_PK_2, digest);
        vm.expectRevert(ForgeEscrow.InvalidSignatureOrder.selector);
        escrow.claimSlotPayout(receipt, descSigs);

        // Fewer signatures than quorum -> InsufficientSignatures
        bytes[] memory tooFew = new bytes[](1);
        tooFew[0] = _signRaw(VERIFIER_PK_1, digest);
        vm.expectRevert(ForgeEscrow.InsufficientSignatures.selector);
        escrow.claimSlotPayout(receipt, tooFew);
    }

    function test_UnauthorizedVerifierRejected() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-unauth"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-unauth"),
            artifactHash: keccak256("artifact-unauth"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(ROGUE_PK, escrow.digestVerifySlot(receipt));

        vm.expectRevert(ForgeEscrow.UnauthorizedVerifier.selector);
        escrow.claimSlotPayout(receipt, sigs);
    }

    function test_ExpiredReceiptRejected() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-exp"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-exp"),
            artifactHash: keccak256("artifact-exp"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 60
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(receipt));

        vm.warp(BASE_TIME + 61);
        vm.expectRevert(ForgeEscrow.ReceiptExpired.selector);
        escrow.claimSlotPayout(receipt, sigs);
    }

    function test_OverMaxPayoutAndOverRemainingBudgetRejected() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-bounds"), 1, _oneVerifier());
        p.totalBudget = 30 * ONE_USDC;
        p.maxPayoutPerSlot = 20 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        // Over maxPayoutPerSlot (21 > 20)
        ForgeEscrow.VerifySlotReceipt memory overMax = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-over-max"),
            artifactHash: keccak256("art-1"),
            payoutRecipient: stealthWorker,
            amountUsdc: 21 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs1 = new bytes[](1);
        sigs1[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(overMax));

        vm.expectRevert(ForgeEscrow.PayoutExceedsMax.selector);
        escrow.claimSlotPayout(overMax, sigs1);

        // Valid first claim of 20 USDC leaves 10 USDC remaining
        ForgeEscrow.VerifySlotReceipt memory valid1 = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-ok-1"),
            artifactHash: keccak256("art-2"),
            payoutRecipient: stealthWorker,
            amountUsdc: 20 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs2 = new bytes[](1);
        sigs2[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(valid1));
        escrow.claimSlotPayout(valid1, sigs2);

        // Second claim of 15 USDC (<= maxPayoutPerSlot=20, but > remainingBudget=10)
        ForgeEscrow.VerifySlotReceipt memory overRem = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-over-rem"),
            artifactHash: keccak256("art-3"),
            payoutRecipient: stealthWorker,
            amountUsdc: 15 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs3 = new bytes[](1);
        sigs3[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(overRem));

        vm.expectRevert(ForgeEscrow.InsufficientJobBudget.selector);
        escrow.claimSlotPayout(overRem, sigs3);
    }

    function test_MalleableHighSAndInvalidVRejected() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-malleable"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-mal"),
            artifactHash: keccak256("art-mal"),
            payoutRecipient: stealthWorker,
            amountUsdc: 5 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes32 digest = escrow.digestVerifySlot(receipt);
        (uint8 v, bytes32 r, bytes32 s) = vm.sign(VERIFIER_PK_1, digest);

        // Construct cryptographically valid ECDSA malleable twin: s' = N - s (> N/2), v' = 27 <-> 28
        bytes32 highS = bytes32(SECP256K1N - uint256(s));
        uint8 flippedV = v == 27 ? 28 : 27;
        _assertEq(ecrecover(digest, flippedV, r, highS), verifier1, "malleable twin must recover verifier1");

        bytes[] memory malleableSigs = new bytes[](1);
        malleableSigs[0] = abi.encodePacked(r, highS, flippedV);

        vm.expectRevert(ForgeEscrow.InvalidSignatureS.selector);
        escrow.claimSlotPayout(receipt, malleableSigs);

        // Zero s -> InvalidSignatureS
        bytes[] memory zeroSSigs = new bytes[](1);
        zeroSSigs[0] = abi.encodePacked(r, bytes32(0), uint8(27));
        vm.expectRevert(ForgeEscrow.InvalidSignatureS.selector);
        escrow.claimSlotPayout(receipt, zeroSSigs);

        // Zero r -> ecrecover returns address(0) -> InvalidSignature
        bytes[] memory zeroRSigs = new bytes[](1);
        zeroRSigs[0] = abi.encodePacked(bytes32(0), bytes32(uint256(1)), uint8(27));
        vm.expectRevert(ForgeEscrow.InvalidSignature.selector);
        escrow.claimSlotPayout(receipt, zeroRSigs);

        // Invalid v (e.g., 1 instead of 27/28)
        bytes[] memory badVSigs = new bytes[](1);
        badVSigs[0] = abi.encodePacked(r, s, uint8(1));
        vm.expectRevert(ForgeEscrow.InvalidSignatureV.selector);
        escrow.claimSlotPayout(receipt, badVSigs);

        // Invalid signature length
        bytes[] memory shortSigs = new bytes[](1);
        shortSigs[0] = abi.encodePacked(r, s);
        vm.expectRevert(ForgeEscrow.InvalidSignatureLength.selector);
        escrow.claimSlotPayout(receipt, shortSigs);

        // TooManySignatures (2 signatures for 1-verifier job)
        bytes[] memory tooManySigs = new bytes[](2);
        tooManySigs[0] = abi.encodePacked(r, s, v);
        tooManySigs[1] = abi.encodePacked(r, s, v);
        vm.expectRevert(ForgeEscrow.TooManySignatures.selector);
        escrow.claimSlotPayout(receipt, tooManySigs);
    }

    function test_CrossChainReplayRejectedOnFork() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-fork"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-fork"),
            artifactHash: keccak256("art-fork"),
            payoutRecipient: stealthWorker,
            amountUsdc: 5 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(receipt));

        // Simulate fork to a different chainId; old signature recovers wrong signer -> UnauthorizedVerifier
        vm.chainId(84532);
        vm.expectRevert(ForgeEscrow.UnauthorizedVerifier.selector);
        escrow.claimSlotPayout(receipt, sigs);
    }

    // -------------------------------------------------------------------------
    // Reentrancy protection via malicious ERC-20
    // -------------------------------------------------------------------------

    function test_ReentrancyAttackRejected() public {
        ReentrantToken evilToken = new ReentrantToken();
        ForgeEscrow evilEscrow = new ForgeEscrow(address(evilToken), owner, slashSink);

        evilToken.mint(sponsor, 200 * ONE_USDC);
        vm.prank(sponsor);
        evilToken.approve(address(evilEscrow), type(uint256).max);

        vm.prank(sponsor);
        bytes32 jobId = evilEscrow.createJob(_defaultJobParams(keccak256("job-reenter"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory r1 = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-reenter-1"),
            artifactHash: keccak256("art-r1"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        ForgeEscrow.VerifySlotReceipt memory r2 = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-reenter-2"),
            artifactHash: keccak256("art-r2"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });

        bytes[] memory sigs1 = new bytes[](1);
        sigs1[0] = _signRaw(VERIFIER_PK_1, evilEscrow.digestVerifySlot(r1));
        bytes[] memory sigs2 = new bytes[](1);
        sigs2[0] = _signRaw(VERIFIER_PK_1, evilEscrow.digestVerifySlot(r2));

        // Case 1: ReentrantToken catches inner revert so we can inspect exact Reentrancy() selector
        bytes memory attackCall = abi.encodeCall(ForgeEscrow.claimSlotPayout, (r2, sigs2));
        evilToken.configureAttack(evilEscrow, attackCall, false);

        evilEscrow.claimSlotPayout(r1, sigs1);

        _assertTrue(evilToken.reentryAttempted(), "reentry must have been attempted");
        _assertTrue(!evilToken.reentrySucceeded(), "reentry must not succeed");
        _assertEqBytes4(
            evilToken.reentryRevertSelector(),
            ForgeEscrow.Reentrancy.selector,
            "inner revert must be Reentrancy()"
        );
        _assertEq(evilToken.balanceOf(stealthWorker), 10 * ONE_USDC, "only first payout allowed");
        _assertTrue(!evilEscrow.claimedSlots(jobId, r2.slotHash), "reentrant slot must remain unclaimed");

        // Case 2: When ReentrantToken bubbles up the Reentrancy() revert, outer call rolls back cleanly
        ForgeEscrow.VerifySlotReceipt memory r3 = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-reenter-3"),
            artifactHash: keccak256("art-r3"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs3 = new bytes[](1);
        sigs3[0] = _signRaw(VERIFIER_PK_1, evilEscrow.digestVerifySlot(r3));
        evilToken.configureAttack(evilEscrow, attackCall, true);

        vm.expectRevert(SafeERC20Minimal.SafeTransferFailed.selector);
        evilEscrow.claimSlotPayout(r3, sigs3);
        _assertTrue(!evilEscrow.claimedSlots(jobId, r3.slotHash), "rolled-back slot must remain unclaimed");
    }

    function test_ReentrancyGuards_Stake_Slash_Unstake_AndReclaim() public {
        ReentrantToken evilToken = new ReentrantToken();
        ForgeEscrow evilEscrow = new ForgeEscrow(address(evilToken), owner, slashSink);

        evilToken.mint(sponsor, 200 * ONE_USDC);
        evilToken.mint(honestWorker, 100 * ONE_USDC);
        evilToken.mint(byzantineWorker, 100 * ONE_USDC);
        vm.prank(sponsor);
        evilToken.approve(address(evilEscrow), type(uint256).max);
        vm.prank(honestWorker);
        evilToken.approve(address(evilEscrow), type(uint256).max);
        vm.prank(byzantineWorker);
        evilToken.approve(address(evilEscrow), type(uint256).max);

        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-reenter-all"), 1, _oneVerifier());
        p.minWorkerStake = 20 * ONE_USDC;
        vm.prank(sponsor);
        bytes32 jobId = evilEscrow.createJob(p);

        bytes32 honestKey = keccak256("reenter-honest");
        bytes32 byzKey = keccak256("reenter-byz");
        bytes32 secondKey = keccak256("reenter-second");

        // 1. Reentrancy on stakeForJob (via transferFrom)
        evilToken.configureTransferFromAttack(
            evilEscrow,
            abi.encodeCall(ForgeEscrow.stakeForJob, (jobId, secondKey)),
            false
        );
        vm.prank(honestWorker);
        evilEscrow.stakeForJob(jobId, honestKey);
        _assertTrue(evilToken.reentryAttempted(), "stakeForJob reentry not attempted");
        _assertTrue(!evilToken.reentrySucceeded(), "stakeForJob reentry succeeded");
        _assertEqBytes4(
            evilToken.reentryRevertSelector(),
            ForgeEscrow.Reentrancy.selector,
            "stakeForJob inner revert must be Reentrancy()"
        );

        // Stake byzantineWorker cleanly, then test reentrancy on slashByzantineWorker (via transfer to slashSink)
        vm.prank(byzantineWorker);
        evilEscrow.stakeForJob(jobId, byzKey);

        ForgeEscrow.SlashWorkerReceipt memory sr = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("ev-reenter"),
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory slashSigs = new bytes[](1);
        slashSigs[0] = _signRaw(VERIFIER_PK_1, evilEscrow.digestSlashWorker(sr));

        evilToken.configureAttack(
            evilEscrow,
            abi.encodeCall(ForgeEscrow.slashByzantineWorker, (sr, slashSigs)),
            false
        );
        evilEscrow.slashByzantineWorker(sr, slashSigs);
        _assertTrue(evilToken.reentryAttempted(), "slash reentry not attempted");
        _assertTrue(!evilToken.reentrySucceeded(), "slash reentry succeeded");
        _assertEqBytes4(
            evilToken.reentryRevertSelector(),
            ForgeEscrow.Reentrancy.selector,
            "slash inner revert must be Reentrancy()"
        );

        // Warp past deadline + CLAIM_GRACE_PERIOD to test unstakeAfterJob & reclaimExpiredBudget
        vm.warp(uint256(p.deadline) + uint256(evilEscrow.CLAIM_GRACE_PERIOD()));

        // 3. Reentrancy on unstakeAfterJob
        evilToken.configureAttack(
            evilEscrow,
            abi.encodeCall(ForgeEscrow.unstakeAfterJob, (jobId, honestKey)),
            false
        );
        vm.prank(honestWorker);
        evilEscrow.unstakeAfterJob(jobId, honestKey);
        _assertTrue(evilToken.reentryAttempted(), "unstake reentry not attempted");
        _assertTrue(!evilToken.reentrySucceeded(), "unstake reentry succeeded");
        _assertEqBytes4(
            evilToken.reentryRevertSelector(),
            ForgeEscrow.Reentrancy.selector,
            "unstake inner revert must be Reentrancy()"
        );

        // 4. Reentrancy on reclaimExpiredBudget
        evilToken.configureAttack(
            evilEscrow,
            abi.encodeCall(ForgeEscrow.reclaimExpiredBudget, (jobId)),
            false
        );
        vm.prank(sponsor);
        evilEscrow.reclaimExpiredBudget(jobId);
        _assertTrue(evilToken.reentryAttempted(), "reclaim reentry not attempted");
        _assertTrue(!evilToken.reentrySucceeded(), "reclaim reentry succeeded");
        _assertEqBytes4(
            evilToken.reentryRevertSelector(),
            ForgeEscrow.Reentrancy.selector,
            "reclaim inner revert must be Reentrancy()"
        );
    }

    // -------------------------------------------------------------------------
    // Pause symmetry
    // -------------------------------------------------------------------------

    function test_PauseSymmetry() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-pause"), 1, _oneVerifier());
        p.minWorkerStake = 15 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 workerKey = keccak256("worker-honest-key");
        bytes32 byzKey = keccak256("worker-byz-pause-key");
        vm.prank(honestWorker);
        escrow.stakeForJob(jobId, workerKey);
        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, byzKey);

        // Non-owner cannot pause
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.OnlyOwner.selector);
        escrow.setNewJobsPaused(true);

        // Owner pauses protocol
        vm.prank(owner);
        escrow.setNewJobsPaused(true);
        _assertTrue(escrow.newJobsPaused(), "protocol should be paused");

        // 1. createJob MUST revert while paused
        ForgeEscrow.CreateJobParams memory newJob = _defaultJobParams(keccak256("job-blocked"), 1, _oneVerifier());
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.NewJobsPaused.selector);
        escrow.createJob(newJob);

        // 2. claimSlotPayout MUST STILL SUCCEED while paused
        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-while-paused"),
            artifactHash: keccak256("art-while-paused"),
            payoutRecipient: stealthWorker,
            amountUsdc: 20 * ONE_USDC,
            expiry: BASE_TIME + 3 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(receipt));
        escrow.claimSlotPayout(receipt, sigs);
        _assertEq(usdc.balanceOf(stealthWorker), 20 * ONE_USDC, "payout must succeed while paused");

        // 3. slashByzantineWorker MUST STILL SUCCEED while paused
        ForgeEscrow.SlashWorkerReceipt memory slashReceipt = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("ev-while-paused"),
            expiry: BASE_TIME + 3 hours
        });
        bytes[] memory slashSigs = new bytes[](1);
        slashSigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestSlashWorker(slashReceipt));
        uint256 sinkBefore = usdc.balanceOf(slashSink);
        escrow.slashByzantineWorker(slashReceipt, slashSigs);
        _assertEq(usdc.balanceOf(slashSink) - sinkBefore, 15 * ONE_USDC, "slash must succeed while paused");

        // 4. unstakeAfterJob MUST STILL SUCCEED after deadline + CLAIM_GRACE_PERIOD while paused
        vm.warp(uint256(p.deadline) + uint256(escrow.CLAIM_GRACE_PERIOD()));
        uint256 workerBalBefore = usdc.balanceOf(honestWorker);
        vm.prank(honestWorker);
        escrow.unstakeAfterJob(jobId, workerKey);
        _assertEq(usdc.balanceOf(honestWorker) - workerBalBefore, 15 * ONE_USDC, "unstake must succeed while paused");

        // 5. reclaimExpiredBudget MUST STILL SUCCEED after deadline + CLAIM_GRACE_PERIOD while paused
        uint256 sponsorBalBefore = usdc.balanceOf(sponsor);
        vm.prank(sponsor);
        escrow.reclaimExpiredBudget(jobId);
        _assertEq(usdc.balanceOf(sponsor) - sponsorBalBefore, 80 * ONE_USDC, "reclaim must succeed while paused");

        // Unpausing restores createJob
        vm.prank(owner);
        escrow.setNewJobsPaused(false);
        newJob.deadline = uint64(block.timestamp + 2 hours);
        vm.prank(sponsor);
        bytes32 unpausedJobId = escrow.createJob(newJob);
        _assertTrue(escrow.getJob(unpausedJobId).exists, "createJob should succeed after unpause");
    }

    // -------------------------------------------------------------------------
    // Sponsor custody separation & grace-period protection
    // -------------------------------------------------------------------------

    function test_SponsorCannotRugPullBeforeGracePeriod_AndJobIsolation() public {
        ForgeEscrow.CreateJobParams memory pA = _defaultJobParams(keccak256("job-custody-A"), 1, _oneVerifier());
        pA.totalBudget = 40 * ONE_USDC;
        pA.maxPayoutPerSlot = 20 * ONE_USDC;

        ForgeEscrow.CreateJobParams memory pB = _defaultJobParams(keccak256("job-custody-B"), 1, _oneVerifier());
        pB.totalBudget = 60 * ONE_USDC;
        pB.maxPayoutPerSlot = 20 * ONE_USDC;

        vm.startPrank(sponsor);
        bytes32 jobA = escrow.createJob(pA);
        bytes32 jobB = escrow.createJob(pB);
        vm.stopPrank();

        // Sponsor cannot reclaim before deadline
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.GracePeriodNotElapsed.selector);
        escrow.reclaimExpiredBudget(jobA);

        // Sponsor cannot reclaim during grace period (1 second before unlock)
        uint64 unlockAt = escrow.reclaimUnlockTime(jobA);
        _assertEq(unlockAt, pA.deadline + 24 hours, "unlock time mismatch");
        vm.warp(unlockAt - 1);
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.GracePeriodNotElapsed.selector);
        escrow.reclaimExpiredBudget(jobA);

        // Worker holding a valid signed receipt CAN claim during grace period
        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobA,
            slotHash: keccak256("slot-grace"),
            artifactHash: keccak256("art-grace"),
            payoutRecipient: stealthWorker,
            amountUsdc: 15 * ONE_USDC,
            expiry: unlockAt + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(receipt));
        escrow.claimSlotPayout(receipt, sigs);
        _assertEq(usdc.balanceOf(stealthWorker), 15 * ONE_USDC, "grace-period claim failed");

        // Non-sponsor cannot reclaim even after grace period
        vm.warp(unlockAt);
        vm.prank(relayer);
        vm.expectRevert(ForgeEscrow.OnlySponsor.selector);
        escrow.reclaimExpiredBudget(jobA);

        // Sponsor reclaims exact remaining 25 USDC of Job A; Job B's 60 USDC remains intact
        uint256 sponsorBefore = usdc.balanceOf(sponsor);
        vm.prank(sponsor);
        escrow.reclaimExpiredBudget(jobA);
        _assertEq(usdc.balanceOf(sponsor) - sponsorBefore, 25 * ONE_USDC, "exact remainder mismatch");
        _assertEq(usdc.balanceOf(address(escrow)), 60 * ONE_USDC, "job B custody violated");
        _assertEq(escrow.getJob(jobB).remainingBudget, 60 * ONE_USDC, "job B remainingBudget altered");

        // claimSlotPayout after reclaimExpiredBudget reverts InsufficientJobBudget
        ForgeEscrow.VerifySlotReceipt memory lateReceipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobA,
            slotHash: keccak256("slot-post-reclaim"),
            artifactHash: keccak256("art-post-reclaim"),
            payoutRecipient: stealthWorker,
            amountUsdc: ONE_USDC,
            expiry: unlockAt + 1 hours
        });
        bytes[] memory lateSigs = new bytes[](1);
        lateSigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(lateReceipt));
        vm.expectRevert(ForgeEscrow.InsufficientJobBudget.selector);
        escrow.claimSlotPayout(lateReceipt, lateSigs);

        // Second reclaim on Job A reverts
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.NothingToReclaim.selector);
        escrow.reclaimExpiredBudget(jobA);
    }

    // -------------------------------------------------------------------------
    // Optional Byzantine worker stake, 2-of-3 slashing, replay protection, honest unstake
    // -------------------------------------------------------------------------

    function test_WorkerStake_ByzantineSlash_ReplayProtection_AndHonestUnstake() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-stake"), 2, _threeVerifiers());
        p.totalBudget = 100 * ONE_USDC;
        p.maxPayoutPerSlot = 25 * ONE_USDC;
        p.minWorkerStake = 30 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 honestKey = keccak256("honest-worker-pubkey");
        bytes32 byzKey = keccak256("byzantine-worker-pubkey");

        vm.prank(honestWorker);
        escrow.stakeForJob(jobId, honestKey);

        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, byzKey);

        _assertEq(escrow.totalStakedUsdc(), 60 * ONE_USDC, "totalStakedUsdc after stakes mismatch");

        // Double stake rejected
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.AlreadyStaked.selector);
        escrow.stakeForJob(jobId, honestKey);

        // Cannot unstake before deadline + grace period
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.GracePeriodNotElapsed.selector);
        escrow.unstakeAfterJob(jobId, honestKey);

        // Slash Byzantine worker with 2-of-3 quorum proof -> sends stake to slashSink (NOT remainingBudget)
        ForgeEscrow.SlashWorkerReceipt memory slashReceipt = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("byzantine-fraud-proof-1"),
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory slashSigs =
            _signOrderedPair(VERIFIER_PK_2, VERIFIER_PK_3, escrow.digestSlashWorker(slashReceipt));

        uint256 sinkBefore = usdc.balanceOf(slashSink);
        vm.prank(relayer);
        escrow.slashByzantineWorker(slashReceipt, slashSigs);

        ForgeEscrow.Job memory jobAfterSlash = escrow.getJob(jobId);
        _assertEq(jobAfterSlash.remainingBudget, 100 * ONE_USDC, "slashed stake must NOT credit remainingBudget");
        _assertEq(jobAfterSlash.slashedBudget, 30 * ONE_USDC, "slashedBudget mismatch");
        _assertEq(usdc.balanceOf(slashSink) - sinkBefore, 30 * ONE_USDC, "slashSink must receive slashed stake");
        _assertEq(escrow.totalStakedUsdc(), 30 * ONE_USDC, "totalStakedUsdc after slash mismatch");
        _assertTrue(escrow.getWorkerStake(jobId, byzKey).slashed, "worker stake must be marked slashed");
        _assertEq(escrow.getWorkerStake(jobId, byzKey).amount, 0, "slashed stake amount must be 0");

        // Replay of identical slash receipt reverts SlashAlreadyProcessed
        vm.expectRevert(ForgeEscrow.SlashAlreadyProcessed.selector);
        escrow.slashByzantineWorker(slashReceipt, slashSigs);

        // Different evidence against already-slashed worker reverts StakeAlreadySlashed
        ForgeEscrow.SlashWorkerReceipt memory slashReceipt2 = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("byzantine-fraud-proof-2"),
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory slashSigs2 =
            _signOrderedPair(VERIFIER_PK_1, VERIFIER_PK_2, escrow.digestSlashWorker(slashReceipt2));
        vm.expectRevert(ForgeEscrow.StakeAlreadySlashed.selector);
        escrow.slashByzantineWorker(slashReceipt2, slashSigs2);

        // At deadline + CLAIM_GRACE_PERIOD: slashed worker cannot unstake; honest worker unstakes full stake
        vm.warp(uint256(p.deadline) + uint256(escrow.CLAIM_GRACE_PERIOD()));

        vm.prank(byzantineWorker);
        vm.expectRevert(ForgeEscrow.StakeAlreadySlashed.selector);
        escrow.unstakeAfterJob(jobId, byzKey);

        // Wrong caller cannot unstake honest worker's stake
        vm.prank(relayer);
        vm.expectRevert(ForgeEscrow.OnlyStaker.selector);
        escrow.unstakeAfterJob(jobId, honestKey);

        uint256 honestBefore = usdc.balanceOf(honestWorker);
        vm.prank(honestWorker);
        escrow.unstakeAfterJob(jobId, honestKey);
        _assertEq(usdc.balanceOf(honestWorker) - honestBefore, 30 * ONE_USDC, "honest unstake amount mismatch");
        _assertEq(escrow.totalStakedUsdc(), 0, "totalStakedUsdc after unstake mismatch");

        // Double unstake reverts
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.StakeAlreadyWithdrawn.selector);
        escrow.unstakeAfterJob(jobId, honestKey);

        // Sponsor reclaims ONLY original 100 USDC (slashed 30 USDC went to slashSink)
        uint256 sponsorBefore = usdc.balanceOf(sponsor);
        vm.prank(sponsor);
        escrow.reclaimExpiredBudget(jobId);
        _assertEq(usdc.balanceOf(sponsor) - sponsorBefore, 100 * ONE_USDC, "sponsor must reclaim only original budget");
        _assertEq(escrow.totalEscrowedUsdc(), 0, "totalEscrowedUsdc must be 0");
        _assertEq(usdc.balanceOf(address(escrow)), 0, "escrow should be cleanly emptied");
    }

    function test_UnstakeAfterJob_EnforcesSlashGraceWindow() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-grace-unstake"), 2, _threeVerifiers());
        p.minWorkerStake = 25 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 honestKey = keccak256("grace-honest-worker");
        bytes32 byzKey = keccak256("grace-byz-worker");
        vm.prank(honestWorker);
        escrow.stakeForJob(jobId, honestKey);
        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, byzKey);

        uint64 unlockAt = p.deadline + escrow.CLAIM_GRACE_PERIOD();

        // At exact deadline: unstake MUST revert GracePeriodNotElapsed
        vm.warp(p.deadline);
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.GracePeriodNotElapsed.selector);
        escrow.unstakeAfterJob(jobId, honestKey);

        vm.prank(byzantineWorker);
        vm.expectRevert(ForgeEscrow.GracePeriodNotElapsed.selector);
        escrow.unstakeAfterJob(jobId, byzKey);

        // One second before unlockAt: unstake STILL reverts, while slashing SUCCEEDS during grace period
        vm.warp(unlockAt - 1);
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.GracePeriodNotElapsed.selector);
        escrow.unstakeAfterJob(jobId, honestKey);

        ForgeEscrow.SlashWorkerReceipt memory sr = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("ev-during-grace"),
            expiry: unlockAt + 10
        });
        uint256 sinkBefore = usdc.balanceOf(slashSink);
        escrow.slashByzantineWorker(sr, _signOrderedPair(VERIFIER_PK_1, VERIFIER_PK_3, escrow.digestSlashWorker(sr)));
        _assertEq(usdc.balanceOf(slashSink) - sinkBefore, 25 * ONE_USDC, "grace-period slash failed");

        // At exact unlockAt: honest worker unstakes cleanly
        vm.warp(unlockAt);
        uint256 honestBefore = usdc.balanceOf(honestWorker);
        vm.prank(honestWorker);
        escrow.unstakeAfterJob(jobId, honestKey);
        _assertEq(usdc.balanceOf(honestWorker) - honestBefore, 25 * ONE_USDC, "post-grace unstake failed");
    }

    function test_CreateJob_FrontRunnerCannotSquatJobId() public {
        bytes32 sharedSpec = keccak256("manifest-sha256-real");
        bytes32 sharedSalt = keccak256("sponsor-chosen-salt");

        // Attacker front-runs with $0.000001 (1 base unit) using identical (jobSpecHash, salt)
        ForgeEscrow.CreateJobParams memory squatParams = ForgeEscrow.CreateJobParams({
            jobSpecHash: sharedSpec,
            salt: sharedSalt,
            totalBudget: 1,
            maxPayoutPerSlot: 1,
            minWorkerStake: 0,
            deadline: BASE_TIME + 2 hours,
            quorumM: 1,
            verifiers: _oneVerifier()
        });
        vm.prank(frontRunner);
        bytes32 attackerJobId = escrow.createJob(squatParams);

        // Honest sponsor creates job with exact same (jobSpecHash, salt) -> NEVER blocked
        ForgeEscrow.CreateJobParams memory sponsorParams = ForgeEscrow.CreateJobParams({
            jobSpecHash: sharedSpec,
            salt: sharedSalt,
            totalBudget: 500 * ONE_USDC,
            maxPayoutPerSlot: 50 * ONE_USDC,
            minWorkerStake: 0,
            deadline: BASE_TIME + 2 hours,
            quorumM: 2,
            verifiers: _threeVerifiers()
        });
        vm.prank(sponsor);
        bytes32 sponsorJobId = escrow.createJob(sponsorParams);

        _assertTrue(attackerJobId != sponsorJobId, "front-runner and sponsor must derive distinct jobIds");
        _assertEq(attackerJobId, escrow.computeJobId(frontRunner, sharedSpec, sharedSalt), "attacker jobId mismatch");
        _assertEq(sponsorJobId, escrow.computeJobId(sponsor, sharedSpec, sharedSalt), "sponsor jobId mismatch");
        _assertEq(escrow.getJob(sponsorJobId).totalBudget, 500 * ONE_USDC, "sponsor job budget mismatch");
        _assertEq(escrow.getJob(attackerJobId).totalBudget, 1, "attacker job budget mismatch");
    }

    function test_ColludingWorkersSlashedWithIdenticalEvidenceHash() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-collusion"), 2, _threeVerifiers());
        p.minWorkerStake = 40 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 key1 = keccak256("colluder-1");
        bytes32 key2 = keccak256("colluder-2");
        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, key1);
        vm.prank(byzantineWorker2);
        escrow.stakeForJob(jobId, key2);

        bytes32 sharedEvidence = keccak256("shared-collusion-artifact-proof");

        ForgeEscrow.SlashWorkerReceipt memory sr1 = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: key1,
            evidenceHash: sharedEvidence,
            expiry: BASE_TIME + 1 hours
        });
        ForgeEscrow.SlashWorkerReceipt memory sr2 = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: key2,
            evidenceHash: sharedEvidence,
            expiry: BASE_TIME + 1 hours
        });

        uint256 sinkBefore = usdc.balanceOf(slashSink);
        bytes[] memory sigs1 = _signOrderedPair(VERIFIER_PK_1, VERIFIER_PK_2, escrow.digestSlashWorker(sr1));
        bytes[] memory sigs2 = _signOrderedPair(VERIFIER_PK_2, VERIFIER_PK_3, escrow.digestSlashWorker(sr2));
        escrow.slashByzantineWorker(sr1, sigs1);
        escrow.slashByzantineWorker(sr2, sigs2);

        _assertEq(usdc.balanceOf(slashSink) - sinkBefore, 80 * ONE_USDC, "both colluding stakes must reach slashSink");
        _assertTrue(escrow.processedSlashes(jobId, key1, sharedEvidence), "worker 1 slash not recorded");
        _assertTrue(escrow.processedSlashes(jobId, key2, sharedEvidence), "worker 2 slash not recorded");
        _assertEq(escrow.getJob(jobId).remainingBudget, 100 * ONE_USDC, "remainingBudget must not grow on slash");
        _assertEq(escrow.getJob(jobId).slashedBudget, 80 * ONE_USDC, "slashedBudget must track both slashes");
        _assertEq(escrow.totalStakedUsdc(), 0, "totalStakedUsdc must be 0 after both slashes");

        // Replaying worker 1 or worker 2 with the same evidence still reverts
        vm.expectRevert(ForgeEscrow.SlashAlreadyProcessed.selector);
        escrow.slashByzantineWorker(sr1, sigs1);

        vm.expectRevert(ForgeEscrow.SlashAlreadyProcessed.selector);
        escrow.slashByzantineWorker(sr2, sigs2);
    }

    function test_HoneypotMitigation_SponsorCannotBeVerifier_AndSlashGoesToSink() public {
        address[] memory honeypotVerifiers = new address[](1);
        honeypotVerifiers[0] = sponsor;
        ForgeEscrow.CreateJobParams memory badParams =
            _defaultJobParams(keccak256("job-honeypot-self"), 1, honeypotVerifiers);
        badParams.minWorkerStake = 50 * ONE_USDC;

        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.SponsorCannotBeVerifier.selector);
        escrow.createJob(badParams);

        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-honeypot-sink"), 1, _oneVerifier());
        p.totalBudget = 20 * ONE_USDC;
        p.maxPayoutPerSlot = 20 * ONE_USDC;
        p.minWorkerStake = 50 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 workerKey = keccak256("honeypot-target-worker");
        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, workerKey);

        ForgeEscrow.SlashWorkerReceipt memory sr = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: workerKey,
            evidenceHash: keccak256("ev-honeypot-check"),
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestSlashWorker(sr));

        uint256 sinkBefore = usdc.balanceOf(slashSink);
        escrow.slashByzantineWorker(sr, sigs);
        _assertEq(usdc.balanceOf(slashSink) - sinkBefore, 50 * ONE_USDC, "slashed stake must go to slashSink");
        _assertEq(escrow.getJob(jobId).remainingBudget, 20 * ONE_USDC, "remainingBudget must not gain slashed stake");

        vm.warp(uint256(p.deadline) + uint256(escrow.CLAIM_GRACE_PERIOD()));
        uint256 sponsorBefore = usdc.balanceOf(sponsor);
        vm.prank(sponsor);
        escrow.reclaimExpiredBudget(jobId);
        _assertEq(usdc.balanceOf(sponsor) - sponsorBefore, 20 * ONE_USDC, "sponsor must never reclaim slashed stake");
        _assertEq(escrow.totalEscrowedUsdc(), 0, "totalEscrowedUsdc must be 0");
        _assertEq(escrow.totalStakedUsdc(), 0, "totalStakedUsdc must be 0");
        _assertEq(usdc.balanceOf(address(escrow)), 0, "escrow must hold 0 USDC");
    }

    function test_SlashByzantineWorker_RejectsInvalidProofs() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-slash-guards"), 2, _threeVerifiers());
        p.minWorkerStake = 10 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 byzKey = keccak256("byz-guard-key");
        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, byzKey);

        ForgeEscrow.SlashWorkerReceipt memory expiredSlash = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("ev-expired"),
            expiry: BASE_TIME - 1
        });
        bytes[] memory expSigs =
            _signOrderedPair(VERIFIER_PK_2, VERIFIER_PK_3, escrow.digestSlashWorker(expiredSlash));
        vm.expectRevert(ForgeEscrow.ReceiptExpired.selector);
        escrow.slashByzantineWorker(expiredSlash, expSigs);

        ForgeEscrow.SlashWorkerReceipt memory validReceipt = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256("ev-valid"),
            expiry: BASE_TIME + 1 hours
        });
        bytes32 slashDigest = escrow.digestSlashWorker(validReceipt);

        bytes[] memory unauthSigs = _signOrderedPair(VERIFIER_PK_1, ROGUE_PK, slashDigest);
        vm.expectRevert(ForgeEscrow.UnauthorizedVerifier.selector);
        escrow.slashByzantineWorker(validReceipt, unauthSigs);

        bytes[] memory dupSigs = new bytes[](2);
        dupSigs[0] = _signRaw(VERIFIER_PK_2, slashDigest);
        dupSigs[1] = _signRaw(VERIFIER_PK_2, slashDigest);
        vm.expectRevert(ForgeEscrow.InvalidSignatureOrder.selector);
        escrow.slashByzantineWorker(validReceipt, dupSigs);
    }

    // -------------------------------------------------------------------------
    // Void-returning (USDT-style) and fee-on-transfer ERC-20 handling
    // -------------------------------------------------------------------------

    function test_VoidReturnTokenSupported_AndFeeOnTransferRejected() public {
        VoidReturnUSDC voidToken = new VoidReturnUSDC();
        ForgeEscrow voidEscrow = new ForgeEscrow(address(voidToken), owner, slashSink);
        voidToken.mint(sponsor, 100 * ONE_USDC);

        vm.prank(sponsor);
        voidToken.approve(address(voidEscrow), 100 * ONE_USDC);

        vm.prank(sponsor);
        bytes32 jobId = voidEscrow.createJob(_defaultJobParams(keccak256("job-void-erc20"), 1, _oneVerifier()));

        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-void"),
            artifactHash: keccak256("art-void"),
            payoutRecipient: stealthWorker,
            amountUsdc: 10 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, voidEscrow.digestVerifySlot(receipt));
        voidEscrow.claimSlotPayout(receipt, sigs);
        _assertEq(voidToken.balanceOf(stealthWorker), 10 * ONE_USDC, "void-return payout failed");

        // Fee-on-transfer token must be rejected to preserve exact 6-decimal custody
        FeeOnTransferToken feeToken = new FeeOnTransferToken();
        ForgeEscrow feeEscrow = new ForgeEscrow(address(feeToken), owner, slashSink);
        feeToken.mint(sponsor, 100 * ONE_USDC);
        vm.prank(sponsor);
        feeToken.approve(address(feeEscrow), 100 * ONE_USDC);

        vm.prank(sponsor);
        vm.expectRevert(SafeERC20Minimal.UnexpectedTransferAmount.selector);
        feeEscrow.createJob(_defaultJobParams(keccak256("job-fee"), 1, _oneVerifier()));
    }

    function test_ReceiptAndStakeEdgeGuards_AndTwoStepOwnership() public {
        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(_defaultJobParams(keccak256("job-edge-guards"), 1, _oneVerifier()));

        bytes[] memory emptySigs = new bytes[](0);

        // Zero payout recipient
        ForgeEscrow.VerifySlotReceipt memory r = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-edge"),
            artifactHash: keccak256("art-edge"),
            payoutRecipient: address(0),
            amountUsdc: ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        vm.expectRevert(ForgeEscrow.ZeroAddress.selector);
        escrow.claimSlotPayout(r, emptySigs);

        // Escrow self-recipient rejected to prevent stranding funds
        r.payoutRecipient = address(escrow);
        vm.expectRevert(ForgeEscrow.InvalidRecipient.selector);
        escrow.claimSlotPayout(r, emptySigs);
        r.payoutRecipient = stealthWorker;

        // Zero amount rejected
        r.amountUsdc = 0;
        vm.expectRevert(ForgeEscrow.ZeroPayout.selector);
        escrow.claimSlotPayout(r, emptySigs);

        // Staking on zero-stake job rejected
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.StakeNotRequired.selector);
        escrow.stakeForJob(jobId, keccak256("w-key"));

        // Two-step ownership transfer
        address newOwner = address(0x9009);
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.OnlyOwner.selector);
        escrow.transferOwnership(newOwner);

        vm.prank(owner);
        vm.expectRevert(ForgeEscrow.ZeroAddress.selector);
        escrow.transferOwnership(address(0));

        vm.prank(owner);
        escrow.transferOwnership(newOwner);
        _assertEq(escrow.pendingOwner(), newOwner, "pendingOwner mismatch");

        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.OnlyPendingOwner.selector);
        escrow.acceptOwnership();

        vm.prank(newOwner);
        escrow.acceptOwnership();
        _assertEq(escrow.owner(), newOwner, "owner not updated");
        _assertEq(escrow.pendingOwner(), address(0), "pendingOwner not cleared");
    }

    function test_CreateJob_RejectsSlashSinkAsSponsorAndVerifier() public {
        usdc.mint(slashSink, 500 * ONE_USDC);
        vm.prank(slashSink);
        usdc.approve(address(escrow), type(uint256).max);

        // slashSink cannot be job sponsor (prevents honeypot self-slashing)
        ForgeEscrow.CreateJobParams memory sponsorIsSink =
            _defaultJobParams(keccak256("job-sink-sponsor"), 1, _oneVerifier());
        vm.prank(slashSink);
        vm.expectRevert(ForgeEscrow.InvalidSlashSink.selector);
        escrow.createJob(sponsorIsSink);

        // slashSink cannot be included in a job's verifier quorum
        address[] memory sinkVerifiers = new address[](2);
        sinkVerifiers[0] = verifier1;
        sinkVerifiers[1] = slashSink;
        ForgeEscrow.CreateJobParams memory verifierIsSink =
            _defaultJobParams(keccak256("job-sink-verifier"), 1, sinkVerifiers);
        vm.prank(sponsor);
        vm.expectRevert(ForgeEscrow.InvalidSlashSink.selector);
        escrow.createJob(verifierIsSink);
    }

    function test_StakeForJob_RejectsExhaustedJobBudget() public {
        ForgeEscrow.CreateJobParams memory p = _defaultJobParams(keccak256("job-exhausted-stake"), 1, _oneVerifier());
        p.totalBudget = 20 * ONE_USDC;
        p.maxPayoutPerSlot = 20 * ONE_USDC;
        p.minWorkerStake = 10 * ONE_USDC;

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        // Exhaust the entire job budget before deadline
        ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("slot-exhaust-all"),
            artifactHash: keccak256("art-exhaust-all"),
            payoutRecipient: stealthWorker,
            amountUsdc: 20 * ONE_USDC,
            expiry: BASE_TIME + 1 hours
        });
        bytes[] memory sigs = new bytes[](1);
        sigs[0] = _signRaw(VERIFIER_PK_1, escrow.digestVerifySlot(receipt));
        escrow.claimSlotPayout(receipt, sigs);
        _assertEq(escrow.getJob(jobId).remainingBudget, 0, "job budget must be exhausted");

        // Workers cannot lock stake on an exhausted job
        vm.prank(honestWorker);
        vm.expectRevert(ForgeEscrow.InsufficientJobBudget.selector);
        escrow.stakeForJob(jobId, keccak256("late-worker-key"));
    }

    // -------------------------------------------------------------------------
    // Fuzz tests: amountUsdc and multi-slot accounting invariants
    // -------------------------------------------------------------------------

    function testFuzz_MultiSlotAccountingInvariant(
        uint256 rawBudget,
        uint256 rawPayout1,
        uint256 rawPayout2,
        uint256 rawPayout3
    ) public {
        // Bound budget to [3 base units, 1_000_000 USDC]
        uint256 totalBudget = 3 + (rawBudget % (1_000_000 * ONE_USDC));
        uint256 maxPayout = totalBudget;

        usdc.mint(sponsor, totalBudget);

        ForgeEscrow.CreateJobParams memory p = ForgeEscrow.CreateJobParams({
            jobSpecHash: keccak256("fuzz-spec"),
            salt: keccak256(abi.encode("fuzz-job", rawBudget, rawPayout1, rawPayout2, rawPayout3)),
            totalBudget: totalBudget,
            maxPayoutPerSlot: maxPayout,
            minWorkerStake: 0,
            deadline: BASE_TIME + 2 hours,
            quorumM: 2,
            verifiers: _threeVerifiers()
        });

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        uint256[3] memory rawPayouts = [rawPayout1, rawPayout2, rawPayout3];
        uint256 cumulativePaid = 0;

        for (uint256 i = 0; i < 3; ++i) {
            ForgeEscrow.Job memory beforeJob = escrow.getJob(jobId);
            if (beforeJob.remainingBudget == 0) break;

            uint256 amount = 1 + (rawPayouts[i] % beforeJob.remainingBudget);
            ForgeEscrow.VerifySlotReceipt memory receipt = ForgeEscrow.VerifySlotReceipt({
                jobId: jobId,
                slotHash: keccak256(abi.encode("fuzz-slot", i)),
                artifactHash: keccak256(abi.encode("fuzz-art", i)),
                payoutRecipient: stealthWorker,
                amountUsdc: amount,
                expiry: BASE_TIME + 1 hours
            });
            bytes[] memory sigs = _signOrderedPair(VERIFIER_PK_1, VERIFIER_PK_2, escrow.digestVerifySlot(receipt));
            escrow.claimSlotPayout(receipt, sigs);

            cumulativePaid += amount;
            ForgeEscrow.Job memory afterJob = escrow.getJob(jobId);

            // Core invariant: paid + remaining == totalBudget at every step
            _assertEq(afterJob.paidBudget, cumulativePaid, "cumulative paid mismatch");
            _assertEq(
                afterJob.paidBudget + afterJob.remainingBudget,
                afterJob.totalBudget,
                "paid + remaining != totalBudget"
            );
            _assertEq(usdc.balanceOf(stealthWorker), cumulativePaid, "stealth balance mismatch");
            _assertEq(usdc.balanceOf(address(escrow)), afterJob.remainingBudget, "escrow balance mismatch");
        }

        // Reclaim exact remainder after grace period and check terminal conservation
        ForgeEscrow.Job memory preReclaim = escrow.getJob(jobId);
        vm.warp(uint256(p.deadline) + uint256(escrow.CLAIM_GRACE_PERIOD()));
        if (preReclaim.remainingBudget > 0) {
            vm.prank(sponsor);
            escrow.reclaimExpiredBudget(jobId);
        }

        ForgeEscrow.Job memory finalJob = escrow.getJob(jobId);
        _assertEq(finalJob.remainingBudget, 0, "final remainingBudget must be 0");
        _assertEq(
            finalJob.paidBudget + finalJob.reclaimedBudget,
            finalJob.totalBudget,
            "paid + reclaimed != totalBudget"
        );
        _assertEq(escrow.totalEscrowedUsdc(), 0, "totalEscrowedUsdc must be 0");
        _assertEq(usdc.balanceOf(address(escrow)), 0, "escrow must hold 0 after full settlement");
    }

    function testFuzz_StakeSlashAndPayoutConservation(
        uint256 rawBudget,
        uint256 rawStake,
        uint256 rawPayout
    ) public {
        uint256 totalBudget = 10 + (rawBudget % (500_000 * ONE_USDC));
        uint256 stakeAmt = 1 + (rawStake % (50_000 * ONE_USDC));

        usdc.mint(sponsor, totalBudget);
        usdc.mint(byzantineWorker, stakeAmt);
        usdc.mint(honestWorker, stakeAmt);

        ForgeEscrow.CreateJobParams memory p = ForgeEscrow.CreateJobParams({
            jobSpecHash: keccak256("fuzz-slash-spec"),
            salt: keccak256(abi.encode("fuzz-slash", rawBudget, rawStake, rawPayout)),
            totalBudget: totalBudget,
            maxPayoutPerSlot: totalBudget,
            minWorkerStake: stakeAmt,
            deadline: BASE_TIME + 2 hours,
            quorumM: 2,
            verifiers: _threeVerifiers()
        });

        vm.prank(sponsor);
        bytes32 jobId = escrow.createJob(p);

        bytes32 byzKey = keccak256("fuzz-byz");
        bytes32 honKey = keccak256("fuzz-hon");
        vm.prank(byzantineWorker);
        escrow.stakeForJob(jobId, byzKey);
        vm.prank(honestWorker);
        escrow.stakeForJob(jobId, honKey);

        // Slash Byzantine worker to slashSink (never job.remainingBudget)
        ForgeEscrow.SlashWorkerReceipt memory sr = ForgeEscrow.SlashWorkerReceipt({
            jobId: jobId,
            workerKeyHash: byzKey,
            evidenceHash: keccak256(abi.encode("fuzz-ev", rawStake)),
            expiry: BASE_TIME + 1 hours
        });
        uint256 sinkBefore = usdc.balanceOf(slashSink);
        escrow.slashByzantineWorker(sr, _signOrderedPair(VERIFIER_PK_1, VERIFIER_PK_3, escrow.digestSlashWorker(sr)));
        _assertEq(usdc.balanceOf(slashSink) - sinkBefore, stakeAmt, "slashSink balance mismatch");

        // Pay out a fuzz-bounded slot strictly from totalBudget
        uint256 avail = escrow.getJob(jobId).remainingBudget;
        _assertEq(avail, totalBudget, "remainingBudget must remain totalBudget after slash");
        uint256 payout = 1 + (rawPayout % avail);
        ForgeEscrow.VerifySlotReceipt memory vr = ForgeEscrow.VerifySlotReceipt({
            jobId: jobId,
            slotHash: keccak256("fuzz-slot-post-slash"),
            artifactHash: keccak256("fuzz-art-post-slash"),
            payoutRecipient: stealthWorker,
            amountUsdc: payout,
            expiry: BASE_TIME + 1 hours
        });
        escrow.claimSlotPayout(vr, _signOrderedPair(VERIFIER_PK_2, VERIFIER_PK_3, escrow.digestVerifySlot(vr)));

        // Honest worker unstakes and sponsor reclaims after deadline + CLAIM_GRACE_PERIOD
        vm.warp(uint256(p.deadline) + uint256(escrow.CLAIM_GRACE_PERIOD()));
        vm.prank(honestWorker);
        escrow.unstakeAfterJob(jobId, honKey);

        if (escrow.getJob(jobId).remainingBudget > 0) {
            vm.prank(sponsor);
            escrow.reclaimExpiredBudget(jobId);
        }

        ForgeEscrow.Job memory j = escrow.getJob(jobId);
        _assertEq(
            j.paidBudget + j.remainingBudget + j.reclaimedBudget,
            j.totalBudget,
            "job budget conservation invariant violated"
        );
        _assertEq(j.slashedBudget, stakeAmt, "slashedBudget mismatch");
        _assertEq(escrow.totalEscrowedUsdc(), 0, "totalEscrowedUsdc must be 0");
        _assertEq(escrow.totalStakedUsdc(), 0, "totalStakedUsdc must be 0");
        _assertEq(usdc.balanceOf(address(escrow)), 0, "contract must retain zero stranded USDC");
    }
}

contract SelfSinkDeployerProbe {
    function deploy(address usdc_, address owner_, address slashSink_) external returns (ForgeEscrow) {
        return new ForgeEscrow(usdc_, owner_, slashSink_);
    }
}
