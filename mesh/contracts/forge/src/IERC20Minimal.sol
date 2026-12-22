// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.24;

interface IERC20Minimal {
    function balanceOf(address account) external view returns (uint256);
    function allowance(address owner, address spender) external view returns (uint256);
    function transfer(address to, uint256 amount) external returns (bool);
    function transferFrom(address from, address to, uint256 amount) external returns (bool);
}

library SafeERC20Minimal {
    error TokenHasNoCode();
    error SafeTransferFailed();
    error SafeTransferFromFailed();
    error UnexpectedTransferAmount();

    function safeTransfer(IERC20Minimal token, address to, uint256 amount) internal {
        if (address(token).code.length == 0) revert TokenHasNoCode();
        (bool ok, bytes memory ret) = address(token).call(
            abi.encodeWithSelector(IERC20Minimal.transfer.selector, to, amount)
        );
        if (!ok || !_checkOptionalBoolReturn(ret)) {
            revert SafeTransferFailed();
        }
    }

    function safeTransferFromExact(
        IERC20Minimal token,
        address from,
        address to,
        uint256 amount
    ) internal {
        if (address(token).code.length == 0) revert TokenHasNoCode();
        uint256 balanceBefore = token.balanceOf(to);
        (bool ok, bytes memory ret) = address(token).call(
            abi.encodeWithSelector(IERC20Minimal.transferFrom.selector, from, to, amount)
        );
        if (!ok || !_checkOptionalBoolReturn(ret)) {
            revert SafeTransferFromFailed();
        }
        uint256 balanceAfter = token.balanceOf(to);
        if (balanceAfter < balanceBefore || balanceAfter - balanceBefore != amount) {
            revert UnexpectedTransferAmount();
        }
    }

    function _checkOptionalBoolReturn(bytes memory ret) private pure returns (bool) {
        if (ret.length == 0) return true;
        if (ret.length != 32) return false;
        return abi.decode(ret, (bool));
    }
}
