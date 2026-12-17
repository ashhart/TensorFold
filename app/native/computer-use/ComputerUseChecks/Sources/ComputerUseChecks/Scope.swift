import Foundation
#if canImport(CoreGraphics)
import CoreGraphics
#endif

func wrongAppError() -> HelperError {
    HelperError("wrong_app", "That target is outside the app this action was approved for.")
}

// Whether a pointer action lands in the approved app: its element is hit there, or its window is the topmost one.
func pointIsInApp(_ app: pid_t, hit: pid_t?, top: pid_t?) -> Bool {
    hit == app || top == app
}

// Whether keys reach the approved app: it is frontmost, and keyboard focus is not in another process's panel.
func keysStayInApp(_ app: pid_t, front: pid_t, focusedApp: pid_t?) -> Bool {
    front == app && (focusedApp == nil || focusedApp == app)
}

// System shortcuts that bypass the front app: Spotlight, app switcher, screen capture, lock, log out.
func isSystemShortcut(_ combo: KeyCombo) -> Bool {
    let flags = combo.flags
    let cmd = flags.contains(.maskCommand)
    switch combo.keyCode {
    case 48, 49: return cmd // tab, space
    case 20, 21, 22, 23: return cmd && flags.contains(.maskShift) // 3, 4, 6, 5
    case 12: return cmd && (flags.contains(.maskControl) || flags.contains(.maskShift)) // q
    case 53: return cmd && flags.contains(.maskAlternate) // escape
    case 123, 124, 125, 126: return flags.contains(.maskControl) // the arrows
    default: return false
    }
}
