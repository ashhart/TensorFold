import Foundation
import Testing
@testable import ComputerUseChecks

struct ScopeTests {
    @Test func inputCommandsNameTheApprovedApp() {
        let lines = [
            #"{"id":1,"cmd":"click","x":10,"y":20}"#, #"{"id":1,"cmd":"click","element":4}"#, #"{"id":1,"cmd":"move","x":1,"y":2}"#,
            #"{"id":1,"cmd":"scroll","dy":3}"#, #"{"id":1,"cmd":"drag","from":{"x":1,"y":2},"to":{"x":3,"y":4}}"#,
            #"{"id":1,"cmd":"type","text":"hi"}"#, #"{"id":1,"cmd":"key","keys":"a"}"#,
        ]
        for line in lines {
            #expect(failureCode(line) == "bad_request", "\(line.prefix(40)) is refused without the approved app")
            let named = line.replacingOccurrences(of: #""id":1,"#, with: #""id":1,"pid":4242,"#)
            #expect(parseRequest(named).app == 4242 && parsedCommand(named) != nil, "\(line.prefix(40)) reads pid")
            for bad in ["0", "-3", "1.5", #""7""#, "true", "4294967296"] {
                let wrong = line.replacingOccurrences(of: #""id":1,"#, with: "\"id\":1,\"pid\":\(bad),")
                #expect(failureCode(wrong) == "bad_request", "pid \(bad) is refused")
            }
        }
        #expect(parseRequest(#"{"id":1,"cmd":"apps"}"#).app == nil, "other commands carry no app")
    }

    @Test func pointerAndKeysStayInsideTheApprovedApp() {
        // own element or topmost window: a window, its menu bar titles, or a helper view inside its window
        #expect(pointIsInApp(7, hit: 7, top: 7) && pointIsInApp(7, hit: 7, top: nil) && pointIsInApp(7, hit: 7, top: 99))
        #expect(pointIsInApp(7, hit: nil, top: 7) && pointIsInApp(7, hit: 55, top: 7))
        // another app's window, the Dock, the desktop, a menu bar extra, or nothing known
        #expect(!pointIsInApp(7, hit: 9, top: 9) && !pointIsInApp(7, hit: nil, top: 9) && !pointIsInApp(7, hit: 9, top: nil))
        #expect(!pointIsInApp(7, hit: nil, top: nil))
        #expect(keysStayInApp(7, front: 7, focusedApp: 7) && keysStayInApp(7, front: 7, focusedApp: nil))
        // another app in front, or a panel such as Spotlight holding the keyboard over the approved app
        #expect(!keysStayInApp(7, front: 9, focusedApp: 9) && !keysStayInApp(7, front: 7, focusedApp: 12))
        #expect(wrongAppError().code == "wrong_app")
    }

    @Test func systemShortcutsAreTold() throws {
        let system = [
            "cmd+space", "cmd+opt+space", "cmd+tab", "cmd+shift+tab", "cmd+shift+3", "cmd+shift+4", "cmd+shift+5", "cmd+shift+6",
            "ctrl+cmd+shift+4", "ctrl+cmd+q", "cmd+shift+q", "cmd+opt+shift+q", "cmd+opt+esc", "ctrl+up", "ctrl+down", "ctrl+left", "ctrl+right",
        ]
        for keys in system { #expect(isSystemShortcut(try parseKeyCombo(keys)), "\(keys) is the system's") }
        let own = ["cmd+q", "cmd+w", "space", "tab", "shift+tab", "ctrl+space", "cmd+3", "escape", "cmd+left", "opt+left", "up", "cmd+shift+t", "ctrl+a", "cmd+opt+q"]
        for keys in own { #expect(!isSystemShortcut(try parseKeyCombo(keys)), "\(keys) is the app's") }
    }
}
