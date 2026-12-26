// Streams from a compiled bindings/c/fake_engine.c through Tensorfold.swift. test_bindings_contract.py runs it.
import Foundation

struct Mine: Error {}

func fail(_ why: String, line: UInt) -> Never {
    print("line \(line): \(why)")
    exit(1)
}

func expect<T: Equatable>(_ found: T, _ wanted: T, line: UInt = #line) {
    if found != wanted { fail("found \(found), wanted \(wanted)", line: line) }
}

func expectError(_ wanted: TensorfoldError, line: UInt = #line, _ body: () throws -> Void) {
    do {
        try body()
    } catch {
        return expect(error as? TensorfoldError, wanted, line: line)
    }
    fail("no error, wanted \(wanted)", line: line)
}

@main struct Checks {
    static func main() async throws {
        let engine = try Engine(model: "/model")
        expect([engine.backend, engine.device, engine.arch], ["fake", "Fake GPU", "script"])
        expect(engine.hasVision, false)
        try replies(engine)
        try options(engine)
        failures(engine)
        try await streams(engine)
        splitCharacters()
        print("the Swift check passed")
    }

    static func replies(_ engine: Engine) throws {
        let reply = try engine.generate("Hi")
        expect(reply.tokens.map(\.id), [101, 4_294_967_295, 7, 8, 9, 10, 11, 12])
        expect(reply.tokens.map(\.text), ["Hello", ", ", "", "\u{1F600}", "", "\0", " w", "\u{F6}rld"])
        expect(reply.text, "Hello, \u{1F600}\0 w\u{F6}rld")
        expect(reply.bytes, Array(reply.text.utf8))

        let stopped = try engine.generate("Hi") { $0.id != 7 }
        expect(stopped.tokens.map(\.id), [101, 4_294_967_295, 7])
        expect(stopped.stats.completionTokens, 3)

        do {
            try engine.generate("Hi") { token in
                if token.id == 7 { throw Mine() }
                return true
            }
            fail("onToken's own error was lost", line: #line)
        } catch is Mine {}
        expect(try engine.generate("Hi"), reply)
    }

    /// The C side prints what it received, so a field at the wrong offset or of the wrong type shows here.
    static func options(_ engine: Engine) throws {
        let set = Options(
            maxTokens: 11, temperature: 0.5, topP: 0.25, topK: 12, minP: 0.125, seed: .max,
            enableThinking: true, useChatTemplate: false, stopOnEos: true,
            repetitionPenalty: 1.5, frequencyPenalty: -0.75, presencePenalty: 2
        )
        let reply = try engine.generate("options", options: set)
        expect(reply.text, "11 0.5 0.25 12 0.125 18446744073709551615 1 0 1 0 1.5 -0.75 2 0")
        expect(try engine.generate("options").text, "256 0 1 0 0 42 0 0 1 0 1 0 0 0")
        let stats = reply.stats
        expect([stats.promptTokens, stats.completionTokens, stats.rounds], [7, 1, 3])
        expect([stats.draftsAccepted, stats.draftsProposed, stats.cachedTokens], [4, 5, 6])
        expect([stats.prefillMs, stats.decodeMs, stats.totalMs, stats.tokPerSec], [7.5, 8.5, 9.5, 250.25])
    }

    static func failures(_ engine: Engine) {
        expectError(.generate(.noPrompt, "another failure")) { try engine.generate("") }
        expectError(.generate(.badOption, "another failure")) {
            try engine.generate("Hi", options: Options(topP: 0))
        }
        expectError(.generate(.noVision, "another failure")) {
            try engine.generate("Hi", images: ["/image.png", "/image.png"])
        }
        expectError(.generate(.badImage, "another failure")) {
            try engine.generate("Hi", images: ["/image.png", "/other.png"])
        }
        var calls = 0
        expectError(.generate(.engineFailed, "the engine failed")) {
            try engine.generate("fail") { _ in
                calls += 1
                return true
            }
        }
        expect(calls, 2)
        expectError(.reentrant) {
            try engine.generate("Hi") { _ in
                try engine.generate("Hi")
                return true
            }
        }
        expectError(.open("FileNotFound")) { _ = try Engine(model: "/missing") }
        expectError(.path("a\0b")) { _ = try Engine(model: "a\0b") }
    }

    static func streams(_ engine: Engine) async throws {
        let reply = try engine.generate("Hi")
        var tokens: [Token] = []
        for try await token in engine.stream("Hi") { tokens.append(token) }
        expect(tokens, reply.tokens)

        // One reply at a time: each `generate` below would hang if the stop before it did not work.
        let endless = engine.stream("forever", options: Options(maxTokens: .max))
        for _ in 1...2 {
            for try await token in endless where token.id == 12 { break }
            expect(try engine.generate("Hi"), reply)
        }
        let task = Task { for try await _ in endless {} }
        task.cancel()
        _ = await task.result
        expect(try engine.generate("Hi"), reply)

        tokens = []
        do {
            for try await token in engine.stream("fail") { tokens.append(token) }
            fail("the stream lost its error", line: #line)
        } catch {
            expect(error as? TensorfoldError, .generate(.engineFailed, "the engine failed"))
        }
        expect(tokens.count, 2)
    }

    static func splitCharacters() {
        var utf8 = Utf8Stream()
        let odd: [[UInt8]] = [[0xEF, 0xBB], [0xBF, 0x61], [0xFF], [0xE2, 0x82], [0x62]]
        expect(odd.map { utf8.push($0) }, ["", "\u{FEFF}a", "\u{FFFD}", "", "\u{FFFD}b"])
    }
}
