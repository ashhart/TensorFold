"""kvdconv.py - the dedup window's conversation, built deterministically from (WORDS, SEED).

  kvdconv.py init CONVDIR WORDS SEED       writes convcfg.json and h0.json
  kvdconv.py msgs CONVDIR TURN OUT         writes the messages list for one turn from h<TURN-1>.json

Turns 1 and 2 carry a short instruction; turns 3, 4 and 5 carry a distinct passage of PASSAGE words plus a short
instruction (the window-5 conversation, so its measured shape is reproduced); turns 6 to 10 each ask for a
deterministic count, turns 6 and 9 for 320 greedy tokens (the strong exactness pairs) and the rest for 32, so an
append whose PREVIOUS reply is short stays inside the 256-token min_gap (the dedup's case) and turn 10, after turn
9's 320-token reply, is the boundary case outside it. The history is each arm's own recorded reply (kvdreq.py).
"""
import json, os, sys

W1 = "the quick brown fox jumps over the lazy dog beside the river at dawn".split()
W2 = "pine ridge harbour lantern gravel meadow thistle copper willow cinder marble".split()
BASE_WORDS = 100000
PASSAGE = 1200


def base(seed, words=BASE_WORDS):
    off = seed % len(W1)
    ws = W1[off:] + W1[:off]
    return " ".join(ws[i % len(ws)] for i in range(words)) + " End of the reference material."


def passage(seed, turn, words):
    off = (seed + 3 * turn) % len(W2)
    ws = W2[off:] + W2[:off]
    body = " ".join(ws[i % len(ws)] for i in range(words))
    return "Passage %d, first version. %s" % (turn, body)


def user_text(turn):
    if turn <= 2:
        return "Turn %d. In one short sentence, say what the reference material is about." % turn
    if turn <= 5:
        return passage(0, turn, PASSAGE) + " Turn %d. Summarise the passage above in one short sentence." % turn
    if turn == 6:
        return "Turn 6. Reply with OK, then count from 1 to 400, one number per line."
    if turn == 7:
        return "Turn 7. Reply with OK, then count from 401 to 800, one number per line."
    if turn == 8:
        return "Turn 8. Reply with OK, then count from 801 to 1200, one number per line."
    if turn == 9:
        return "Turn 9. Reply with OK, then count from 1201 to 1600, one number per line."
    return "Turn 10. Reply with OK, then count from 1601 to 2000, one number per line."


def load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def main(argv):
    sub = argv[1]
    if sub == "init":
        convdir, words, seed = argv[2], int(argv[3]), int(argv[4])
        os.makedirs(convdir, exist_ok=True)
        os.makedirs(os.path.join(convdir, "msgs"), exist_ok=True)
        json.dump({"words": words, "seed": seed}, open(os.path.join(convdir, "convcfg.json"), "w"))
        msgs = [{"role": "system", "content": base(seed, words)}]
        json.dump({"messages": msgs, "turn": 0}, open(os.path.join(convdir, "h0.json"), "w"))
        print("INIT", convdir, "system_tokens_est", words)
        return 0
    if sub == "msgs":
        convdir, turn, out = argv[2], int(argv[3]), argv[4]
        prev = load(os.path.join(convdir, "h%d.json" % (turn - 1)), {})
        if not prev.get("messages"):
            print("NO-HISTORY", os.path.join(convdir, "h%d.json" % (turn - 1)))
            return 4
        msgs = [dict(m) for m in prev["messages"]]
        text = user_text(turn)
        msgs.append({"role": "user", "content": text})
        parent = os.path.dirname(out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        json.dump({"messages": msgs, "turn": turn, "user_tokens_est": len(text.split())}, open(out, "w"))
        print("MSGS", out, "turn", turn, "messages", len(msgs), "user_words", len(text.split()))
        return 0
    print("unknown subcommand", sub)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
