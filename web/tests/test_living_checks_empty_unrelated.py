import json

from tensorfold_web import living
from tensorfold_web import living_checks as checks


def copy(home):
    root = living.root() / "sample"
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    return "sample"


def test_an_explicit_empty_unrelated_list_survives_save_and_reload(home):
    name = copy(home)
    saved = checks.set_own(name, [{"q": "A custom question?"}], [])
    assert saved["unrelated"] == []
    assert checks.check_set(name)["unrelated"] == []
    assert json.loads(checks._set_path(name).read_text())["unrelated"] == []


def test_check_run_sends_only_the_questions_the_user_kept(home):
    name = copy(home)
    checks.set_own(name, [{"q": "A custom question?"}], [])

    class Target:
        def __init__(self):
            self.messages = []

        def chat(self, messages, **kwargs):
            self.messages.append(messages)
            return "An answer."

    target = Target()
    result = checks.run(target, name, "custom questions", thinking=False)
    assert [row["q"] for row in result["rows"]] == ["A custom question?"]
    assert target.messages == [[{"role": "user", "content": "A custom question?"}]]


def test_omitting_unrelated_questions_still_uses_the_defaults(home):
    name = copy(home)
    assert checks.set_own(name, [])["unrelated"] == checks.UNRELATED
