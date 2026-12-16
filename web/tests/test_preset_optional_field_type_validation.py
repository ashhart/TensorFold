import pytest

from tensorfold_web import conversations


@pytest.mark.parametrize("field,value", [("system", False), ("system", 0), ("system", []), ("system", {}),
                                         ("stop", False), ("stop", 0), ("stop", ""), ("stop", {})])
def test_invalid_optional_fields_have_validation_errors(tmp_path, field, value):
    store = conversations.Conversations(tmp_path / "chat.sqlite")
    store.save_preset({"name": "Kept", "temperature": 0.5})
    with pytest.raises(ValueError, match=field):
        store.save_preset({"name": "Rejected", field: value})
    assert [p["name"] for p in store.presets()] == ["Kept"]


@pytest.mark.parametrize("fields,system,stop", [({}, "", []), ({"system": None, "stop": None}, "", []),
                                               ({"system": "", "stop": []}, "", []),
                                               ({"system": "Be brief", "stop": ["END"]}, "Be brief", ["END"])])
def test_valid_optional_fields_remain_normalized(tmp_path, fields, system, stop):
    store = conversations.Conversations(tmp_path / "chat.sqlite")
    result = store.save_preset({"name": "Control", **fields})
    assert result["system"] == system and result["stop"] == stop
    assert store.presets()[0] == result
