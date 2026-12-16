"""An SVG logo with an event handler is refused however the handler is set off from what comes before it."""

import base64

import pytest

from tensorfold_web import brands


def _svg(body: bytes) -> dict:
    return {"label": "Example", "kind": "model", "words": ["example"],
            "logo": "data:image/svg+xml;base64," + base64.b64encode(body).decode()}


@pytest.mark.parametrize("body", [
    b"<svg/onload=alert(1)>",
    b'<svg viewBox="0 0 1 1"/onload="alert(1)"/>',
    b'<svg><rect width="1"onclick="alert(1)"/></svg>',
    b"<svg><rect width='1'onmouseover='alert(1)'/></svg>",
    b'<svg onload="alert(1)"/>',
    b'<svg>\n<rect\tONCLICK = "alert(1)"/></svg>',
])
def test_an_svg_logo_with_a_handler_is_refused(tmp_path, body):
    with pytest.raises(brands.Invalid, match="script"):
        brands.Brands(tmp_path / "brands.json").save("example", _svg(body))


def test_a_plain_svg_logo_is_still_kept(tmp_path):
    body = (b'<svg viewBox="0 0 10 10"><title>one</title>'
            b'<path d="M0 0h10v10z" fill="#0a0"/><text x="1" y="9">Online</text></svg>')
    kept = brands.Brands(tmp_path / "brands.json").save("example", _svg(body))
    assert kept["logo"].startswith("data:image/svg+xml;base64,")
