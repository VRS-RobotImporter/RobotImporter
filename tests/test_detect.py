import numpy as np
import pytest
from robots import model

from robot_importer.detect import LayoutError, find_candidates, find_drive_wheels, make_layout, make_spec, name_wheels


def layout(**kw):
    m = model(**kw)
    return m, make_layout(m, find_drive_wheels(find_candidates(m)))


@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("offset", [(0, 0, 0), (.7, -.4, .3)])
def test_finds_wheels(grouped, offset):
    m, l = layout(grouped=grouped, offset=offset)
    assert len(l.wheels) == 4 and all(len(w.parts) == 12 for w in l.wheels)
    assert l.fronts() == ["+Y", "-Y"] and l.ups() == ["+Z", "-Z"]


@pytest.mark.parametrize("up", [1, -1])
def test_up_from_rollers(up):
    _, l = layout(up=up)
    assert l.up == ("+Z" if up == 1 else "-Z") and "X" in l.why and not l.warnings


@pytest.mark.parametrize("up", [1, -1])
def test_body_beats_rollers_and_warns(up):
    _, l = layout(up=up, tall=.3, x_pattern=False)
    assert l.up == ("+Z" if up == 1 else "-Z") and l.warnings


def test_names_and_spec():
    m, l = layout()
    w = name_wheels(l, "+Z", "+Y")  # facing +Y with +Z up, left is -X
    assert w["front left"].center[0] < 0 < w["front left"].center[1]
    assert w["back right"].center[0] > 0 > w["back right"].center[1]
    assert name_wheels(l, "+Z", "-Y")["front left"] is w["back right"]
    spec = make_spec(m, l, "+Z", "+Y")
    assert {j["name"]: j["axis"] for j in spec["joints"]}["wheel front left"] == "-X"
    with pytest.raises(LayoutError): make_spec(m, l, "+Z", "+X")
    with pytest.raises(LayoutError, match="Front must be"): make_spec(m, l, "+Z", "+Z")  # front along up


def test_wrong_wheel_count():
    m = model(); ws = find_drive_wheels(find_candidates(m))
    with pytest.raises(LayoutError, match="3 picked"): make_layout(m, ws[:3])


def test_no_wheels():
    m = model(); keep = m.part == m.names.index("frame.1")
    m = type(m)(m.names, m.parents, m.verts, m.tris[keep], m.part[keep], m.root)
    assert find_drive_wheels(find_candidates(m)) == []


def test_two_plain_and_two_wider_wheels():
    """Plain wheels in front and omni wheels behind: the same size, but not the same width."""
    import numpy as np
    from robot_importer.detect import Wheel, find_drive_wheels
    ws = [Wheel((i,), frozenset([i]), np.array([x, y, .05]), 0, .1, .025 if y > 0 else .039, False) for i, (x, y) in enumerate([(-.16, .14), (.16, .14), (-.17, -.14), (.17, -.14)])]
    assert len(find_drive_wheels(ws)) == 4
    ws[0].width = .09; assert find_drive_wheels(ws) == []
