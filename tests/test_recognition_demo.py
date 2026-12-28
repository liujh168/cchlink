import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import recognition_demo as demo
from scripts.capture_qqchess_fen import fen_to_layout
from src.recognition import theone
from src.standard_board import STANDARD_INITIAL_FEN, rotate_layout

FEN = "4k4/9/9/9/2p6/9/9/9/9/R3K4"
SYMBOLS = "....k...." + "." * 27 + "..p......" + "." * 36 + "R...K...."
CORNERS = np.float32([[50, 50], [400, 50], [400, 450], [50, 450]])


@pytest.fixture
def photo(monkeypatch):
    # 直接检查重绘前的棋子和校正图像，不依赖字体、JPEG 压缩或模型权重。
    monkeypatch.setattr(demo, "render_board", lambda layout, scale: layout)
    monkeypatch.setattr(demo, "image_url", lambda image: image)
    image = np.zeros((500, 450, 3), dtype=np.uint8)
    image[:100, :100] = [0, 180, 0]
    return image


def check_board(payload, orientation):
    assert payload["orientation"] == orientation
    assert payload["fen"] == FEN
    assert payload["symbols"] == SYMBOLS
    expected = fen_to_layout(FEN)
    if orientation == "red_top":
        assert payload["image_symbols"] == SYMBOLS[::-1]
        assert payload["layout"] == rotate_layout(expected)
    else:
        assert payload["image_symbols"] == SYMBOLS
        assert payload["layout"] == expected
    assert payload["rectified"][10, 10, 1] == 180


@pytest.mark.parametrize("orientation", ["red_bottom", "red_top", "unknown"])
def test_cchlink_uses_final_fen_and_restores_photo_order(photo, orientation):
    result = SimpleNamespace(
        fen=FEN,
        orientation=orientation,
        row_positions=list(range(20, 500, 50)),
        col_positions=list(range(24, 450, 50)),
        corners=CORNERS,
        board_confidence=0.9,
        grid_confidence=0.8,
        warnings=[],
    )
    payload = demo.recognize(photo, SimpleNamespace(analyze=lambda image: result))
    check_board(payload, orientation)
    first = (payload["grid"]["rows"][0], payload["grid"]["cols"][0])
    assert first == ((29, 25) if orientation == "red_top" else (20, 24))


@pytest.mark.parametrize("red_top", [True, False])
def test_rebuilt_opening_corrects_bad_orientation_without_changing_fen(photo, red_top):
    # 在开局的各路放置分散的红字，模拟倾斜拍摄时模型认错了将帅。
    for x in range(25, 450, 50):
        photo[20:40, x - 6 : x + 6] = [180, 30, 30]
    if not red_top:
        photo = photo[::-1, ::-1].copy()
    result = SimpleNamespace(
        fen=STANDARD_INITIAL_FEN,
        orientation="red_bottom" if red_top else "red_top",
        corrections=[None] * 32,
        row_positions=list(range(25, 500, 50)),
        col_positions=list(range(25, 450, 50)),
        corners=np.float32([[0, 0], [449, 0], [449, 499], [0, 499]]),
        board_confidence=0.5,
        grid_confidence=0.5,
        warnings=[],
    )
    payload = demo.recognize(photo, SimpleNamespace(analyze=lambda image: result))
    assert payload["orientation"] == ("red_top" if red_top else "red_bottom")
    assert payload["fen"] == STANDARD_INITIAL_FEN
    assert payload["image_symbols"][0] == ("R" if red_top else "r")
    assert payload["grid"]["rows"][0] == (25 if red_top else 24)


def test_opening_orientation_ignores_red_background_or_local_marks(photo):
    result = SimpleNamespace(
        fen=STANDARD_INITIAL_FEN, orientation="red_bottom", corrections=[None] * 32
    )
    photo[:80, :100] = [180, 20, 15]
    assert demo.photo_orientation(result, photo) == "red_bottom"
    photo[:250] = [180, 20, 15]
    assert demo.photo_orientation(result, photo) == "red_bottom"
    photo[10:] = 0
    assert demo.photo_orientation(result, photo) == "red_bottom"
    photo[20:45, ::4] = [180, 20, 15]
    result.corrections = []
    assert demo.photo_orientation(result, photo) == "red_bottom"


def fake_theone(monkeypatch, image_symbols, inverted):
    # 保留真实的透视变换和方向规范化，仅替换四角定位和模型分数。
    model = theone.TheOne.__new__(theone.TheOne)
    model.layout = None
    corners = np.roll(CORNERS, 2, axis=0) if inverted else CORNERS
    monkeypatch.setattr(model, "locate", lambda image: corners)
    raw = image_symbols[::-1] if inverted else image_symbols
    scores = np.array(list(raw))[:, None] == theone.LABELS
    monkeypatch.setattr(theone, "_infer", lambda session, crop: (scores,))
    return model


@pytest.mark.parametrize("orientation", ["red_bottom", "red_top"])
@pytest.mark.parametrize("inverted", [False, True])
def test_theone_accounts_for_both_corner_order_and_fen_rotation(
    photo, monkeypatch, orientation, inverted
):
    symbols = SYMBOLS[::-1] if orientation == "red_top" else SYMBOLS
    model = fake_theone(monkeypatch, symbols, inverted)
    check_board(demo.recognize_theone(photo, model), orientation)


def test_theone_unknown_orientation_keeps_photo_order(photo, monkeypatch):
    symbols = "R" + "." * 89
    model = fake_theone(monkeypatch, symbols, inverted=True)
    payload = demo.recognize_theone(photo, model)
    assert payload["orientation"] == "unknown"
    assert payload["image_symbols"] == symbols
    assert payload["symbols"] == symbols[::-1]
    assert payload["layout"][0][0] == "红俥"


def test_theone_unresolved_point_is_marked_in_photo_coordinates(photo, monkeypatch):
    symbols = SYMBOLS[::-1][:-1] + "x"
    model = fake_theone(monkeypatch, symbols, inverted=True)
    payload = demo.recognize_theone(photo, model)
    assert payload["orientation"] == "red_top"
    assert payload["fen"] == ""
    assert payload["image_symbols"] == symbols
    assert payload["symbols"] == symbols[::-1]
    mark = np.argwhere(payload["layout"][:, :, 0] == 220)
    assert np.allclose(mark.mean(axis=0), [450, 400], atol=2)
    center = [payload["grid"]["rows"][9], payload["grid"]["cols"][8]]
    assert np.allclose(mark.mean(axis=0), center, atol=1)
    assert not payload["rectified"][:, :, 0].any()


def request(raw):
    """通过 HTTP 处理器的文件接口测试路由，无需监听端口。"""
    output = bytearray()
    connection = SimpleNamespace(makefile=lambda *args: io.BytesIO(raw), sendall=output.extend)
    demo.handler_for(None)(connection, ("127.0.0.1", 0), None)
    headers, body = bytes(output).split(b"\r\n\r\n", 1)
    return int(headers.split()[1]), headers, body


@pytest.mark.parametrize(
    ("path", "mime"),
    [
        ("/", "text/html"),
        ("/recognition_demo.css", "text/css"),
        ("/recognition_demo.js?v=1", "text/javascript"),
        ("/board_state.js", "text/javascript"),
    ],
)
def test_serves_demo_assets(path, mime):
    status, headers, body = request(f"GET {path} HTTP/1.0\r\n\r\n".encode())
    assert status == 200
    assert f"Content-Type: {mime}".encode() in headers
    assert body


def test_get_routes_are_restricted():
    assert request(b"GET /favicon.ico HTTP/1.0\r\n\r\n")[::2] == (204, b"")
    for path in ["/recognition_demo.py", "/../README.md", "/sample/999"]:
        assert request(f"GET {path} HTTP/1.0\r\n\r\n".encode())[0] == 404


def test_bad_image_returns_json():
    status, _, body = request(b"POST /recognize HTTP/1.0\r\nContent-Length: 3\r\n\r\nbad")
    assert status == 400
    assert json.loads(body)["error"]
