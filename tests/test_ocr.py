import sys

import pytest
from PIL import Image, ImageDraw, ImageFont

from flair.extract import ocr
from flair.ingest import store


def test_pending_record_and_text(tmp_path):
    conn = store.connect(":memory:")
    conn.executemany(
        "INSERT INTO item_photos (source, listing_id, position, url, path) VALUES ('s', ?, ?, 'u', ?)",
        [(1, 0, "1/00.avif"), (1, 1, "1/01.avif"), (2, 0, None)],
    )
    assert store.pending_ocr(conn, "s", [1, 2]) == [(1, 0, "1/00.avif"), (1, 1, "1/01.avif")]
    store.record_ocr(conn, "s", 1, 0, "accurate", "", 80)
    store.record_ocr(conn, "s", 1, 1, "accurate", "MADE IN ENGLAND", 90)
    assert store.pending_ocr(conn, "s", [1]) == []
    assert store.ocr_text(conn, "s", 1) == "MADE IN ENGLAND"


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision")
def test_reads_label_text(tmp_path):
    pytest.importorskip("ocrmac", reason="Apple OCR: macOS with the `mlx` extra")
    im = Image.new("RGB", (600, 300), "white")
    ImageDraw.Draw(im).text((40, 110), "MADE IN ENGLAND", fill="black", font=ImageFont.load_default(size=48))
    path = tmp_path / "label.png"
    im.save(path)
    assert "MADE IN ENGLAND" in ocr.read_text(path).upper()


def test_label_crop_keeps_the_text_zone_with_a_margin(tmp_path):
    path = tmp_path / "p.jpg"
    Image.new("RGB", (1000, 1000), "white").save(path)
    crop = ocr.label_crop(path, [("BARBOUR", (0.4, 0.4, 0.2, 0.1))])  # origin at the bottom left, like Apple Vision
    assert crop.size == (400, 300)  # margin: half the area, at least 10% of the photo
