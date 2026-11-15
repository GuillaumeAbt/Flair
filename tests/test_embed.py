import numpy as np
from PIL import Image

from flair.features import embed
from flair.ingest import store


class FakeEncoder:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def encode(self, images):
        self.calls += len(images)
        # Vector determined by the colour: red → (1, 0), blue → (0, 1).
        return np.array([[im.getpixel((0, 0))[0] / 255, im.getpixel((0, 0))[2] / 255] for im in images])


def setup(tmp_path):
    conn = store.connect(tmp_path / "v.sqlite")
    (tmp_path / "img").mkdir()
    rows = [(1, 0, (255, 0, 0)), (1, 1, (0, 0, 255)), (2, 0, (255, 0, 0)), (3, 0, None)]
    for listing_id, pos, color in rows:
        path = f"{listing_id}_{pos}.png"
        if color:
            Image.new("RGB", (4, 4), color).save(tmp_path / "img" / path)
        else:
            (tmp_path / "img" / path).write_bytes(b"pas une image")
        conn.execute(
            "INSERT INTO item_photos (source, listing_id, position, url, path) VALUES ('t', ?, ?, '', ?)",
            (listing_id, pos, path),
        )
    conn.commit()
    return conn, embed.connect(tmp_path / "e.sqlite")


def test_encodes_once_and_resumes(tmp_path):
    conn, emb = setup(tmp_path)
    enc = FakeEncoder()
    stats = embed.run(conn, emb, enc, tmp_path / "img", "t", batch=2)
    assert stats["photos"] == 3 and stats["skipped"] == 1  # unreadable photo ignored
    embed.run(conn, emb, enc, tmp_path / "img", "t")
    assert enc.calls == 3  # already in cache


def test_listing_vector_is_normalized_mean(tmp_path):
    conn, emb = setup(tmp_path)
    embed.run(conn, emb, FakeEncoder(), tmp_path / "img", "t")
    ids, mat = embed.listing_vectors(emb, "t", "fake", [2, 1, 3])
    assert ids == [2, 1]  # listing 3 has no encoded photo
    np.testing.assert_allclose(mat[0], [1, 0], atol=1e-3)
    np.testing.assert_allclose(mat[1], [2**-0.5, 2**-0.5], atol=1e-3)
    _, cover = embed.listing_vectors(emb, "t", "fake", [1], cover=True)
    np.testing.assert_allclose(cover[0], [1, 0], atol=1e-3)  # first photo only
