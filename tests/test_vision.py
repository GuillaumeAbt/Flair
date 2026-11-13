import numpy as np

from flair.extract.labels import weak
from flair.extract.rules import ListingText
from flair.features.vision import SCOPE_PROMPTS, ZeroShot, fuse, in_scope, train_head, train_wear
from flair.schema import GarmentType, JacketAttributes, Material


def test_weak_labels_keep_their_origin():
    assert weak(ListingText(1, "Barbour", "Barbour Bedale"))["garment_type"] == (GarmentType.FIELD_JACKET, "model")
    assert weak(ListingText(1, "Barbour", "Barbour Steppjacke"))["garment_type"] == (GarmentType.QUILTED, "text")
    assert "garment_type" not in weak(ListingText(1, "Sandro", "Veste Sandro"))  # generic: no label
    assert weak(ListingText(1, "Sandro", "Veste", material_attr="Cuir"))["material"] == (Material.LEATHER, "vinted")


def test_fusion_trusts_model_and_overrides_text():
    rule = JacketAttributes(garment_type=GarmentType.FIELD_JACKET)
    assert fuse("garment_type", rule, "model", GarmentType.PARKA, 0.99, 0.4) == GarmentType.FIELD_JACKET
    assert fuse("garment_type", rule, "text", GarmentType.PARKA, 0.8, 0.4) == GarmentType.PARKA
    assert fuse("garment_type", rule, "text", GarmentType.PARKA, 0.3, 0.4) == GarmentType.FIELD_JACKET
    generic = JacketAttributes(garment_type=GarmentType.JACKET)
    assert fuse("garment_type", generic, None, GarmentType.BOMBER, 0.2, 0.4) == GarmentType.BOMBER
    written = JacketAttributes(material=Material.LEATHER)
    assert fuse("material", written, "vinted", Material.SUEDE, 0.99, 0.0) == Material.LEATHER
    assert fuse("material", JacketAttributes(), None, Material.SUEDE, 0.1, 0.0) == Material.SUEDE


def test_zero_shot_compares_best_positive_and_negative_prompts():
    pos, neg = np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.6, 0.8]])
    X = np.array([[1.0, 0.0], [0.6, 0.8]])
    preds, _ = ZeroShot("hooded", pos, neg).predict(X)
    assert preds == [True, False]
    assert fuse("hooded", JacketAttributes(hooded=False), "text", True, 1.0, 0.0) is False


def test_head_drops_rare_classes_and_zero_weight_vias():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (20, 4)) + 3, rng.normal(0, 1, (20, 4)) - 3, rng.normal(0, 1, (5, 4))])
    labels = [("a", "model")] * 20 + [("b", "text")] * 20 + [("c", "model")] * 5
    head = train_head("x", X, labels, {"model": 1.0, "text": 1.0})
    assert head is not None and head.classes == ["a", "b"]  # "c" too rare
    assert train_head("x", X, labels, {"model": 1.0}) is None  # a single class left


def test_wear_learns_only_from_reliable_conditions():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 4)) + 2, rng.normal(0, 1, (30, 4)) - 2, rng.normal(0, 1, (30, 4))])
    conditions = ["Bon état"] * 30 + ["Neuf sans étiquette"] * 30 + ["Très bon état"] * 30
    model = train_wear(X, conditions)
    assert model.n_features_in_ == 4 and len(model.coef_) == 1
    assert model.predict_proba(np.array([[2.0] * 4]))[0, 1] > 0.9  # looks like worn jackets


class AxisEncoder:
    """Jacket descriptions → axis 0, vest → axis 1, other objects → axis 2."""

    def encode_text(self, prompts):
        axis = next(i for i, ps in enumerate(SCOPE_PROMPTS.values()) if prompts[0].endswith(ps[0]))
        return np.eye(3)[[axis] * len(prompts)]


def test_scope_keeps_photos_closest_to_a_sleeved_jacket():
    cover = np.array([[0.9, 0.3, 0.1], [0.4, 0.8, 0.1], [0.3, 0.2, 0.9]])
    assert in_scope(cover, AxisEncoder()).tolist() == [True, False, False]
