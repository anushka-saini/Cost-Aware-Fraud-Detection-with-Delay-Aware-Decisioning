"""IEEE-CIS model v2's scorer: one family's seed average, or a rank blend against fixed reference scores."""

import numpy as np
import pandas as pd

from fraud.card_model_data import CardModel


class Fixed:
    """A stand-in model whose fraud probability is one input column times a factor."""

    def __init__(self, factor):
        self.factor = factor

    def predict_proba(self, X):
        p = np.clip(X["x"].to_numpy() * self.factor, 0, 1)
        return np.column_stack([1 - p, p])


def test_one_family_gives_its_seed_average():
    X = pd.DataFrame({"x": [0.1, 0.4]})
    model = CardModel({"a": {1: Fixed(1.0), 2: Fixed(2.0)}}, ["x"], {"a": 1.0})
    assert np.allclose(model.raw_scores(X), [0.15, 0.6])


def test_blend_uses_the_fixed_reference_not_the_batch():
    references = {"a": np.array([0.1, 0.2, 0.3, 0.4]), "b": np.array([0.1, 0.2, 0.3, 0.4])}
    model = CardModel({"a": {1: Fixed(1.0)}, "b": {1: Fixed(1.0)}}, ["x"], {"a": 0.5, "b": 0.5}, references)
    one_row = model.raw_scores(pd.DataFrame({"x": [0.25]}))
    in_a_batch = model.raw_scores(pd.DataFrame({"x": [0.25, 0.9, 0.05]}))
    # Two of the four reference scores are at or below 0.25, whatever else is scored with it.
    assert np.isclose(one_row[0], 0.5)
    assert np.isclose(in_a_batch[0], 0.5)
