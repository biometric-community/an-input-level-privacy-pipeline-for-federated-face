"""n-CutMix mixing and the keyed block permutation used for input-level privacy."""

from __future__ import annotations

import torch

from flpriv.privacy.transforms import KeyedBlockPerm, n_cutmix_batch


def test_cutmix_without_donors_returns_inputs_and_one_hot_labels():
    images = torch.rand(4, 3, 16, 16)
    labels = torch.tensor([0, 1, 2, 1])
    mixed, soft = n_cutmix_batch(images, labels, n_donors=0, n_classes=3)
    assert torch.equal(mixed, images)
    assert torch.allclose(soft, torch.nn.functional.one_hot(labels, 3).float())


def test_cutmix_soft_targets_are_distributions():
    torch.manual_seed(0)
    images = torch.rand(8, 3, 32, 32)
    labels = torch.randint(0, 5, (8,))
    rng = torch.Generator().manual_seed(1)
    mixed, soft = n_cutmix_batch(images, labels, n_donors=2, n_classes=5, rng=rng)
    assert mixed.shape == images.shape
    assert soft.shape == (8, 5)
    assert torch.all(soft >= 0)
    assert torch.allclose(soft.sum(dim=1), torch.ones(8), atol=1e-5)


def test_keyed_block_permutation_is_inverted_exactly():
    perm = KeyedBlockPerm(grid_g=4, n_keys=3, seed=7)
    x = torch.rand(2, 3, 16, 16)
    key = torch.tensor([0, 2])
    scrambled = perm.apply(x, key)
    assert not torch.allclose(scrambled, x)
    assert torch.allclose(perm.invert(scrambled, key), x)


def test_keyed_block_permutation_depends_on_key():
    perm = KeyedBlockPerm(grid_g=4, n_keys=3, seed=7)
    x = torch.rand(1, 3, 16, 16)
    a = perm.apply(x, torch.tensor([0]))
    b = perm.apply(x, torch.tensor([1]))
    assert not torch.allclose(a, b)
