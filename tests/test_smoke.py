from src.pipeline import synthetic_image_features


def test_synthetic_image_features_shape():
    x, y = synthetic_image_features(seed=1, n_samples=12, n_features=8, n_classes=3)
    assert x.shape == (12, 8)
    assert y.shape == (12,)

