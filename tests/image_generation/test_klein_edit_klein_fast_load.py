import sys
from pathlib import Path

import pytest

from mflux.models.flux2.model.flux2_transformer.klein_fast import Flux2KleinFastTransformer
from mflux.models.flux2.variants import Flux2KleinEdit

# The Bonsai model ships its transformer ONLY as a packed ("klein-fast")
# megakernel artifact (transformer-packed-mflux/), with no plain transformer/
# dir, and its text encoder as text_encoder-mlx-4bit/. This proves the EDIT
# variant can load that packed transformer, exactly the way the txt2img
# Flux2Klein variant already does.
#
# The slim-checkpoint loader (skip the missing transformer/ dir, build the
# transformer from the packed artifact) is supplied by the image-studio
# backend monkeypatches on Flux2Initializer. Those patches operate on
# Flux2Initializer, which both Flux2Klein and Flux2KleinEdit share, so once the
# edit variant forwards use_klein_fast_transformer / klein_fast_precision the
# same load path applies. We install the patches here exactly as the
# production pipeline does at import time.
BONSAI_MODEL_PATH = Path("/Users/satune/projects/Bonsai-Image-Demo/models/bonsai-image-4B-ternary-mlx")
IMAGE_STUDIO_PATH = Path("/Users/satune/projects/Bonsai-Image-Demo/vendor/image-studio")


def _install_slim_checkpoint_patches() -> bool:
    """Install the image-studio Flux2Initializer patches. Returns False if unavailable."""
    if not IMAGE_STUDIO_PATH.exists():
        return False
    if str(IMAGE_STUDIO_PATH) not in sys.path:
        sys.path.insert(0, str(IMAGE_STUDIO_PATH))
    try:
        import backend.eviction  # noqa: F401  (import installs the load patch)
        import backend.text_encoder_4bit  # noqa: F401  (import installs the TE reload patch)
    except ImportError:
        return False
    return True


class TestFlux2KleinEditKleinFastLoad:
    def test_init_accepts_klein_fast_params(self):
        """The edit variant forwards the klein-fast flags (no TypeError) — pure unit check."""
        import inspect

        params = inspect.signature(Flux2KleinEdit.__init__).parameters
        assert "use_klein_fast_transformer" in params
        assert "klein_fast_precision" in params

    @pytest.mark.slow
    def test_edit_variant_loads_packed_klein_fast_transformer(self):
        if not BONSAI_MODEL_PATH.exists():
            pytest.skip(f"Bonsai model not present at {BONSAI_MODEL_PATH}")
        if not _install_slim_checkpoint_patches():
            pytest.skip("image-studio backend slim-checkpoint patches unavailable")

        from mflux.models.flux2.flux2_initializer import Flux2Initializer

        model = Flux2KleinEdit(
            model_path=str(BONSAI_MODEL_PATH),
            use_klein_fast_transformer=True,
            klein_fast_precision="2bit",
        )

        # Transformer + VAE are built lazily; force the load (must not raise
        # FileNotFoundError on the missing plain transformer/ dir).
        Flux2Initializer.load_transformer_and_vae(model)

        assert model.transformer is not None
        assert isinstance(model.transformer, Flux2KleinFastTransformer), (
            f"expected Flux2KleinFastTransformer, got {type(model.transformer).__name__}"
        )
