"""Regression: Flux2KleinEdit._predict must handle the no-reference (txt2img) path.

_Flux2KleinEditHelpers.prepare_reference_image_conditioning returns (None, None)
when there are no reference images. Before the guard, _predict unconditionally
did mx.concatenate([latents, image_latents], ...) which crashed with
`TypeError: concatenate(): Invoked with types: list` because image_latents is
None. The guard must skip the concat and run the transformer on latents alone.
"""

import mlx.core as mx

from mflux.models.flux2.variants import Flux2KleinEdit


class _StubTransformer:
    """Records the hidden_states / img_ids it was called with and echoes noise."""

    def __init__(self):
        self.calls = []

    def __call__(self, *, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, guidance):
        self.calls.append((hidden_states, img_ids))
        # Return a noise tensor shaped like the token stream so the
        # `noise[:, : latents.shape[1]]` slice in _predict is exercised.
        return mx.zeros_like(hidden_states)


def test_predict_no_reference_does_not_concat():
    transformer = _StubTransformer()
    predict = Flux2KleinEdit._predict(transformer)

    batch, num_tokens, dim = 1, 16, 4
    latents = mx.ones((batch, num_tokens, dim))
    latent_ids = mx.zeros((batch, num_tokens, 4), dtype=mx.int32)
    prompt_embeds = mx.zeros((batch, 8, dim))
    text_ids = mx.zeros((batch, 8, 4), dtype=mx.int32)

    # No reference images -> conditioning helper yields (None, None).
    noise = predict(
        latents=latents,
        image_latents=None,
        latent_ids=latent_ids,
        image_latent_ids=None,
        prompt_embeds=prompt_embeds,
        text_ids=text_ids,
        negative_prompt_embeds=None,
        negative_text_ids=None,
        guidance=1.0,
        timestep=mx.array(0.0),
    )
    mx.eval(noise)

    # The transformer must have been fed the bare latents (no concatenated
    # reference tokens) and the output keeps the latent token count.
    assert noise.shape == (batch, num_tokens, dim)
    fed_hidden, fed_ids = transformer.calls[0]
    assert fed_hidden.shape[1] == num_tokens
    assert fed_ids.shape[1] == num_tokens


def test_predict_with_reference_concatenates():
    transformer = _StubTransformer()
    predict = Flux2KleinEdit._predict(transformer)

    batch, num_tokens, ref_tokens, dim = 1, 16, 6, 4
    latents = mx.ones((batch, num_tokens, dim))
    image_latents = mx.ones((batch, ref_tokens, dim))
    latent_ids = mx.zeros((batch, num_tokens, 4), dtype=mx.int32)
    image_latent_ids = mx.zeros((batch, ref_tokens, 4), dtype=mx.int32)
    prompt_embeds = mx.zeros((batch, 8, dim))
    text_ids = mx.zeros((batch, 8, 4), dtype=mx.int32)

    noise = predict(
        latents=latents,
        image_latents=image_latents,
        latent_ids=latent_ids,
        image_latent_ids=image_latent_ids,
        prompt_embeds=prompt_embeds,
        text_ids=text_ids,
        negative_prompt_embeds=None,
        negative_text_ids=None,
        guidance=1.0,
        timestep=mx.array(0.0),
    )
    mx.eval(noise)

    # Reference tokens are concatenated for the transformer, but the returned
    # noise is sliced back to the latent token count.
    assert noise.shape == (batch, num_tokens, dim)
    fed_hidden, fed_ids = transformer.calls[0]
    assert fed_hidden.shape[1] == num_tokens + ref_tokens
    assert fed_ids.shape[1] == num_tokens + ref_tokens
