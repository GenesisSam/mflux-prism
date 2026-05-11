import gc
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping
from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition
from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping

SMALL_DECODER_REPO = "black-forest-labs/FLUX.2-small-decoder"
SMALL_DECODER_FILE = "diffusion_pytorch_model.safetensors"
SMALL_DECODER_CHANNELS = (96, 192, 384, 384)
FULL_DECODER_CHANNELS = (128, 256, 512, 512)


class Flux2Initializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        use_klein_fast_transformer: bool = False,
        klein_fast_precision: str = "bf16",
        vae_variant: str = "full",
        tiling_config: TilingConfig | None = None,
        evict_text_encoder: bool = True,
        lazy_components: bool = False,
        bucketed_seq_len: bool = True,
    ) -> None:
        if vae_variant not in ("full", "small"):
            raise ValueError(f"vae_variant must be 'full' or 'small', got {vae_variant!r}")
        path = model_path if model_path else model_config.model_name
        Flux2Initializer._init_config(
            model,
            model_config,
            tiling_config=tiling_config,
            model_path=path,
            quantize=quantize,
            use_klein_fast_transformer=use_klein_fast_transformer,
            klein_fast_precision=klein_fast_precision,
            vae_variant=vae_variant,
            evict_text_encoder=evict_text_encoder,
            lazy_components=lazy_components,
            bucketed_seq_len=bucketed_seq_len,
        )
        Flux2Initializer._init_tokenizers(model, path)
        model.transformer = None
        model.vae = None
        model.bits = None
        Flux2Initializer.reload_text_encoder(model)
        model._lora_paths_arg = lora_paths
        model._lora_scales_arg = lora_scales
        model.lora_paths = lora_paths
        model.lora_scales = lora_scales

    @staticmethod
    def _init_config(
        model,
        model_config: ModelConfig,
        tiling_config: TilingConfig | None = None,
        model_path: str | None = None,
        quantize: int | None = None,
        use_klein_fast_transformer: bool = False,
        klein_fast_precision: str = "bf16",
        vae_variant: str = "full",
        evict_text_encoder: bool = True,
        lazy_components: bool = False,
        bucketed_seq_len: bool = True,
    ) -> None:
        model.prompt_cache = {}
        model.model_config = model_config
        model.callbacks = CallbackRegistry()
        model.tiling_config = tiling_config
        model._model_path = model_path
        model._quantize_arg = quantize
        model._use_klein_fast_transformer = use_klein_fast_transformer
        model._klein_fast_precision = klein_fast_precision
        model._vae_variant = vae_variant
        model._evict_text_encoder = evict_text_encoder
        model._lazy_components = lazy_components
        model._bucketed_seq_len = bucketed_seq_len

    @staticmethod
    def reload_text_encoder(model) -> None:
        weights = Flux2Initializer._load_weights(model._model_path)
        model.text_encoder = Qwen3TextEncoder(**model.model_config.text_encoder_overrides)
        WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=model._quantize_arg,
            weight_definition=Flux2KleinWeightDefinition,
            models={"text_encoder": model.text_encoder},
        )

    @staticmethod
    def load_transformer_and_vae(model) -> None:
        if model.transformer is not None and model.vae is not None:
            return
        decoder_channels = (
            SMALL_DECODER_CHANNELS if model._vae_variant == "small" else FULL_DECODER_CHANNELS
        )
        model.vae = Flux2VAE(decoder_block_out_channels=decoder_channels)
        weights = Flux2Initializer._load_weights(model._model_path)
        if model._vae_variant == "small":
            weights.components["vae"] = Flux2Initializer._load_small_decoder_weights()
        if model._use_klein_fast_transformer:
            apply_models: dict = {"vae": model.vae}
        else:
            model.transformer = Flux2Transformer(**model.model_config.transformer_overrides)
            apply_models = {"vae": model.vae, "transformer": model.transformer}
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=model._quantize_arg,
            weight_definition=Flux2KleinWeightDefinition,
            models=apply_models,
        )
        if model._use_klein_fast_transformer:
            Flux2Initializer._load_klein_fast_transformer_weights(
                model, model._model_path, precision=model._klein_fast_precision
            )
        Flux2Initializer._apply_lora(model, model._lora_paths_arg, model._lora_scales_arg)

    @staticmethod
    def evict_transformer_and_vae(model) -> None:
        model.transformer = None
        model.vae = None
        gc.collect()
        mx.clear_cache()

    @staticmethod
    def _load_weights(model_path: str) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=Flux2KleinWeightDefinition,
            model_path=model_path,
        )

    @staticmethod
    def _init_tokenizers(model, model_path: str) -> None:
        model.tokenizers = TokenizerLoader.load_all(
            definitions=Flux2KleinWeightDefinition.get_tokenizers(),
            model_path=model_path,
        )

    @staticmethod
    def _load_klein_fast_transformer_weights(model, model_path: str, precision: str = "bf16") -> None:
        from mflux.models.flux2.model.flux2_transformer.klein_fast import (
            Flux2KleinFastTransformer,
            Flux2KleinMegakernelSpec,
            find_packed_artifact_dir,
            load_klein_fast_packed_weights_from_disk,
            load_klein_fast_weights_from_hf,
        )

        root_path = PathResolution.resolve(
            path=model_path,
            patterns=Flux2KleinWeightDefinition.get_download_patterns(),
        )
        if root_path is None:
            raise FileNotFoundError(f"Unable to resolve FLUX.2 Klein path: {model_path}")
        spec = Flux2KleinMegakernelSpec()
        packed_dir = find_packed_artifact_dir(root_path)
        if packed_dir is not None:
            weights = load_klein_fast_packed_weights_from_disk(packed_dir, spec, dtype=mx.bfloat16)
            weights_source_dir = packed_dir
        else:
            weights_source_dir = Path(root_path) / "transformer"
            weights = load_klein_fast_weights_from_hf(weights_source_dir, spec, dtype=mx.bfloat16)
        klein_fast = Flux2KleinFastTransformer(
            weights=weights,
            precision=precision,
            patch_size=1,
            in_channels=spec.in_channels,
            out_channels=spec.in_channels,
            num_layers=spec.num_double_blocks,
            num_single_layers=spec.num_single_blocks,
            attention_head_dim=spec.head_dim,
            num_attention_heads=spec.num_heads,
            joint_attention_dim=spec.context_dim,
            timestep_guidance_channels=256,
            mlp_ratio=spec.mlp_ratio,
            axes_dims_rope=spec.axes_dims_rope,
            rope_theta=spec.rope_theta,
            guidance_embeds=False,
            layer_norm_eps=spec.layer_norm_eps,
            rms_norm_eps=spec.rms_norm_eps,
        )
        # time_guidance_embed weights live on the wrapper, not in
        # MegakernelWeights — load them from the same checkpoint shards.
        raw: dict[str, mx.array] = {}
        for shard in weights_source_dir.glob("*.safetensors"):
            if not shard.name.startswith("._"):
                raw.update(mx.load(str(shard)))
        klein_fast.time_guidance_embed.linear_1.weight = raw[
            "time_guidance_embed.timestep_embedder.linear_1.weight"
        ].astype(mx.bfloat16)
        klein_fast.time_guidance_embed.linear_2.weight = raw[
            "time_guidance_embed.timestep_embedder.linear_2.weight"
        ].astype(mx.bfloat16)
        model.transformer = klein_fast

    @staticmethod
    def _load_small_decoder_weights() -> dict:
        path = hf_hub_download(repo_id=SMALL_DECODER_REPO, filename=SMALL_DECODER_FILE)
        raw = dict(mx.load(path))
        raw = {k: (v if v.dtype == ModelConfig.precision else v.astype(ModelConfig.precision)) for k, v in raw.items()}
        return WeightMapper.apply_mapping(
            hf_weights=raw,
            mapping=Flux2WeightMapping.get_vae_mapping(),
            num_blocks=None,
            num_layers=None,
        )

    @staticmethod
    def _apply_lora(model, lora_paths: list[str] | None, lora_scales: list[float] | None) -> None:
        model.lora_paths, model.lora_scales = LoRALoader.load_and_apply_lora(
            lora_mapping=Flux2LoRAMapping.get_mapping(),
            transformer=model.transformer,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
        )
