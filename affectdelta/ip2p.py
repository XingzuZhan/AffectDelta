"""Diffusers-based InstructPix2Pix wrapper for emotion-conditioned editing."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import logging as transformers_logging

transformers_logging.set_verbosity_error()

DDIM_SOURCE = "CompVis/stable-diffusion-v1-4"
IP2P_SOURCE = "timbrooks/instruct-pix2pix"


class InstructPix2Pix(nn.Module):
    """Lightweight wrapper around ``diffusers`` VAE, 8-channel UNet, and DDIMScheduler.

    Unlike full text-to-image pipelines, AffectDelta conditions the UNet directly
    on projected emotion embeddings, so only the VAE, UNet, and scheduler are
    instantiated (skipping the CLIP text encoder, tokenizer, and safety checker).
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        ip2p_model: str | Path | None = None,
        ip2p_revision: str | None = None,
        scheduler_model: str | Path | None = None,
        scheduler_revision: str | None = None,
        local_files_only: bool = False,
        dtype: torch.dtype = torch.float32,
        random_init_unet: bool = False,
        load_pretrained_unet: bool = True,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        ip2p_ref = str(ip2p_model if ip2p_model is not None else IP2P_SOURCE)
        sched_ref = str(scheduler_model if scheduler_model is not None else DDIM_SOURCE)
        ip2p_is_dir = Path(ip2p_ref).expanduser().is_dir()
        sched_is_dir = Path(sched_ref).expanduser().is_dir()

        vae = AutoencoderKL.from_pretrained(
            ip2p_ref,
            subfolder="vae",
            revision=None if ip2p_is_dir else ip2p_revision,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        )
        if random_init_unet or not load_pretrained_unet:
            unet_config = UNet2DConditionModel.load_config(
                ip2p_ref,
                subfolder="unet",
                revision=None if ip2p_is_dir else ip2p_revision,
                local_files_only=local_files_only,
            )
            unet = UNet2DConditionModel.from_config(unet_config).to(dtype=dtype)
        else:
            unet = UNet2DConditionModel.from_pretrained(
                ip2p_ref,
                subfolder="unet",
                revision=None if ip2p_is_dir else ip2p_revision,
                local_files_only=local_files_only,
                torch_dtype=dtype,
            )

        scheduler = DDIMScheduler.from_pretrained(
            sched_ref,
            subfolder="scheduler",
            revision=None if sched_is_dir else scheduler_revision,
            local_files_only=local_files_only,
        )
        scheduler.set_timesteps(100)

        self.vae = vae.to(device=self.device, dtype=dtype).eval()
        self.auto_encoder = self.vae
        self.unet = unet.to(device=self.device, dtype=dtype).eval()
        self.scheduler = scheduler
        self.num_train_timesteps = int(self.scheduler.config.num_train_timesteps)
        self.alphas = self.scheduler.alphas_cumprod.to(self.device)

    @property
    def latent_scale(self) -> float:
        return float(self.vae.config.scaling_factor)

    def imgs_to_latent(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``[0, 1]`` target RGB tensors into scaled VAE latent samples."""
        vae_dtype = next(self.vae.parameters()).dtype
        pixels = (images * 2.0 - 1.0).to(dtype=vae_dtype)
        posterior = self.vae.encode(pixels).latent_dist
        return posterior.sample() * self.latent_scale

    def prepare_image_latents(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``[0, 1]`` source RGB tensors into unscaled VAE mode latents."""
        vae_dtype = next(self.vae.parameters()).dtype
        pixels = (images * 2.0 - 1.0).to(dtype=vae_dtype)
        return self.vae.encode(pixels).latent_dist.mode()

    def latents_to_img(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents back to ``[0, 1]`` RGB tensors."""
        vae_dtype = next(self.vae.parameters()).dtype
        scaled = (latents / self.latent_scale).to(dtype=vae_dtype)
        decoded = self.vae.decode(scaled).sample
        return (decoded / 2.0 + 0.5).clamp(0.0, 1.0)

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        source_images: torch.Tensor,
        *,
        diffusion_steps: int = 30,
        initial_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run single-pass (no-CFG) DDIM denoising from pure Gaussian target latents."""
        if diffusion_steps <= 0:
            raise ValueError(f"diffusion_steps must be positive, got {diffusion_steps}")
        if source_images is None:
            raise ValueError("source_images is required for InstructPix2Pix inference")

        saved_train_steps = int(self.scheduler.config.num_train_timesteps)
        saved_inference_steps = self.scheduler.num_inference_steps
        saved_timesteps = self.scheduler.timesteps.clone()
        unet_dtype = next(self.unet.parameters()).dtype

        try:
            if saved_train_steps != self.num_train_timesteps:
                raise RuntimeError(
                    "Scheduler training horizon differs from model configuration: "
                    f"{saved_train_steps} != {self.num_train_timesteps}"
                )
            self.scheduler.set_timesteps(diffusion_steps)
            source_latents = self.prepare_image_latents(source_images).to(dtype=unet_dtype)
            if initial_latents is None:
                latents = torch.randn_like(source_latents) * self.scheduler.init_noise_sigma
            else:
                if initial_latents.shape != source_latents.shape:
                    raise ValueError(
                        f"initial_latents shape {tuple(initial_latents.shape)} "
                        f"does not match {tuple(source_latents.shape)}"
                    )
                latents = initial_latents.to(device=source_latents.device, dtype=unet_dtype)

            hidden_states = encoder_hidden_states.to(dtype=unet_dtype)
            for timestep in self.scheduler.timesteps:
                model_input = torch.cat([latents, source_latents], dim=1)
                noise_pred = self.unet(
                    model_input,
                    timestep,
                    encoder_hidden_states=hidden_states,
                ).sample
                latents = self.scheduler.step(noise_pred, timestep, latents).prev_sample

            return self.latents_to_img(latents)
        finally:
            self.scheduler.config.num_train_timesteps = saved_train_steps
            self.scheduler.num_inference_steps = saved_inference_steps
            self.scheduler.timesteps = saved_timesteps
