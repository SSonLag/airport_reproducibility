"""TimeMixer++ forecasting backbone adapted from PyPOTS.

Core layers follow WenjieDu/PyPOTS commit
53b3eac34be9491ac3f28e65ee1993436e9318af. Forecast-head behavior is an
explicit configuration because the pinned PyPOTS code and the archived 4open
release differ in scale projection and final scale selection.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.timemixerpp.attention import ChannelMixingAttention
from src.models.timemixerpp.embedding import DataEmbedding_wo_pos
from src.models.timemixerpp.layers import MixerBlock
from src.models.timemixerpp.normalization import RevIN


FORECAST_HEAD_VARIANTS = {
    "reconstructed_4open_finest",
    "pypots_pinned_coarsest",
}


class TimeMixerPP(nn.Module):
    forecasting_interface = "encoder_optional_marks"

    def __init__(self, configs) -> None:
        super().__init__()
        self.configs = configs
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.c_out = int(configs.c_out)
        self.e_layers = int(configs.e_layers)
        self.channel_mixing = bool(configs.channel_mixing)
        self.channel_independence = bool(configs.channel_independence)
        self.down_sampling_layers = int(configs.down_sampling_layers)
        self.down_sampling_window = int(configs.down_sampling_window)
        self.down_sampling_method = configs.down_sampling_method
        self.use_norm = bool(configs.use_norm)
        self.use_time_features = bool(getattr(configs, "use_time_features", False))
        self.use_future_temporal_feature = bool(configs.use_future_temporal_feature)
        self.forecast_head_variant = configs.forecast_head_variant
        self.scale_lengths = [
            self.seq_len // self.down_sampling_window**i
            for i in range(self.down_sampling_layers + 1)
        ]
        if configs.task_name not in {"long_term_forecast", "short_term_forecast"}:
            raise ValueError("This project adapter supports forecasting tasks only.")
        if self.enc_in != self.c_out:
            raise ValueError("TimeMixer++ airport forecasting requires c_out == enc_in.")
        if self.down_sampling_layers < 1 or min(self.scale_lengths) < 1:
            raise ValueError("Invalid TimeMixer++ downsampling configuration.")
        if self.down_sampling_method not in {"avg", "max"}:
            raise ValueError("TimeMixer++ adapter supports avg or max downsampling.")
        if self.use_future_temporal_feature:
            raise ValueError("Future temporal marks are unused by this forecasting backbone.")
        if self.forecast_head_variant not in FORECAST_HEAD_VARIANTS:
            raise ValueError(
                f"forecast_head_variant must be one of {sorted(FORECAST_HEAD_VARIANTS)}"
            )
        self.implementation_variant = (
            "adapted_pypots_53b3eac_timemixerpp_"
            + self.forecast_head_variant
        )
        self.exact_original_parity = False
        self.original_release_status = "unavailable_http_410"
        self.adaptations = (
            "explicit_dc_exclusion",
            "deterministic_constant_spectrum_handling",
            "odd_scale_spatial_alignment",
            "project_embedding_and_normalization",
        )

        embedding_channels = 1 if self.channel_independence else self.enc_in
        self.enc_embedding = DataEmbedding_wo_pos(
            embedding_channels,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        if not self.use_time_features:
            self.enc_embedding.temporal_embedding.requires_grad_(False)
        self.revin_layers = nn.ModuleList(
            [RevIN(self.enc_in) for _ in self.scale_lengths]
        )
        self.encoder_model = nn.ModuleList(
            [
                MixerBlock(
                    self.seq_len,
                    self.pred_len,
                    configs.top_k,
                    configs.d_model,
                    configs.d_ff,
                    configs.num_kernels,
                    self.down_sampling_window,
                )
                for _ in range(self.e_layers)
            ]
        )

        if self.channel_mixing and self.channel_independence:
            coarse_length = self.scale_lengths[-1]
            self.channel_mixing_attention = ChannelMixingAttention(
                coarse_length, configs.n_heads, configs.dropout
            )

        if self.forecast_head_variant == "reconstructed_4open_finest":
            self.selected_scale_index = 0
            self.scale_prediction_lengths = [
                max(1, self.pred_len // self.down_sampling_window**i)
                for i in range(self.down_sampling_layers + 1)
            ]
        else:
            self.selected_scale_index = len(self.scale_lengths) - 1
            self.scale_prediction_lengths = [self.pred_len] * len(self.scale_lengths)
        self.predict_layer = nn.Linear(
            self.scale_lengths[self.selected_scale_index], self.pred_len
        )
        self.projection_layer = nn.Linear(
            configs.d_model, 1 if self.channel_independence else self.c_out
        )

        # The final block's opposite-direction MCM branch cannot influence the
        # selected edge scale. Freeze it so every trainable parameter is attached
        # to the forecasting loss while preserving the reconstructed forward graph.
        final_block = self.encoder_model[-1]
        if self.selected_scale_index == 0:
            final_block.multi_scale_season_conv.requires_grad_(False)
        else:
            final_block.multi_scale_trend_conv.requires_grad_(False)

    def multi_scale_process_inputs(
        self, x_enc: Tensor, x_mark_enc: Tensor | None
    ) -> tuple[list[Tensor], list[Tensor] | None]:
        if self.down_sampling_method == "avg":
            pool: nn.Module = nn.AvgPool1d(self.down_sampling_window)
        else:
            pool = nn.MaxPool1d(self.down_sampling_window)
        current = x_enc.transpose(1, 2)
        values = [x_enc]
        marks = [x_mark_enc] if x_mark_enc is not None else None
        current_marks = x_mark_enc
        for _ in range(self.down_sampling_layers):
            current = pool(current)
            values.append(current.transpose(1, 2))
            if marks is not None and current_marks is not None:
                current_marks = current_marks[:, :: self.down_sampling_window]
                current_marks = current_marks[:, : current.shape[-1]]
                marks.append(current_marks)
        return values, marks

    def forecast(self, x_enc: Tensor, x_mark_enc: Tensor | None = None) -> Tensor:
        batch_size, _, channels = x_enc.shape
        scales, mark_scales = self.multi_scale_process_inputs(x_enc, x_mark_enc)
        normalized: list[Tensor] = []
        prepared_marks: list[Tensor] = []
        for index, scale in enumerate(scales):
            if self.use_norm:
                scale = self.revin_layers[index](scale, mode="norm")
            if self.channel_independence:
                batch, length, features = scale.shape
                scale = scale.transpose(1, 2).reshape(batch * features, length, 1)
            normalized.append(scale)
            if mark_scales is not None:
                marks = mark_scales[index]
                if self.channel_independence:
                    marks = marks.repeat_interleave(channels, dim=0)
                prepared_marks.append(marks)

        if self.channel_mixing and self.channel_independence:
            coarse_length = normalized[-1].shape[1]
            coarse = normalized[-1].reshape(batch_size, channels, coarse_length)
            coarse = self.channel_mixing_attention(coarse) + coarse
            normalized[-1] = coarse.reshape(batch_size * channels, coarse_length, 1)

        encoded = [
            self.enc_embedding(
                item,
                prepared_marks[index] if mark_scales is not None else None,
            )
            for index, item in enumerate(normalized)
        ]
        for block in self.encoder_model:
            encoded = block(encoded)

        selected = encoded[self.selected_scale_index]
        output = self.predict_layer(selected.transpose(1, 2)).transpose(1, 2)
        output = self.projection_layer(output)
        if self.channel_independence:
            output = output.reshape(
                batch_size, self.c_out, self.pred_len
            ).transpose(1, 2).contiguous()
        if self.use_norm:
            # This intentionally uses scale 0, matching both referenced forecasting
            # implementations and ensuring the final forecast returns to input units.
            output = self.revin_layers[0](output, mode="denorm")
        return output

    def forward(self, x: Tensor, x_mark: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.seq_len, self.enc_in):
            raise ValueError(
                f"TimeMixer++ expected [batch, {self.seq_len}, {self.enc_in}], "
                f"got {tuple(x.shape)}"
            )
        if self.use_time_features and x_mark is None:
            raise ValueError("use_time_features=True requires encoder calendar marks.")
        if not self.use_time_features:
            x_mark = None
        output = self.forecast(x, x_mark)
        expected = (x.shape[0], self.pred_len, self.c_out)
        if tuple(output.shape) != expected:
            raise RuntimeError(
                f"TimeMixer++ head '{self.forecast_head_variant}' produced "
                f"{tuple(output.shape)}, expected {expected}"
            )
        return output


Model = TimeMixerPP
