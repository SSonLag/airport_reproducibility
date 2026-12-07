"""TimeMixer forecasting model adapted from kwuking/TimeMixer.

The forecasting architecture follows commit
38a3507595048d998d12f00d37b66987d03295fc while exposing the compact
``model(x, x_mark=None)`` interface used by this project.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.timemixer.decomposition import (
    DFTSeriesDecomposition,
    SeriesDecomposition,
)
from src.models.timemixer.embedding import DataEmbedding_wo_pos
from src.models.timemixer.normalization import Normalize


class MultiScaleSeasonMixing(nn.Module):
    """Mix seasonal patterns from fine to coarse scales."""

    def __init__(self, configs) -> None:
        super().__init__()
        self.down_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        configs.seq_len // configs.down_sampling_window**i,
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                    ),
                    nn.GELU(),
                    nn.Linear(
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                    ),
                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, season_list: list[Tensor]) -> list[Tensor]:
        out_high = season_list[0]
        out_low = season_list[1]
        outputs = [out_high.transpose(1, 2)]
        for index in range(len(season_list) - 1):
            out_low = out_low + self.down_sampling_layers[index](out_high)
            out_high = out_low
            if index + 2 < len(season_list):
                out_low = season_list[index + 2]
            outputs.append(out_high.transpose(1, 2))
        return outputs


class MultiScaleTrendMixing(nn.Module):
    """Mix trend patterns from coarse to fine scales."""

    def __init__(self, configs) -> None:
        super().__init__()
        self.up_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                        configs.seq_len // configs.down_sampling_window**i,
                    ),
                    nn.GELU(),
                    nn.Linear(
                        configs.seq_len // configs.down_sampling_window**i,
                        configs.seq_len // configs.down_sampling_window**i,
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ]
        )

    def forward(self, trend_list: list[Tensor]) -> list[Tensor]:
        reversed_trends = list(reversed(trend_list))
        out_low = reversed_trends[0]
        out_high = reversed_trends[1]
        outputs = [out_low.transpose(1, 2)]
        for index in range(len(reversed_trends) - 1):
            out_high = out_high + self.up_sampling_layers[index](out_low)
            out_low = out_high
            if index + 2 < len(reversed_trends):
                out_high = reversed_trends[index + 2]
            outputs.append(out_low.transpose(1, 2))
        return list(reversed(outputs))


class PastDecomposableMixing(nn.Module):
    """PDM block: decompose, directionally mix, and apply a residual MLP."""

    def __init__(self, configs) -> None:
        super().__init__()
        self.channel_independence = bool(configs.channel_independence)
        if configs.decomp_method == "moving_avg":
            self.decomposition = SeriesDecomposition(configs.moving_avg)
        elif configs.decomp_method == "dft_decomp":
            self.decomposition = DFTSeriesDecomposition(configs.top_k)
        else:
            raise ValueError("decomp_method must be 'moving_avg' or 'dft_decomp'")
        if not self.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(configs.d_model, configs.d_ff),
                nn.GELU(),
                nn.Linear(configs.d_ff, configs.d_model),
            )
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.GELU(),
            nn.Linear(configs.d_ff, configs.d_model),
        )

    def forward(self, inputs: list[Tensor]) -> list[Tensor]:
        lengths = [item.shape[1] for item in inputs]
        seasons: list[Tensor] = []
        trends: list[Tensor] = []
        for item in inputs:
            season, trend = self.decomposition(item)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            seasons.append(season.transpose(1, 2))
            trends.append(trend.transpose(1, 2))
        mixed_seasons = self.mixing_multi_scale_season(seasons)
        mixed_trends = self.mixing_multi_scale_trend(trends)
        outputs = []
        for original, season, trend, length in zip(
            inputs, mixed_seasons, mixed_trends, lengths
        ):
            output = season + trend
            if self.channel_independence:
                output = original + self.out_cross_layer(output)
            outputs.append(output[:, :length])
        return outputs


class TimeMixer(nn.Module):
    forecasting_interface = "encoder_optional_marks"
    implementation_variant = "adapted_official_timemixer_38a3507"

    def __init__(self, configs) -> None:
        super().__init__()
        self.configs = configs
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.c_out = int(configs.c_out)
        self.down_sampling_window = int(configs.down_sampling_window)
        self.down_sampling_layers = int(configs.down_sampling_layers)
        self.channel_independence = bool(configs.channel_independence)
        self.use_future_temporal_feature = bool(configs.use_future_temporal_feature)
        self.use_time_features = bool(getattr(configs, "use_time_features", False))
        self.implementation_variant = (
            "adapted_official_timemixer_38a3507_temporal_dft"
            if configs.decomp_method == "dft_decomp"
            else "adapted_official_timemixer_38a3507"
        )
        self.scale_lengths = [
            self.seq_len // self.down_sampling_window**i
            for i in range(self.down_sampling_layers + 1)
        ]
        if configs.task_name not in {"long_term_forecast", "short_term_forecast"}:
            raise ValueError("This project adapter supports forecasting tasks only.")
        if self.c_out != self.enc_in:
            raise ValueError("TimeMixer airport forecasting requires c_out == enc_in.")
        if self.down_sampling_layers < 1 or min(self.scale_lengths) < 1:
            raise ValueError("Invalid TimeMixer downsampling configuration.")
        if self.use_future_temporal_feature:
            raise ValueError("Future temporal marks are not available in the compact adapter.")

        self.pdm_blocks = nn.ModuleList(
            [PastDecomposableMixing(configs) for _ in range(int(configs.e_layers))]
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
        self.normalize_layers = nn.ModuleList(
            [
                Normalize(
                    self.enc_in,
                    affine=True,
                    non_norm=not bool(configs.use_norm),
                )
                for _ in self.scale_lengths
            ]
        )
        self.predict_layers = nn.ModuleList(
            [nn.Linear(length, self.pred_len) for length in self.scale_lengths]
        )
        self.projection_layer = nn.Linear(
            configs.d_model, 1 if self.channel_independence else self.c_out
        )

        if not self.channel_independence:
            self.preprocess = SeriesDecomposition(configs.moving_avg)
            self.out_res_layers = nn.ModuleList(
                [nn.Linear(length, length) for length in self.scale_lengths]
            )
            self.regression_layers = nn.ModuleList(
                [nn.Linear(length, self.pred_len) for length in self.scale_lengths]
            )

    def multi_scale_process_inputs(
        self, x_enc: Tensor, x_mark_enc: Tensor | None
    ) -> tuple[list[Tensor], list[Tensor] | None]:
        if self.configs.down_sampling_method == "avg":
            pool: nn.Module = nn.AvgPool1d(self.down_sampling_window)
        elif self.configs.down_sampling_method == "max":
            pool = nn.MaxPool1d(self.down_sampling_window)
        else:
            raise ValueError("TimeMixer adapter supports avg or max downsampling.")
        current = x_enc.transpose(1, 2)
        values = [x_enc]
        marks = [x_mark_enc] if x_mark_enc is not None else None
        current_marks = x_mark_enc
        for _ in range(self.down_sampling_layers):
            current = pool(current)
            values.append(current.transpose(1, 2))
            if marks is not None and current_marks is not None:
                current_marks = current_marks[:, :: self.down_sampling_window]
                # Pooling floors odd lengths; align sampled marks to the value tensor.
                current_marks = current_marks[:, : current.shape[-1]]
                marks.append(current_marks)
        return values, marks

    def _pre_enc(
        self, inputs: list[Tensor]
    ) -> tuple[list[Tensor], list[Tensor] | None]:
        if self.channel_independence:
            return inputs, None
        decomposed = [self.preprocess(item) for item in inputs]
        return [item[0] for item in decomposed], [item[1] for item in decomposed]

    def future_multi_mixing(
        self,
        batch_size: int,
        encoded: list[Tensor],
        residuals: list[Tensor] | None,
    ) -> list[Tensor]:
        outputs: list[Tensor] = []
        for index, item in enumerate(encoded):
            prediction = self.predict_layers[index](item.transpose(1, 2)).transpose(1, 2)
            prediction = self.projection_layer(prediction)
            if self.channel_independence:
                prediction = prediction.reshape(
                    batch_size, self.c_out, self.pred_len
                ).transpose(1, 2).contiguous()
            else:
                assert residuals is not None
                residual = self.out_res_layers[index](
                    residuals[index].transpose(1, 2)
                )
                residual = self.regression_layers[index](residual).transpose(1, 2)
                prediction = prediction + residual
            outputs.append(prediction)
        return outputs

    def forecast(self, x_enc: Tensor, x_mark_enc: Tensor | None = None) -> Tensor:
        batch_size = x_enc.shape[0]
        scales, mark_scales = self.multi_scale_process_inputs(x_enc, x_mark_enc)
        normalized: list[Tensor] = []
        prepared_marks: list[Tensor] = []
        for index, scale in enumerate(scales):
            scale = self.normalize_layers[index](scale, "norm")
            if self.channel_independence:
                batch, length, channels = scale.shape
                scale = scale.transpose(1, 2).reshape(batch * channels, length, 1)
            normalized.append(scale)
            if mark_scales is not None:
                marks = mark_scales[index]
                if self.channel_independence:
                    marks = marks.repeat_interleave(self.enc_in, dim=0)
                prepared_marks.append(marks)

        embedded_inputs, residuals = self._pre_enc(normalized)
        encoded = [
            self.enc_embedding(
                item,
                prepared_marks[index] if mark_scales is not None else None,
            )
            for index, item in enumerate(embedded_inputs)
        ]
        for block in self.pdm_blocks:
            encoded = block(encoded)
        scale_forecasts = self.future_multi_mixing(batch_size, encoded, residuals)
        output = torch.stack(scale_forecasts, dim=-1).sum(dim=-1)
        return self.normalize_layers[0](output, "denorm")

    def forward(self, x: Tensor, x_mark: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.seq_len, self.enc_in):
            raise ValueError(
                f"TimeMixer expected [batch, {self.seq_len}, {self.enc_in}], "
                f"got {tuple(x.shape)}"
            )
        if self.use_time_features and x_mark is None:
            raise ValueError("use_time_features=True requires encoder calendar marks.")
        if not self.use_time_features:
            x_mark = None
        output = self.forecast(x, x_mark)
        expected = (x.shape[0], self.pred_len, self.c_out)
        if tuple(output.shape) != expected:
            raise RuntimeError(f"TimeMixer produced {tuple(output.shape)}, expected {expected}")
        return output


Model = TimeMixer
