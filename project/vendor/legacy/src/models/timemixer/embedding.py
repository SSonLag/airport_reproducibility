"""TimeMixer embedding dependency kept behind a model-local import."""

from src.layers.Embed import DataEmbedding_wo_pos as _ProjectEmbedding


class DataEmbedding_wo_pos(_ProjectEmbedding):
    """Official None-aware behavior absent from the older shared layer copy."""

    def forward(self, x, x_mark):
        if x is None and x_mark is not None:
            return self.temporal_embedding(x_mark)
        output = self.value_embedding(x)
        if x_mark is not None:
            output = output + self.temporal_embedding(x_mark)
        return self.dropout(output)

__all__ = ["DataEmbedding_wo_pos"]
