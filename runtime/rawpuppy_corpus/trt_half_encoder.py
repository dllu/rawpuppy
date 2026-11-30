"""Optional FP16 residual sums in the first hidden DRUNet encoder stage."""

import tensorrt as trt

from .trt_graph import Graph


class HalfEncoderGraph(Graph):
    def trunk(self, net, tile):
        self.first_encoder = net.m_down1
        super().trunk(net, tile)

    def sequence(self, value, modules, dtype):
        if modules is self.first_encoder:
            # The caller still owns the original FP32 head for the final RGB skip.
            dtype = trt.float16
            value = self.cast(value, dtype)
        return super().sequence(value, modules, dtype)
