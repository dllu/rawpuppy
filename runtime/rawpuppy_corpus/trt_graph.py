"""Strongly typed TensorRT graphs for FP16 DRUNet and DINOv3 ConvNeXt inference."""

import numpy as np
import tensorrt as trt
from torch import nn

from .pretrained_rgb import ResidualBlock


class Graph:
    def __init__(self, logger):
        self.builder = trt.Builder(logger)
        self.network = self.builder.create_network()
        self.weights = []  # TensorRT borrows the arrays until serialization.

    def weights_for(self, tensor, dtype):
        array = tensor.detach().cpu().numpy().astype(dtype, copy=True, order="C")
        self.weights.append(array)
        return array

    def input(self, name, channels, tile):
        value = self.network.add_input(name, trt.float32, (-1, channels, tile, tile))
        value.allowed_formats = 1 << int(trt.TensorFormat.HWC)
        return value

    def output(self, value, name):
        value.name = name
        self.network.mark_output(value)
        value.allowed_formats = 1 << int(
            trt.TensorFormat.HWC if value.dtype == trt.float32 else trt.TensorFormat.HWC8
        )

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.network.add_cast(value, dtype).get_output(0)

    def sum(self, lhs, rhs, dtype):
        return self.network.add_elementwise(
            self.cast(lhs, dtype), self.cast(rhs, dtype), trt.ElementWiseOperation.SUM
        ).get_output(0)

    def conv(self, value, module):
        weight = self.weights_for(module.weight, np.float16)
        value = self.cast(value, trt.float16)
        bias = trt.Weights() if module.bias is None else self.weights_for(module.bias, np.float16)
        if isinstance(module, nn.Linear):
            return self.network.add_convolution_nd(
                value, module.out_features, (1, 1), weight[:, :, None, None], bias
            ).get_output(0)
        make = (
            self.network.add_deconvolution_nd
            if isinstance(module, nn.ConvTranspose2d)
            else self.network.add_convolution_nd
        )
        layer = make(value, module.out_channels, module.kernel_size, weight, bias)
        layer.padding_nd, layer.stride_nd, layer.num_groups = (
            module.padding,
            module.stride,
            module.groups,
        )
        return layer.get_output(0)

    def sequence(self, value, modules, dtype):
        for module in modules:
            if isinstance(module, ResidualBlock):
                residual = self.conv(value, module.res[0])
                residual = self.network.add_activation(
                    residual, trt.ActivationType.RELU
                ).get_output(0)
                value = self.sum(value, self.conv(residual, module.res[2]), dtype)
            else:
                value = self.conv(value, module)
        return value

    def trunk(self, net, tile):
        # Match the eager FP32 head and middle residuals, and FP16 encoder skips.
        x1 = self.input("head", 64, tile)
        half = self.input("context_half", 128, tile // 2)
        quarter = self.input("context_quarter", 256, tile // 4)
        eighth = self.input("context_eighth", 512, tile // 8)
        x2 = self.sum(self.sequence(x1, net.m_down1, trt.float32), half, trt.float16)
        x3 = self.sum(self.sequence(x2, net.m_down2, trt.float16), quarter, trt.float16)
        x4 = self.sum(self.sequence(x3, net.m_down3, trt.float16), eighth, trt.float32)
        value = self.sum(self.sequence(x4, net.m_body, trt.float32), x4, trt.float32)
        value = self.sum(self.sequence(value, net.m_up3, trt.float16), x3, trt.float16)
        value = self.sum(self.sequence(value, net.m_up2, trt.float16), x2, trt.float16)
        self.output(self.sequence(value, net.m_up1, trt.float16), "hidden")

    def channel_constant(self, param):
        array = self.weights_for(param, np.float32).reshape(1, -1, 1, 1)
        return self.network.add_constant(array.shape, array).get_output(0)

    def norm(self, value, module):
        layer = self.network.add_normalization(
            self.cast(value, trt.float32),
            self.channel_constant(module.weight),
            self.channel_constant(module.bias),
            1 << 1,
        )
        layer.epsilon = module.eps
        return layer.get_output(0)

    def dino(self, backbone, tile):
        value = self.input("preview", 3, tile)
        for stage_index, stage in enumerate(backbone.stages):
            for layer in stage.downsample_layers:
                value = (
                    self.conv(value, layer)
                    if isinstance(layer, nn.Conv2d)
                    else self.norm(value, layer)
                )
            for block in stage.layers:
                branch = self.norm(self.conv(value, block.depthwise_conv), block.layer_norm)
                branch = self.conv(branch, block.pointwise_conv1)
                branch = self.network.add_activation(
                    branch, trt.ActivationType.GELU_ERF
                ).get_output(0)
                branch = self.cast(self.conv(branch, block.pointwise_conv2), trt.float32)
                branch = self.network.add_elementwise(
                    branch, self.channel_constant(block.gamma), trt.ElementWiseOperation.PROD
                ).get_output(0)
                value = self.sum(value, branch, trt.float32)
            self.output(value, f"stage_{stage_index}")

    def serialize(self, batch_size, level):
        config = self.builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        config.builder_optimization_level = level
        config.max_aux_streams = 0
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        profile = self.builder.create_optimization_profile()
        for index in range(self.network.num_inputs):
            value = self.network.get_input(index)
            dims = tuple(value.shape)[1:]
            profile.set_shape(value.name, (1, *dims), (batch_size, *dims), (batch_size, *dims))
        config.add_optimization_profile(profile)
        serialized = self.builder.build_serialized_network(self.network, config)
        if serialized is None:
            raise RuntimeError("TensorRT could not compile the restoration engine")
        return bytes(serialized)
