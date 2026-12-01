"""Optional, checkpoint-bound TensorRT execution for the FP16 pyramid RGB path."""

import hashlib
import importlib.util
import json
import os
import re
import tempfile
import threading
from functools import partial
from pathlib import Path

import torch
from filelock import FileLock

from .dino_pyramid import DinoPyramidContext


def output_strides(shape, strides, vector_dim, components):
    """Convert TensorRT HWC8 strides (vectors) into PyTorch strides (scalars)."""
    if vector_dim == -1:
        return strides
    if vector_dim != 1 or components != 8 or shape[1] % 8 or strides[1] != 1:
        raise ValueError("Unexpected vectorized TensorRT output layout")
    n, _, h, w = strides
    return (n * 8, 1, h * 8, w * 8)


class Engine:
    def __init__(self, runtime, serialized, device, tile, batch_size, inputs, outputs):
        self.runtime = runtime
        self.engine = runtime.deserialize_cuda_engine(serialized)
        if self.engine is None:
            raise RuntimeError("TensorRT could not load its local engine")
        self.device, self.tile, self.batch_size = device, tile, batch_size
        self.inputs, self.outputs = inputs, outputs
        self.contexts = {}
        self.bind_lock = threading.Lock()
        self.counts = threading.local()

    @property
    def tiles(self):
        return getattr(self.counts, "tiles", 0)

    def accepts(self, x, *, packed_bayer=False):
        side = self.tile // 2 if packed_bayer else self.tile
        return (
            x.device == self.device
            and x.dtype == torch.float32
            and x.shape[-2:] == (side, side)
            and 1 <= len(x) <= self.batch_size
            and torch.is_inference_mode_enabled()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
        )

    def __call__(self, *inputs):
        # Binding and enqueue must be atomic for concurrent host calls on one stream.
        with self.bind_lock, torch.cuda.device(self.device):
            return self._enqueue(inputs)

    def _enqueue(self, inputs):
        stream = torch.cuda.current_stream(self.device)
        if stream.cuda_stream not in self.contexts:
            context = self.engine.create_execution_context()
            if context is None:
                raise torch.OutOfMemoryError(
                    "TensorRT could not allocate an execution context"
                )
            self.contexts[stream.cuda_stream] = context
        context = self.contexts[stream.cuda_stream]
        for name, value in zip(self.inputs, inputs, strict=True):
            if value.device != self.device or value.dtype != torch.float32:
                raise ValueError(f"TensorRT expects FP32 CUDA input for {name}")
            if not context.set_input_shape(name, tuple(value.shape)):
                raise ValueError(f"Unsupported shape for TensorRT input {name}")
        bound = []
        for name, value in zip(self.inputs, inputs, strict=True):
            strides = tuple(context.get_tensor_strides(name))
            if value.stride() != strides:
                value = torch.empty_strided(
                    value.shape, strides, device=self.device, dtype=value.dtype
                ).copy_(value)
            if not context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"TensorRT could not bind {name}")
            value.record_stream(stream)
            bound.append(value)
        result = []
        for name, dtype in self.outputs:
            shape = tuple(context.get_tensor_shape(name))
            strides = output_strides(
                shape,
                tuple(context.get_tensor_strides(name)),
                self.engine.get_tensor_vectorized_dim(name),
                self.engine.get_tensor_components_per_element(name),
            )
            value = torch.empty_strided(shape, strides, dtype=dtype, device=self.device)
            if not context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"TensorRT could not bind {name}")
            result.append(value)
        if not context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        self.counts.tiles = self.tiles + len(inputs[0])
        return result


def _plan(directory, cache_key, name, build):
    plan = directory / (name + ".plan")
    receipt = directory / (name + ".json")
    if plan.is_file() and receipt.is_file():
        data = plan.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        try:
            stored = json.loads(receipt.read_bytes())
        except (ValueError, UnicodeError):
            stored = None
        if stored == {"cache_key": cache_key, "component": name, "sha256": sha}:
            return data, {"sha256": sha, "compiled": False}
    data = build()
    sha = hashlib.sha256(data).hexdigest()
    identity = {"cache_key": cache_key, "component": name, "sha256": sha}
    # Caller holds the build lock. Publish the receipt after the complete plan.
    for path, blob in ((plan, data), (receipt, json.dumps(identity).encode())):
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            f.write(blob)
        try:
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return data, {"sha256": sha, "compiled": True}


def prepare_tensorrt(
    model,
    checkpoint,
    cache,
    *,
    tile,
    batch_size,
    precision,
    fp16_encoder=False,
    adaptive_preview=False,
    mixed_output=False,
):
    """Compile once per model, hardware and tile profile. Load only matching local plans."""
    device = next(model.parameters()).device
    if device.type != "cuda" or precision != "float16":
        raise ValueError(
            "TensorRT inference requires NVIDIA CUDA and --precision float16"
        )
    if tile < 32 or tile % 16 or batch_size < 1:
        raise ValueError(
            "TensorRT requires a valid sensor tile and positive batch size"
        )
    if mixed_output and not importlib.util.find_spec("triton"):
        raise ValueError("Mixed output convolution requires Triton")
    if (
        model.config.restoration_backbone != "pretrained-rgb"
        or model.config.rgb_processing_scale != 1
        or not isinstance(model.context, DinoPyramidContext)
        or model.context.backbone.config.hidden_act != "gelu"
    ):
        raise ValueError(
            "TensorRT requires a full-resolution DRUNet with ConvNeXt pyramid context"
        )
    if adaptive_preview and model.config.late_rgb_refinement != "none":
        raise ValueError(
            "Adaptive DINO previews require a trunk without late RGB refinement"
        )
    try:
        import tensorrt as trt
    except ImportError as error:
        raise RuntimeError(
            "Install the optional NVIDIA TensorRT 11 Python runtime to use --tensorrt-cache"
        ) from error
    if int(trt.__version__.split(".")[0]) != 11:
        raise ValueError("This engine builder supports TensorRT 11")
    from . import trt_graph

    model.eval()
    padded = tile + -tile % 32
    key = {
        "graph_sha256": hashlib.sha256(
            Path(trt_graph.__file__).read_bytes()
        ).hexdigest(),
        "checkpoint_sha256": checkpoint["loaded_sha256"],
        "dino_model": model.config.dino_model,
        "dino_revision": model.config.dino_revision,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "cuda": torch.version.cuda,
        "tensorrt": trt.__version__,
        "tile": tile,
        "batch_size": batch_size,
    }
    # Local model directories and unresolved revision names can change in place.
    if Path(model.config.dino_model).is_dir() or not re.fullmatch(
        r"[0-9a-f]{40}", model.config.dino_revision or ""
    ):
        backbone = model.context.backbone
        weights = hashlib.sha256(backbone.config.to_json_string().encode())
        for name, tensor in backbone.state_dict().items():
            weights.update(name.encode())
            weights.update(
                tensor.detach().reshape(-1).contiguous().cpu().view(torch.uint8).numpy()
            )
        key["dino_content_sha256"] = weights.hexdigest()
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    directory = Path(cache) / digest
    directory.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engines = {}
    dino_outputs = tuple((f"stage_{i}", torch.float32) for i in range(4))
    specs = (
        (
            "trunk",
            model.pretrained_rgb.network,
            tile,
            2,
            ("head", "context_half", "context_quarter", "context_eighth"),
            (("hidden", torch.float16),),
        ),
        (
            "dino",
            model.context.backbone,
            padded,
            3,
            ("preview",),
            dino_outputs,
        ),
    )

    if adaptive_preview:
        half_tile = tile // 2
        specs += (
            (
                "dino-half",
                model.context.backbone,
                half_tile + -half_tile % 32,
                3,
                ("preview",),
                dino_outputs,
            ),
        )

    trunk_graph = trt_graph.Graph
    trunk_name, trunk_key = "trunk", digest
    half_encoder = fp16_encoder or model.config.rgb_hidden_autocast
    if half_encoder:
        from . import trt_half_encoder

        trunk_graph = trt_half_encoder.HalfEncoderGraph
        policy_hash = hashlib.sha256(
            Path(trt_half_encoder.__file__).read_bytes()
        ).hexdigest()
        trunk_name = "trunk-fp16-encoder"
        trunk_key = f"{digest}:{policy_hash}"

    dino_graph = trt_graph.Graph
    dino_key = digest

    def build(name, module, size, level):
        graph = trunk_graph(logger) if name == "trunk" else dino_graph(logger)
        getattr(graph, "dino" if name == "dino-half" else name)(module, size)
        return graph.serialize(batch_size, level)

    with FileLock(directory / "build.lock"), torch.cuda.device(device):
        for name, module, size, level, inputs, outputs in specs:
            plan_name = trunk_name if name == "trunk" else name
            plan_key = trunk_key if name == "trunk" else dino_key
            data, _ = _plan(
                directory,
                plan_key,
                plan_name,
                partial(build, name, module, size, level),
            )
            engines[name] = Engine(
                runtime, data, device, size, batch_size, inputs, outputs
            )
    model.trt_stream = torch.cuda.Stream(device=device)
    model.pretrained_rgb.network.trt_engine = engines["trunk"]
    model.context.trt_engine = engines["dino"]
    model.context.trt_half_engine = engines.get("dino-half")
    rgb = model.pretrained_rgb
    if importlib.util.find_spec("triton"):
        from .drunet_cuda import output_rgb
        from .malvar_cuda import malvar

        rgb.fast_malvar = malvar
        rgb.network.fast_output_rgb = (
            partial(output_rgb, fp16_inputs=True) if mixed_output else output_rgb
        )
        if rgb.physical_anchors and not rgb.center_camera_matrix:
            from .projection_cuda import project_input_head, project_measurements

            rgb.fast_measurement_projection = project_measurements
            rgb.fast_input_head = project_input_head
