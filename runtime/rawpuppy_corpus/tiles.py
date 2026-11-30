import numpy as np
import torch

HIGHLIGHT_THRESHOLD = 0.98
CLIPPED_CONTEXT_FRACTION = 1 / 16
NATIVE_PREVIEW_CLIP_FRACTION = 0.01
MAX_NEUTRAL_CLIP_RATIO = 2 ** (2 / 3)


def positions(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _pad_bayer(raw, height, width):
    """Extend the last complete Bayer cell at the right and bottom borders."""
    source_h, source_w = raw.shape
    if (source_h, source_w) == (height, width):
        return raw
    padded = raw.new_empty((height, width))
    padded[:source_h, :source_w].copy_(raw)
    if width > source_w:
        cols = 2 * ((source_w - 2) // 2) + torch.arange(source_w, width) % 2
        torch.index_select(raw, 1, cols, out=padded[:source_h, source_w:])
    if height > source_h:
        rows = 2 * ((source_h - 2) // 2) + torch.arange(source_h, height) % 2
        torch.index_select(padded[:source_h], 0, rows, out=padded[source_h:])
    return padded


def _allows_half_preview(tiles):
    """Keep native DINO context when any companion tile has broad sensor clipping."""
    return all(
        np.count_nonzero(tile >= HIGHLIGHT_THRESHOLD)
        < tile.size * NATIVE_PREVIEW_CLIP_FRACTION
        for tile in tiles
    )


def _normalize_tile_blend(rgb, weight, row_starts, col_starts):
    """Divide the FP32 sum in place, reusing one tile-height strip of weights."""
    tile = weight.shape[0]
    height, width = rgb.shape[-2:]
    normalizer = rgb.new_empty((tile, width))
    previous_geometry = None
    first = 0
    for index, top in enumerate(row_starts):
        stop = row_starts[index + 1] if index + 1 < len(row_starts) else height
        while row_starts[first] + tile <= top:
            first += 1
        offsets = tuple(top - start for start in row_starts[first : index + 1])
        rows = stop - top
        geometry = rows, offsets
        strip = normalizer[:rows]
        if geometry != previous_geometry:
            strip.zero_()
            # Match the row-major FP32 additions, including irregular final overlaps.
            for offset in offsets:
                count = min(rows, tile - offset)
                partial_weight = weight[offset : offset + count]
                for left in col_starts:
                    strip[:count, left : left + tile].add_(partial_weight)
            previous_geometry = geometry
        rgb[:, top:stop].div_(strip)


class _CudaTilePipeline:
    """Two host slots allow ordered CPU blending during the next CUDA forward."""

    def __init__(self, host_inputs, host_outputs, device):
        self.inputs = host_inputs
        self.outputs = host_outputs
        self.device = device
        self.slot = 0
        self.pending = None

    @classmethod
    def allocate(cls, batch_size, tile, device):
        shape = (2, batch_size)
        try:
            host_inputs = torch.empty(
                (*shape, tile, tile), dtype=torch.float32, pin_memory=True
            )
            host_outputs = torch.empty(
                (*shape, 3, tile, tile), dtype=torch.float32, pin_memory=True
            )
        except RuntimeError:
            # Ordinary blocking copies also work when the host cannot provide pinned memory.
            return None
        return cls(host_inputs, host_outputs, device)

    @property
    def host_bytes(self):
        return self.inputs.nbytes + self.outputs.nbytes

    def upload(self, patches):
        buf = self.inputs[self.slot, : len(patches)]
        torch.stack(patches, out=buf)
        return buf[:, None].to(self.device, non_blocking=True)

    def receive(self):
        if self.pending is None:
            return None
        event, buf, coords = self.pending
        event.synchronize()
        self.pending = None
        return buf, coords

    def queue(self, rgb, coords):
        buf = self.outputs[self.slot, : len(coords)]
        # The following forward can run while the CPU consumes this slot.
        buf.copy_(rgb, non_blocking=True)
        ready = torch.cuda.Event(blocking=True)
        ready.record(torch.cuda.current_stream(self.device))
        previous = self.receive()
        # The caller consumes the previous host slot before the next upload.
        self.pending = ready, buf, coords
        self.slot = 1 - self.slot
        return previous
