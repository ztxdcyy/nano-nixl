"""KV Cache memory pool — block-level memory management for NIXL transfer."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class KVLayout:
    """Layout metadata, compatible with vLLM NixlAgentMetadata fields."""

    num_layers: int
    num_heads: int
    head_dim: int
    block_size: int       # tokens per block
    num_blocks: int
    dtype: torch.dtype
    device: str           # "cpu" or "cuda:0"
    kv_cache_layout: str  # "NHD" (default) or "HND"


class KVCachePool:
    """Manages KV cache memory as a flat tensor pool with block-level indexing.

    Memory layout: one contiguous tensor per layer, split into K and V halves.
    Each half holds `num_blocks` blocks. A block's byte offset is:
        base_addr + (K_or_V_offset + block_id) * block_bytes

    This matches vLLM's paged KV cache model where blocks are the unit of
    transfer between prefill and decode nodes.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        block_size: int,
        num_blocks: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cpu",
    ):
        self.layout = KVLayout(
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            dtype=dtype,
            device=device,
            kv_cache_layout="NHD",
        )
        self._block_len = num_heads * head_dim * block_size * dtype.itemsize
        # Per-layer tensors: shape [2, num_blocks, num_heads, head_dim, block_size]
        # dim 0 = K/V, dim 1 = block_id
        self.tensors = []
        for _ in range(num_layers):
            t = torch.zeros(
                (2, num_blocks, num_heads, head_dim, block_size),
                dtype=dtype,
                device=device,
            )
            self.tensors.append(t)

    @property
    def block_len(self) -> int:
        """Bytes per K (or V) block."""
        return self._block_len

    def block_desc(self, layer: int, kv: int, block_id: int):
        """Return (addr, length, dev_id) for one K or V block.

        Args:
            layer: layer index
            kv: 0 for K, 1 for V
            block_id: block index within the layer
        """
        t = self.tensors[layer][kv, block_id]  # shape [num_heads, head_dim, block_size]
        addr = t.data_ptr()
        length = self._block_len
        dev_id = 0 if self.layout.device.startswith("cuda") else -1
        return (addr, length, dev_id)

    def get_layout_metadata(self) -> dict:
        """Return metadata dict compatible with vLLM NixlAgentMetadata."""
        base_addrs = []
        for t in self.tensors:
            base_addrs.append(t.data_ptr())
        return {
            "num_layers": self.layout.num_layers,
            "num_heads": self.layout.num_heads,
            "head_dim": self.layout.head_dim,
            "block_size": self.layout.block_size,
            "num_blocks": self.layout.num_blocks,
            "block_len": self._block_len,
            "dtype": str(self.layout.dtype),
            "device": self.layout.device,
            "kv_cache_layout": self.layout.kv_cache_layout,
            "base_addrs": base_addrs,
        }

    def fill_block(self, layer: int, kv: int, block_id: int, value: float = 1.0):
        """Fill a single K/V block with a constant value (for testing)."""
        self.tensors[layer][kv, block_id].fill_(value)

    def verify_block(self, layer: int, kv: int, block_id: int, expected: float) -> bool:
        """Check if a block contains the expected value."""
        return torch.allclose(
            self.tensors[layer][kv, block_id].float(),
            torch.full_like(self.tensors[layer][kv, block_id].float(), expected),
            atol=1e-3,
        )

    def all_block_descs(self) -> list[list[tuple]]:
        """Return all block descriptors: desc[layer][flat_index] = (addr, len, dev_id).

        flat_index = block_id for K, num_blocks + block_id for V.
        Total per layer = 2 * num_blocks descriptors.
        """
        descs = []
        for layer in range(self.layout.num_layers):
            layer_descs = []
            for block_id in range(self.layout.num_blocks):
                layer_descs.append(self.block_desc(layer, 0, block_id))  # K
            for block_id in range(self.layout.num_blocks):
                layer_descs.append(self.block_desc(layer, 1, block_id))  # V
            descs.append(layer_descs)
        return descs
