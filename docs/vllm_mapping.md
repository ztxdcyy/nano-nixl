# nano-nixl vs vLLM NixlConnector

This document maps nano-nixl concepts to vLLM's NixlConnector implementation,
helping you understand how nano-nixl maps to production code and how to bridge them.

## Architecture Comparison

| Concept | nano-nixl | vLLM NixlConnector |
|---------|-----------|-------------------|
| Agent wrapper | `NanoAgent` | `NixlWrapper = nixl_agent` |
| KV memory | `KVCachePool` (tensor-per-layer) | `kv_caches: dict[str, torch.Tensor]` |
| Memory registration | `agent.register_kv_pool(pool)` | `worker.register_kv_caches(kv_caches)` |
| Backend selection | `NanoAgent(backend="Mooncake")` | `nixl_agent_config(backends=["UCX"])` |
| Metadata exchange | `agent.exchange_metadata()` | ZMQ-based handshake |
| Layout info | `agent.send_layout() / recv_layout()` | `NixlAgentMetadata` dataclass |
| Transfer mode | prep + make_prepped_xfer | prep + make_prepped_xfer (same) |
| READ direction | Decode reads from Prefill | Consumer reads from Producer (same) |
| Notifications | `agent.notify() / wait_notification()` | `send_notif() / get_new_notifs()` |

## API Mapping

### Creating an Agent

```python
# nano-nixl
agent = NanoAgent("decode", backend="Mooncake", use_gpu=True)

# vLLM (nixl_utils.py)
config = nixl_agent_config(backends=["UCX"], capture_telemetry=True)
wrapper = nixl_agent(str(uuid.uuid4()), config)
```

### Registering KV Cache

```python
# nano-nixl
pool = KVCachePool(num_layers=2, num_heads=8, head_dim=64, block_size=16, num_blocks=8)
agent.register_kv_pool(pool)

# vLLM (worker.py: register_kv_caches)
# kv_caches = {"layer_0": torch.Tensor, "layer_1": torch.Tensor, ...}
for name, tensor in kv_caches.items():
    reg_dlist = nixlRegDList(VRAM_SEG, [(addr, len, dev_id, "")])
    agent.registerMem(reg_dlist, backends=[backend])
```

### Prepping Descriptors

```python
# nano-nixl
agent.prep_descs(layer=0, remote_descs=...)

# vLLM (worker.py: _prep_xfer_dlists)
local_handle = agent.prepXferDlist(nixlXferDList(VRAM_SEG, descs))
remote_handle = agent.prepXferDlist(remote_agent, nixlXferDList(VRAM_SEG, descs))
```

### Reading Blocks

```python
# nano-nixl
handle = agent.read_blocks(layer=0, local_block_ids=[0,1,2], remote_block_ids=[0,1,2])
agent.wait(handle)

# vLLM (worker.py: _read_blocks)
xfer_req = agent.makeXferReq(NIXL_READ, local_handle, local_ids, remote_handle, remote_ids, notif_msg)
agent.postXferReq(xfer_req)
status = agent.getXferStatus(xfer_req)
```

## NixlAgentMetadata Compatibility

vLLM's `NixlAgentMetadata` carries KV layout info across nodes:

```python
# vLLM
@dataclass
class NixlAgentMetadata:
    engine_id: str
    agent_metadata: bytes          # nixl_agent.getLocalMD() blob
    kv_caches_base_addr: list[int]
    device_id: int
    num_blocks: int
    block_lens: list[int]
    kv_cache_layout: str           # "HND" or "NHD"
    block_size: int
    ...
```

nano-nixl's `KVCachePool.get_layout_metadata()` returns a compatible dict:

```python
{
    "num_layers": 2,
    "num_blocks": 8,
    "block_len": 16384,
    "base_addrs": [0x7f..., 0x7f...],
    "kv_cache_layout": "NHD",
    ...
}
```

## Future TODO: Direct vLLM Integration

To make nano-nixl's `NanoAgent` usable as a drop-in for vLLM's `NixlConnectorWorker`:

1. **Implement `register_kv_caches()`**: Accept `dict[str, torch.Tensor]` (vLLM format)
2. **Add ZMQ handshake**: Replace NIXL listen thread with ZMQ for metadata + layout exchange
3. **Support `NixlAgentMetadata` serialization**: Convert between nano-nixl dict and vLLM dataclass
4. **Handle multi-GPU**: Add per-device `NanoAgent` instances with NCCL coordination
5. **Add scheduler integration**: vLLM's `NixlConnectorScheduler` manages block allocation
6. **Support VRAM_SEG nixlRegDList**: vLLM uses `nixlRegDList(VRAM_SEG, ...)` directly

The core transfer logic (prep → make_prepped_xfer → post → poll) is already identical.
