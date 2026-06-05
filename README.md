# nano-nixl

A minimal KV Cache cross-node transfer framework built on **NIXL + Mooncake**.

Inspired by [nanovllm](https://github.com/GeeeekExplorer/nanovllm), [nanochat](https://github.com/huggingface/nanochat), and [minisglang](https://github.com/sgl-project/minisglang) — using the least code to demonstrate the core of production-grade frameworks.

## What It Does

nano-nixl demonstrates **disaggregated KV Cache transfer** between a Prefill node and a Decode node:

- **Prefill node** computes KV Cache for input tokens and exposes the memory
- **Decode node** reads the KV Cache blocks via NIXL READ operation (pull-based)
- Uses **Mooncake** as the RDMA transport backend

```
┌─────────────┐       RDMA READ        ┌─────────────┐
│   Prefill   │ ◄──────────────────── │   Decode    │
│  (producer) │                        │  (consumer) │
│  KV Cache   │   ──── data flow ───►  │  KV Cache   │
└─────────────┘                        └─────────────┘
```

## Core Concepts

| Concept | Description |
|---------|-------------|
| `KVCachePool` | Manages block-level KV cache memory (paged, like vLLM) |
| `NanoAgent` | Wraps `nixl_agent` with KV transfer semantics |
| `prep_xfer_dlist` | Pre-registers descriptor handles for reuse (key optimization) |
| `make_prepped_xfer` | Creates transfer with index arrays into prepped handles |
| Notifications | Side-channel messages for coordination (layout info, completion) |

## Quick Start

### Prerequisites

- Python 3.10+
- [NIXL](https://github.com/NVIDIA/nixl) with Mooncake plugin built and installed
- Mooncake Transfer Engine running
- Two machines with RDMA NICs (or test with DRAM on localhost)

### Install

```bash
pip install -e .
```

### Example 1: Simple Transfer

The minimal example — raw NIXL API, no KV abstraction:

```bash
# Node A (target, listens on port)
python examples/simple_transfer.py --mode target --ip 0.0.0.0 --port 5555

# Node B (initiator, connects to target)
python examples/simple_transfer.py --mode initiator --ip <target_ip> --port 5555
```

### Example 2: Prefill/Decode KV Transfer

The core scenario — Prefill fills KV blocks, Decode reads them:

```bash
# Prefill node
python examples/prefill_decode.py --mode prefill --ip 0.0.0.0 --port 5555

# Decode node
python examples/prefill_decode.py --mode decode --ip <prefill_ip> --port 5555
```

### Example 3: Multi-Round Transfer with Handle Reuse

Demonstrates the `prep_xfer_dlist` optimization — prep once, transfer many times:

```bash
python examples/multi_round.py --mode target --ip 0.0.0.0 --port 5555
python examples/multi_round.py --mode initiator --ip <target_ip> --port 5555
```

## Project Structure

```
nano-nixl/
├── nano_nixl/
│   ├── __init__.py
│   ├── agent.py          # NanoAgent: KV transfer semantics over nixl_agent
│   └── kv_cache.py       # KVCachePool: block-level KV memory management
├── examples/
│   ├── simple_transfer.py      # Raw NIXL DRAM transfer (~70 lines)
│   ├── prefill_decode.py       # Disaggregated KV Cache transfer
│   └── multi_round.py          # Multi-round transfer with handle repost
├── docs/
│   └── vllm_mapping.md         # nano-nixl vs vLLM NixlConnector mapping
├── pyproject.toml
└── README.md
```

## How It Works

### Transfer Flow

```
1. Create Agent    NanoAgent(name, backend="Mooncake")
2. Register Pool   agent.register_kv_pool(pool)
3. Exchange MD     agent.exchange_metadata(peer, ip, port)
4. Send Layout     agent.send_layout(peer)        # KV block structure
5. Prep Descs      agent.prep_descs(layer, remote_descs)
6. Read Blocks     agent.read_blocks(layer, local_ids, remote_ids)
7. Wait            agent.wait(handle)
8. Notify          agent.notify(peer, msg)
```

### Why prep_xfer_dlist?

vLLM's NixlConnector uses the **two-step transfer** pattern:

1. `prep_xfer_dlist` — register descriptor handles once (memory layout is fixed)
2. `make_prepped_xfer` — create a transfer by specifying index arrays

This avoids re-creating descriptors for every transfer. In a real inference loop,
KV cache blocks are fixed-size and pre-allocated, so only the **indices** change
between transfers (which blocks to read/write).

## Simplifications

By design, nano-nixl assumes:

- **Single GPU** (dev_id=0)
- **Single RNIC** (one RDMA NIC)
- **Single process** (no multi-process coordination)
- **No scheduler** (no block allocation management)
- **No ZMQ** (uses NIXL's built-in listen thread for metadata exchange)

## vLLM Connector Integration

nano-nixl's API is designed to be compatible with vLLM's `NixlConnectorWorker`.
See [docs/vllm_mapping.md](docs/vllm_mapping.md) for the full mapping.

**Future TODO**: Make `NanoAgent` a drop-in replacement for vLLM's connector,
adding ZMQ handshake, multi-GPU support, and `NixlAgentMetadata` serialization.

## License

Apache-2.0
