#!/usr/bin/env python3
"""Disaggregated KV Cache transfer: prefill fills KV blocks, decode reads them.

This is the core scenario for nano-nixl, mirroring vLLM's disaggregated
prefill/decode architecture.

Usage:
  # On prefill node:
  python prefill_decode.py --mode prefill --ip 0.0.0.0 --port 5555

  # On decode node:
  python prefill_decode.py --mode decode --ip <prefill_ip> --port 5555
"""

import argparse
import pickle
import torch
from nano_nixl import NanoAgent, KVCachePool


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prefill", "decode"], required=True)
    p.add_argument("--ip", type=str, required=True)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--backend", type=str, default="Mooncake")
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--num-blocks", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    listen_port = args.port if args.mode == "prefill" else 0

    # Create KV pool: small model config for demo
    pool = KVCachePool(
        num_layers=args.num_layers,
        num_heads=8,
        head_dim=64,
        block_size=16,       # tokens per block
        num_blocks=args.num_blocks,
        dtype=torch.float16,
        device="cpu",
    )

    agent = NanoAgent(
        name=args.mode,
        listen_port=listen_port,
        backend=args.backend,
        use_gpu=False,
    )

    # Register KV pool memory
    agent.register_kv_pool(pool)

    # Exchange NIXL metadata
    peer = "decode" if args.mode == "prefill" else "prefill"
    agent.exchange_metadata(peer, args.ip, args.port)

    if args.mode == "prefill":
        run_prefill(agent, pool, peer)
    else:
        run_decode(agent, pool, peer)

    agent.cleanup()
    print(f"[{args.mode}] Done.")


def run_prefill(agent: NanoAgent, pool: KVCachePool, peer: str):
    """Prefill: fill KV blocks, send descriptors, wait for decode to read."""

    # Fill blocks with test data (layer 0, block 0-2)
    for block_id in range(3):
        pool.fill_block(0, 0, block_id, value=float(block_id + 1))  # K
        pool.fill_block(0, 1, block_id, value=float(block_id + 10))  # V

    # Send our block descriptors so decode can prep remote side
    # We send serialized xfer descriptors for layer 0
    layer_descs = pool.all_block_descs()[0]
    mem_type = "cpu"
    xfer_descs = agent._agent.get_xfer_descs(layer_descs, mem_type=mem_type)
    serialized = agent._agent.get_serialized_descs(xfer_descs)
    agent.notify(peer, serialized)

    # Send layout info
    agent.send_layout(peer)

    # Wait for decode to finish reading
    msg = agent.wait_notification(peer)
    assert msg == b"read_done", f"Unexpected: {msg}"
    print("[prefill] Decode has read the KV blocks.")


def run_decode(agent: NanoAgent, pool: KVCachePool, peer: str):
    """Decode: receive descriptors, READ KV blocks from prefill."""

    # Receive serialized descriptors from prefill
    notifs = agent._agent.get_new_notifs()
    while not notifs or peer not in notifs:
        notifs = agent._agent.get_new_notifs()

    # First notification: serialized descriptors
    remote_descs = agent._agent.deserialize_descs(notifs[peer][0])
    # Second notification: layout
    layout = None
    if len(notifs[peer]) > 1:
        layout = pickle.loads(notifs[peer][1])
    else:
        layout = agent.recv_layout(peer)

    print(f"[decode] Received layout: {layout['num_blocks']} blocks, block_len={layout['block_len']}")

    # Prep descriptor handles for layer 0
    agent.prep_descs(0, remote_descs)

    num_blocks = pool.layout.num_blocks

    # READ K blocks 0,1,2 from prefill (indices 0,1,2 in the dlist)
    # and V blocks 0,1,2 (indices num_blocks, num_blocks+1, num_blocks+2)
    k_indices = [0, 1, 2]
    v_indices = [num_blocks, num_blocks + 1, num_blocks + 2]

    handle_k = agent.read_blocks(0, k_indices, k_indices, b"")
    handle_v = agent.read_blocks(0, v_indices, v_indices, b"")

    agent.wait(handle_k)
    agent.wait(handle_v)

    # Verify data
    for block_id in range(3):
        assert pool.verify_block(0, 0, block_id, float(block_id + 1)), \
            f"K block {block_id} mismatch"
        assert pool.verify_block(0, 1, block_id, float(block_id + 10)), \
            f"V block {block_id} mismatch"

    print("[decode] KV block verification passed!")
    agent.notify(peer, b"read_done")

    agent.release_handle(handle_k)
    agent.release_handle(handle_v)


if __name__ == "__main__":
    main()
