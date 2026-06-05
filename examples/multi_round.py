#!/usr/bin/env python3
"""Multi-round KV Cache transfer with handle repost.

Demonstrates that prep_xfer_dlist handles can be reused across multiple
transfers with different block indices — the key optimization in vLLM's
NixlConnector.

Usage:
  # On target (prefill) node:
  python multi_round.py --mode target --ip 0.0.0.0 --port 5555

  # On initiator (decode) node:
  python multi_round.py --mode initiator --ip <target_ip> --port 5555
"""

import argparse
import pickle
import torch
from nano_nixl import NanoAgent, KVCachePool


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["target", "initiator"], required=True)
    p.add_argument("--ip", type=str, required=True)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--backend", type=str, default="Mooncake")
    p.add_argument("--rounds", type=int, default=3)
    return p.parse_args()


def main():
    args = parse_args()
    listen_port = args.port if args.mode == "target" else 0

    pool = KVCachePool(
        num_layers=1,
        num_heads=8,
        head_dim=64,
        block_size=16,
        num_blocks=8,
        dtype=torch.float16,
        device="cpu",
    )

    agent = NanoAgent(
        name=args.mode,
        listen_port=listen_port,
        backend=args.backend,
        use_gpu=False,
    )
    agent.register_kv_pool(pool)

    peer = "initiator" if args.mode == "target" else "target"
    agent.exchange_metadata(peer, args.ip, args.port)

    if args.mode == "target":
        run_target(agent, pool, peer, args.rounds)
    else:
        run_initiator(agent, pool, peer, args.rounds)

    agent.cleanup()
    print(f"[{args.mode}] Done after {args.rounds} rounds.")


def run_target(agent: NanoAgent, pool: KVCachePool, peer: str, rounds: int):
    # Send descriptors once
    layer_descs = pool.all_block_descs()[0]
    xfer_descs = agent._agent.get_xfer_descs(layer_descs, mem_type="cpu")
    agent.notify(peer, agent._agent.get_serialized_descs(xfer_descs))

    for r in range(rounds):
        # Fill different blocks each round
        for bid in range(3):
            pool.fill_block(0, 0, bid, value=float(r * 10 + bid + 1))

        # Wait for initiator to finish reading this round
        msg = agent.wait_notification(peer)
        assert msg == f"round_{r}_done".encode()

    print("[target] All rounds completed.")


def run_initiator(agent: NanoAgent, pool: KVCachePool, peer: str, rounds: int):
    # Receive descriptors once
    notifs = agent._agent.get_new_notifs()
    while not notifs or peer not in notifs:
        notifs = agent._agent.get_new_notifs()
    remote_descs = agent._agent.deserialize_descs(notifs[peer][0])

    # Prep once, reuse across rounds
    agent.prep_descs(0, remote_descs)

    for r in range(rounds):
        # Reuse the same prepped handles, just change indices
        k_indices = [0, 1, 2]
        handle = agent.read_blocks(0, k_indices, k_indices, b"")
        agent.wait(handle)

        # Verify
        for bid in range(3):
            expected = float(r * 10 + bid + 1)
            assert pool.verify_block(0, 0, bid, expected), \
                f"Round {r} K block {bid}: expected {expected}"

        agent.notify(peer, f"round_{r}_done".encode())
        agent.release_handle(handle)
        print(f"[initiator] Round {r} verified.")

    print("[initiator] All rounds verified.")


if __name__ == "__main__":
    main()
