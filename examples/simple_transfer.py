#!/usr/bin/env python3
"""Minimal DRAM transfer between two nodes using NIXL + Mooncake.

Usage:
  # On target node (must listen on a port):
  python simple_transfer.py --mode target --ip 0.0.0.0 --port 5555

  # On initiator node:
  python simple_transfer.py --mode initiator --ip <target_ip> --port 5555
"""

import argparse
import torch
from nixl import nixl_agent, nixl_agent_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["target", "initiator"], required=True)
    p.add_argument("--ip", type=str, required=True)
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--backend", type=str, default="Mooncake")
    return p.parse_args()


def main():
    args = parse_args()
    listen_port = args.port if args.mode == "target" else 0

    config = nixl_agent_config(
        enable_prog_thread=False,
        enable_listen_thread=True,
        listen_port=listen_port,
        backends=[args.backend],
    )
    agent = nixl_agent(args.mode, config)

    # Allocate: target fills with 1s, initiator starts with 0s
    tensor = torch.ones((10, 16), dtype=torch.float32) if args.mode == "target" \
        else torch.zeros((10, 16), dtype=torch.float32)

    reg_descs = agent.register_memory(tensor)
    assert reg_descs, "Memory registration failed"

    if args.mode == "target":
        # Wait for initiator to connect, then send descriptors
        while not agent.check_remote_metadata("initiator"):
            pass
        target_rows = [tensor[i, :] for i in range(tensor.shape[0])]
        target_descs = agent.get_xfer_descs(target_rows)
        agent.send_notif("initiator", agent.get_serialized_descs(target_descs))
        # Wait for initiator to finish reading
        while True:
            notifs = agent.get_new_notifs()
            if "initiator" in notifs and b"Done_reading" in notifs["initiator"]:
                break
    else:
        # Connect to target
        agent.fetch_remote_metadata("target", args.ip, args.port)
        agent.send_local_metadata(args.ip, args.port)
        while not agent.check_remote_metadata("target"):
            pass
        # Receive target descriptors
        notifs = agent.get_new_notifs()
        while not notifs:
            notifs = agent.get_new_notifs()
        target_descs = agent.deserialize_descs(notifs["target"][0])

        # READ from target
        initiator_rows = [tensor[i, :] for i in range(tensor.shape[0])]
        initiator_descs = agent.get_xfer_descs(initiator_rows)
        handle = agent.initialize_xfer("READ", initiator_descs, target_descs, "target", b"Done_reading")
        agent.transfer(handle)
        while agent.check_xfer_state(handle) not in ("DONE", "ERR"):
            pass

        assert torch.allclose(tensor, torch.ones(10, 16)), "Data verification failed!"
        print("Data verification passed!")
        agent.release_xfer_handle(handle)
        agent.remove_remote_agent("target")

    agent.deregister_memory(reg_descs)
    print(f"{args.mode} done.")


if __name__ == "__main__":
    main()
