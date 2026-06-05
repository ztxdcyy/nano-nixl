"""NanoAgent — thin wrapper around nixl_agent for KV Cache transfer semantics.

Uses the prep_xfer_dlist + make_prepped_xfer pattern (same as vLLM NixlConnector)
so that descriptor handles are reused across transfers with different block indices.
"""

import pickle
from typing import Optional

from nixl import nixl_agent, nixl_agent_config

from .kv_cache import KVCachePool


class NanoAgent:
    """KV Cache transfer agent backed by NIXL + Mooncake.

    Single GPU / single RNIC / single process by design.
    """

    def __init__(
        self,
        name: str,
        listen_port: int = 0,
        backend: str = "Mooncake",
        use_gpu: bool = False,
    ):
        self.name = name
        self.backend = backend
        self.use_gpu = use_gpu

        # Mooncake doesn't support progress thread, but listen thread is fine
        config = nixl_agent_config(
            enable_prog_thread=False,
            enable_listen_thread=True,
            listen_port=listen_port,
            backends=[backend],
        )
        self._agent = nixl_agent(name, config)
        self._pool: Optional[KVCachePool] = None
        self._reg_descs = None

        # Prepped descriptor handles per layer (populated after register_kv_pool)
        self._local_handles: dict[int, int] = {}   # layer -> dlist handle
        self._remote_handles: dict[int, int] = {}   # layer -> dlist handle
        self._remote_name: Optional[str] = None

        # Active transfer handles
        self._xfer_handles: list[int] = []

    # ---- Memory Registration ----

    def register_kv_pool(self, pool: KVCachePool) -> None:
        """Register all KV cache tensors with NIXL."""
        self._pool = pool
        # Register each layer tensor (the whole [2, num_blocks, ...] tensor)
        self._reg_descs = []
        for t in pool.tensors:
            desc = self._agent.register_memory(t)
            if not desc:
                raise RuntimeError(f"Failed to register KV tensor for layer")
            self._reg_descs.append(desc)

    # ---- Metadata Exchange ----

    def exchange_metadata(self, peer_name: str, peer_ip: str, peer_port: int) -> None:
        """Exchange NIXL metadata with a peer (blocking).

        Both sides must call this: the side with listen_port>0 is the "server".
        After exchange, both sides can address each other by name.
        """
        self._remote_name = peer_name
        # Send our metadata to peer
        self._agent.send_local_metadata(peer_ip, peer_port)
        # Fetch peer's metadata
        self._agent.fetch_remote_metadata(peer_name, peer_ip, peer_port)
        # Wait until peer metadata is ready
        while not self._agent.check_remote_metadata(peer_name):
            pass

    def send_layout(self, peer_name: str) -> None:
        """Send KV layout metadata to peer via NIXL notification."""
        if self._pool is None:
            raise RuntimeError("No KV pool registered")
        layout = self._pool.get_layout_metadata()
        self._agent.send_notif(peer_name, pickle.dumps(layout))

    def recv_layout(self, from_peer: str) -> dict:
        """Block until receiving KV layout metadata from peer."""
        while True:
            notifs = self._agent.get_new_notifs()
            if from_peer in notifs:
                for msg in notifs[from_peer]:
                    data = pickle.loads(msg)
                    if isinstance(data, dict) and "block_len" in data:
                        return data
        raise RuntimeError("Failed to receive layout")

    # ---- Prep Descriptor Handles ----

    def prep_descs(self, layer: int, remote_descs) -> None:
        """Prepare local + remote descriptor handles for a layer.

        Must be called after register_kv_pool + exchange_metadata.
        remote_descs should come from the peer (via notification or other means).

        The handles are cached and reused for all transfers on this layer.
        """
        if self._pool is None:
            raise RuntimeError("No KV pool registered")
        pool = self._pool
        mem_type = "cuda" if self.use_gpu else "cpu"

        # Build local xfer descriptors for this layer
        local_descs = self._pool.all_block_descs()[layer]
        local_xfer = self._agent.get_xfer_descs(local_descs, mem_type=mem_type)

        # Prep local side
        self._local_handles[layer] = self._agent.prep_xfer_dlist("", local_xfer)

        # Prep remote side (remote_descs are already nixlXferDList from peer)
        self._remote_handles[layer] = self._agent.prep_xfer_dlist(
            self._remote_name, remote_descs
        )

    # ---- Transfer ----

    def read_blocks(
        self,
        layer: int,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        notif_msg: bytes = b"read_done",
    ) -> int:
        """READ KV blocks from remote peer (decode pulls from prefill).

        local_block_ids / remote_block_ids are indices into the prepped dlist.
        Each index maps to a K or V block:
            0..num_blocks-1 = K blocks, num_blocks..2*num_blocks-1 = V blocks.

        Returns a transfer handle.
        """
        if layer not in self._local_handles:
            raise RuntimeError(f"Layer {layer} not prepped. Call prep_descs first.")
        handle = self._agent.make_prepped_xfer(
            "READ",
            self._local_handles[layer],
            local_block_ids,
            self._remote_handles[layer],
            remote_block_ids,
            notif_msg,
        )
        state = self._agent.transfer(handle)
        if state == "ERR":
            raise RuntimeError("Transfer failed to post")
        self._xfer_handles.append(handle)
        return handle

    def write_blocks(
        self,
        layer: int,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        notif_msg: bytes = b"write_done",
    ) -> int:
        """WRITE KV blocks to remote peer."""
        if layer not in self._local_handles:
            raise RuntimeError(f"Layer {layer} not prepped. Call prep_descs first.")
        handle = self._agent.make_prepped_xfer(
            "WRITE",
            self._local_handles[layer],
            local_block_ids,
            self._remote_handles[layer],
            remote_block_ids,
            notif_msg,
        )
        state = self._agent.transfer(handle)
        if state == "ERR":
            raise RuntimeError("Transfer failed to post")
        self._xfer_handles.append(handle)
        return handle

    def wait(self, handle: int, timeout_s: float = 30.0) -> str:
        """Poll until transfer completes or errors. Returns final state."""
        import time
        deadline = time.monotonic() + timeout_s
        while True:
            state = self._agent.check_xfer_state(handle)
            if state == "DONE":
                return "DONE"
            if state == "ERR":
                return "ERR"
            if time.monotonic() > deadline:
                raise TimeoutError(f"Transfer {handle} timed out after {timeout_s}s")

    def wait_all(self, timeout_s: float = 30.0) -> None:
        """Wait for all active transfers to complete."""
        remaining = list(self._xfer_handles)
        for h in remaining:
            self.wait(h, timeout_s)

    # ---- Notifications ----

    def notify(self, peer_name: str, msg: bytes) -> None:
        self._agent.send_notif(peer_name, msg)

    def wait_notification(self, from_peer: str) -> bytes:
        """Block until a notification from peer arrives."""
        while True:
            notifs = self._agent.get_new_notifs()
            if from_peer in notifs and notifs[from_peer]:
                return notifs[from_peer][0]
        raise RuntimeError("Failed to receive notification")

    # ---- Cleanup ----

    def release_handle(self, handle: int) -> None:
        if handle in self._xfer_handles:
            self._xfer_handles.remove(handle)
        self._agent.release_xfer_handle(handle)

    def cleanup(self) -> None:
        """Release all handles and deregister memory."""
        for h in self._xfer_handles:
            self._agent.release_xfer_handle(h)
        self._xfer_handles.clear()

        for handle in self._local_handles.values():
            self._agent.release_dlist_handle(handle)
        for handle in self._remote_handles.values():
            self._agent.release_dlist_handle(handle)
        self._local_handles.clear()
        self._remote_handles.clear()

        if self._reg_descs:
            for desc in self._reg_descs:
                self._agent.deregister_memory(desc)
            self._reg_descs = None

        if self._remote_name:
            self._agent.remove_remote_agent(self._remote_name)
