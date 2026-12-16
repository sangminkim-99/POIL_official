"""Transport abstraction for message passing (LCM multicast vs ZMQ unicast).

Supports two backends:
  - lcm: UDP multicast (default, requires lcm library)
  - zmq: TCP unicast (requires pyzmq, no multicast traffic at all)

ZMQ topology:
  - Three named endpoints in config: zmq_desktop, zmq_sensor_pc, zmq_grasp_server
  - Each process specifies its role; it binds PUB on its own endpoint
    and connects SUB to all other endpoints.

Config YAML example:
    transport: "zmq"
    zmq_desktop: "tcp://localhost:5556"
    zmq_sensor_pc: "tcp://localhost:5555"
    zmq_grasp_server: "tcp://localhost:5557"
"""

from __future__ import annotations

import re
import time
from typing import Callable

# Valid ZMQ roles
ZMQ_ROLES = ("desktop", "sensor_pc", "robot_controller", "grasp_server")

# Type alias for message callback: fn(channel: str, data: bytes)
MessageCallback = Callable[[str, bytes], None]


class Transport:
    """Unified pub/sub transport interface."""

    def publish(self, channel: str, data: bytes) -> None:
        raise NotImplementedError

    def subscribe(self, channel: str, callback: MessageCallback) -> None:
        raise NotImplementedError

    def handle_timeout(self, timeout_ms: int) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class LCMTransport(Transport):
    """LCM (UDP multicast) transport."""

    def __init__(self, url: str = ""):
        import lcm
        self._lc = lcm.LCM(url) if url else lcm.LCM()

    def publish(self, channel: str, data: bytes) -> None:
        self._lc.publish(channel, data)

    def subscribe(self, channel: str, callback: MessageCallback) -> None:
        self._lc.subscribe(channel, callback)

    def handle_timeout(self, timeout_ms: int) -> None:
        self._lc.handle_timeout(timeout_ms)


class ZMQTransport(Transport):
    """ZMQ (TCP unicast) transport.

    Uses PUB/SUB sockets over TCP. No multicast traffic is generated.
    Traffic flows only between explicitly connected endpoints.

    Args:
        pub_endpoint: Bind PUB socket here (e.g. "tcp://*:5555").
                      None to disable publishing.
        sub_endpoints: List of endpoints to connect SUB socket to.
                       Empty list or None to disable subscribing.
    """

    def __init__(
        self,
        pub_endpoint: str | None = None,
        sub_endpoints: list[str] | None = None,
    ):
        import zmq
        self._zmq = zmq
        self._ctx = zmq.Context.instance()

        # PUB socket (bind)
        self._pub = None
        if pub_endpoint:
            self._pub = self._ctx.socket(zmq.PUB)
            self._pub.setsockopt(zmq.SNDHWM, 100)  # drop old frames if slow
            self._pub.bind(pub_endpoint)

        # SUB socket (connect to peers)
        self._sub = None
        self._callbacks: dict[str, list[MessageCallback]] = {}
        self._poller = zmq.Poller()
        if sub_endpoints:
            self._sub = self._ctx.socket(zmq.SUB)
            self._sub.setsockopt(zmq.RCVHWM, 100)
            # Subscribe to all topics upfront — application-level callback
            # dispatch handles routing.  This avoids ZMQ subscription
            # propagation delays when subscribing to new channels later.
            self._sub.subscribe(b"")
            for ep in sub_endpoints:
                self._sub.connect(ep)
            self._poller.register(self._sub, zmq.POLLIN)

        # Brief pause for connections to establish
        time.sleep(0.1)

    def publish(self, channel: str, data: bytes) -> None:
        if self._pub is None:
            return
        self._pub.send_multipart([channel.encode("utf-8"), data])

    def subscribe(self, channel: str, callback: MessageCallback) -> None:
        if channel not in self._callbacks:
            self._callbacks[channel] = []
        self._callbacks[channel].append(callback)

    def handle_timeout(self, timeout_ms: int) -> None:
        if self._sub is None:
            time.sleep(timeout_ms / 1000.0)
            return
        events = dict(self._poller.poll(timeout=timeout_ms))
        if not events:
            return
        zmq = self._zmq
        while True:
            try:
                parts = self._sub.recv_multipart(flags=zmq.NOBLOCK)
                channel = parts[0].decode("utf-8")
                data = parts[1]
                for cb in self._callbacks.get(channel, []):
                    cb(channel, data)
            except zmq.Again:
                break

    def close(self) -> None:
        if self._pub is not None:
            self._pub.close()
        if self._sub is not None:
            self._sub.close()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _endpoint_to_bind(endpoint: str) -> str:
    """Convert 'tcp://1.2.3.4:5555' → 'tcp://*:5555' for PUB bind."""
    return re.sub(r"tcp://[^:]+:", "tcp://*:", endpoint)


def resolve_zmq_endpoints(
    config, role: str
) -> tuple[str | None, list[str]]:
    """Resolve PUB bind endpoint and SUB connect endpoints from config + role.

    Args:
        config: Object with zmq_desktop/zmq_sensor_pc/zmq_grasp_server attrs.
        role: One of "desktop", "sensor_pc", "grasp_server".

    Returns:
        (pub_endpoint, sub_endpoints) — pub uses wildcard bind address,
        sub is list of all other named endpoints.
    """
    if role not in ZMQ_ROLES:
        raise ValueError(f"Unknown ZMQ role {role!r}, expected one of {ZMQ_ROLES}")

    all_endpoints = {
        r: getattr(config, f"zmq_{r}", None)
        for r in ZMQ_ROLES
    }

    my_ep = all_endpoints.get(role)
    pub_endpoint = _endpoint_to_bind(my_ep) if my_ep else None

    sub_endpoints = [
        ep for r, ep in all_endpoints.items()
        if r != role and ep is not None
    ]

    return pub_endpoint, sub_endpoints


def create_transport(
    config=None,
    *,
    role: str | None = None,
    transport: str | None = None,
    lcm_url: str = "",
    zmq_pub_endpoint: str | None = None,
    zmq_sub_endpoints: list[str] | None = None,
) -> Transport:
    """Create a Transport instance.

    Can be called with a config object (reads attributes) or with
    explicit keyword arguments.

    Args:
        config: Object with transport/lcm_url and zmq_desktop/zmq_sensor_pc/
                zmq_grasp_server attributes. Optional.
        role: ZMQ role ("desktop", "sensor_pc", "grasp_server").
              Used with config to auto-resolve PUB/SUB endpoints.
        transport: "lcm" or "zmq". Overrides config if provided.
        lcm_url: LCM URL string.
        zmq_pub_endpoint: Explicit ZMQ PUB bind endpoint (overrides role).
        zmq_sub_endpoints: Explicit ZMQ SUB connect endpoints (overrides role).
    """
    if config is not None:
        t = transport or getattr(config, "transport", "zmq")
        if t == "zmq":
            pub_ep = zmq_pub_endpoint
            sub_eps = zmq_sub_endpoints
            # Auto-resolve from named endpoints if role given and no explicit override
            if role is not None and pub_ep is None and sub_eps is None:
                pub_ep, sub_eps = resolve_zmq_endpoints(config, role)
            return ZMQTransport(pub_endpoint=pub_ep, sub_endpoints=sub_eps)
        else:
            url = lcm_url or getattr(config, "lcm_url", "")
            return LCMTransport(url)
    else:
        t = transport or "zmq"
        if t == "zmq":
            return ZMQTransport(
                pub_endpoint=zmq_pub_endpoint,
                sub_endpoints=zmq_sub_endpoints,
            )
        else:
            return LCMTransport(lcm_url)
