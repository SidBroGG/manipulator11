"""Tests for resilient ZMQ REQ client timeout recovery in host_brain.main."""

import threading
import unittest

import zmq

from common import ResilientReqClient


class TestReqClient(unittest.TestCase):
    def test_req_client_recovers_after_timeout(self) -> None:
        ctx = zmq.Context()
        rep = ctx.socket(zmq.REP)
        rep.RCVTIMEO = 1000
        port = rep.bind_to_random_port("tcp://127.0.0.1")

        client = ResilientReqClient(ctx, "127.0.0.1", port, timeout_ms=100)
        try:
            # 1. Server does not reply -> should return None instead of raising zmq.Again
            self.assertIsNone(client.request({"cmd": "get_telemetry"}))

            # Drain the timed-out request and respond to the next one in a background thread
            def server_once() -> None:
                _ = rep.recv_json()
                rep.send_json({"ok": True, "stale": True})
                req = rep.recv_json()
                rep.send_json({"ok": True, "echo": req["cmd"]})

            t = threading.Thread(target=server_once, daemon=True)
            t.start()

            # 2. Next request on reset REQ socket must succeed without EFSM error
            resp = client.request({"cmd": "ping"})
            t.join(timeout=1.0)
            self.assertEqual(resp, {"ok": True, "echo": "ping"})
        finally:
            client.close()
            rep.close(linger=0)
            ctx.term()


if __name__ == "__main__":
    unittest.main()
