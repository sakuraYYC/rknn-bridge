"""CLI shim. For standalone use on an RK3588 copy rknn_bridge/schedule_pairs.py."""

from rknn_bridge.schedule_pairs import collect, main

__all__ = ("collect", "main")

if __name__ == "__main__":
    main()
