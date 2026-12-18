"""Compatibility CLI shim for ``python -m portal.restart``."""

from portal.update import restart_main as main

__all__ = ["main"]

if __name__ == "__main__":
    main()
