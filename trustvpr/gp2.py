"""Keep the original GP2 module and command available."""

from .benchmark import main, run

__all__ = ["main", "run"]


if __name__ == "__main__":
    main()
