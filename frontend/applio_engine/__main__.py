import sys
from . import launch_cli


def main():
    launch_cli(*sys.argv[1:])


if __name__ == "__main__":
    main()
