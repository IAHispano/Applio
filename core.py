"""Compatibility entry point for older launchers and Gradio plugins."""

if __name__ == "__main__":
    import sys
    from frontend.applio_engine import launch_cli

    launch_cli(*sys.argv[1:])
else:
    from frontend.callbacks import *  # noqa: F403
