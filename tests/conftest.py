"""Shared pytest configuration.

Tests isolate their state by pointing ``AIRBITER_DATA_DIR`` at ``tmp_path``;
there is no process-wide fixture to set up.
"""
