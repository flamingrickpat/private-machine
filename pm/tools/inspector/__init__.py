"""Inspect the records, cycles, model calls and optimization history of a character home.

MemoryIndex loads checkpoint records on demand. GhostActivity joins persisted
call and profiler receipts. The static workspace reads these projections through
simulation.ghost_inspector.GhostInspector at either debugger mount.
"""
