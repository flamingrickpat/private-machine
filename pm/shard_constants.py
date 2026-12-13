"""Workspace shard settings. Restart workers after changing a value.

Token limits count rendered text with pm.context_render.tokens.text_tokens.
Larger windows increase prompt size, latency and input cost. A request using
several shards pays for each recent event once. Model input and output limits
still apply to the assembled prompt.
"""

# ============================================================================
# RECENT INNER THOUGHTS ON EVERY SHARD, INCLUDING ENTITY SHARDS
# ============================================================================
# False disables only the extra window. Inner cognition still runs, saves
# thoughts and can recall them through ordinary memory with disclosure labels.
ENABLE_RECENT_INNER_THOUGHTS = True
RECENT_INNER_THOUGHT_TOKENS = 1_000  # Includes private labels, dates and candid summaries.

# Self and workflow shards share recent public speech. Disabling this window
# leaves each entity's own refreshed conversation in its native tail.
ENABLE_RECENT_PUBLIC_DIALOGUE = True
RECENT_PUBLIC_DIALOGUE_TOKENS = 2_000  # Includes heading, dates, speakers and listeners.

# Each window keeps complete recent records. A single oversized newest record
# gets a marked excerpt. A budget too small for even a labeled excerpt fails.
WORKSPACE_SHARD_TOKENS = 12_000  # Items admitted by attention, per shard.
WORKSPACE_TAIL_TOKENS = 6_000  # Additional native stream, per shard.
WORKSPACE_TAIL_CANDIDATES = 96  # Newest stream records offered for a native tail.
DIALOGUE_THOUGHT_LIMIT = 12  # Ordinary self-tail thoughts in a historical reply transcript.

# Attention selection weights are unitless and independent of recent windows.
WORKSPACE_HOLD_BONUS = 0.1  # Priority bonus for retaining a current item.
WORKSPACE_MIN_RATING = 0.6  # Admission threshold outside reserved places.
WORKSPACE_HOME_BONUS = 0.05  # Priority bonus in an item's own entity or target shard.
