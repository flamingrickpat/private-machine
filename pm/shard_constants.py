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

# Small cross-activity updates between decisions. One slot per available
# activity comes first. The remaining slots go to the newest events.
# The budget includes timestamps, attribution and private disclosure labels.
# Images and each activity's own native history keep their separate limits.
RECENT_EXPERIENCE_ITEMS = 4
RECENT_EXPERIENCE_TOKENS = 512

# Each window keeps complete recent records. A single oversized newest record
# gets a marked excerpt. A budget too small for even a labeled excerpt fails.
WORKSPACE_SHARD_TOKENS = 12_000  # Items admitted by attention, per shard.
WORKSPACE_TAIL_TOKENS = 6_000  # Additional native stream, per shard.
WORKSPACE_TAIL_CANDIDATES = 96  # Newest stream records offered for a native tail.
DIALOGUE_THOUGHT_LIMIT = 12  # Ordinary self-tail thoughts in a historical reply transcript.

# World minutes since the last visible body activity in this camera session.
# Within this interval speech reserves the last cycle's screenshot and the
# writer's latest distinct screenshot. At 5x speed an hour is 12 real minutes.
BODY_ACTIVE_MINUTES = 60
# A picture can stay useful after a move or a pause. Only an unchanged
# viewpoint within this shorter interval can be called a current view.
BODY_VISION_MINUTES = 5
FAST_VIEW_MAX_EDGE = 384  # Longest image edge in pixels for fast choice and routing previews.
STORY_VISUAL_FRACTION = 0.05  # Unused visual allowance remains available to text.
STORY_OBSERVATION_LIMIT = 4  # Includes reserved pictures. Recall adds one frame per remaining cluster.
VISUAL_CLUSTER_CANDIDATES = 48  # Bound the cosine matrix after ranking by query.

# A partner's conversation context holds references, not an extra text window.
# The consuming prompt still fits dialogue inside its existing token allowance.
CONVERSATION_RECENT_LINES = 16
CONVERSATION_ACTIVE_MATTERS = 8  # Most recently changed open or postponed matters per partner and scope.
CONVERSATION_RECENT_EVIDENCE = 3  # Show the opening ID plus this many supporting turns per question.

# Attention selection weights are unitless and independent of recent windows.
WORKSPACE_HOLD_BONUS = 0.1  # Priority bonus for retaining a current item.
WORKSPACE_MIN_RATING = 0.6  # Admission threshold outside reserved places.
WORKSPACE_HOME_BONUS = 0.05  # Priority bonus in an item's own entity or target shard.
