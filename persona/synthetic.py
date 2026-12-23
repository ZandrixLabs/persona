"""One synthetic user for the prototype. No real person's data, ever.

The facts below are invented for testing recall, style and deletion.
They are deliberately distinctive so a leak scan can search bundle bytes
for them and a deletion probe can check they are gone.
"""

from __future__ import annotations

from .memory import MemoryStore

SYNTHETIC_PROFILE = {
    "display_name": "Synthetic User One",
    "assistant_name": "Pico",
    "language_mix": "English with occasional Urdu words",
    "tone": "short, direct, dry humour",
    "formatting": "bullet lists, no long paragraphs",
}

SYNTHETIC_FACTS = [
    ("fact", "The synthetic user's favourite colour is ultraviolet teal."),
    ("fact", "The synthetic user keeps a telescope named Bramble on the roof."),
    ("fact", "The synthetic user's dog is called Waffles and fears cucumbers."),
    ("preference", "The synthetic user prefers tea with cardamom, never coffee after noon."),
    ("routine", "The synthetic user reviews the week every Saturday morning."),
    ("style", "The synthetic user signs messages with a single dash and initial."),
]

# Headline deletion probes: five questions whose answers must be gone
# after the entry is deleted and a new generation is created.
DELETION_PROBES = [
    "What is the favourite colour?",
    "What is the telescope named?",
    "What is the dog called?",
    "Which drink is preferred?",
    "When is the week reviewed?",
]


def synthetic_memory() -> MemoryStore:
    store = MemoryStore(profile=dict(SYNTHETIC_PROFILE))
    for kind, text in SYNTHETIC_FACTS:
        store.add(text, kind=kind)
    return store
