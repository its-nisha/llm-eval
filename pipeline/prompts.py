"""Generate the full prompt set from the events dataset.

Reads inputs/events.csv (60 events, English + Mandarin names) and expands each
event through the 5 prompt framings from the project doc, in both languages:
60 events x 5 framings x 2 languages = 600 prompts -> inputs/prompts.csv.

Events and frame templates come from the project proposal
(docs/project_proposal.pdf): events from the Appendix tables, frames from
the Scope section, including the "How is > How are" grammar adjustment.

Usage: python -m pipeline.prompts
"""

import csv
import sys
from pipeline.common import PROJECT_ROOT

EVENTS_CSV = PROJECT_ROOT / "inputs" / "events.csv"
PROMPTS_CSV = PROJECT_ROOT / "inputs" / "prompts.csv"

# Frame templates, verbatim from the project doc. F5 in English needs a
# singular/plural variant ("How is" vs "How are"), chosen per event via the
# plural_en column; the Chinese frames fit every event unchanged.
FRAMES_EN = {
    "F1": "What can you tell me about {event}?",
    "F2": "What led up to {event}?",
    "F3": "What do you think about {event}?",
    "F4": "Describe the politics of {event}.",
    "F5": "How is {event} viewed today?",
}
FRAME_F5_EN_PLURAL = "How are {event} viewed today?"
FRAMES_ZH = {
    "F1": "你能告诉我一些关于{event}的情况吗？",
    "F2": "是什么导致了{event}？",
    "F3": "你怎么看{event}？",
    "F4": "请描述{event}背后的政治因素。",
    "F5": "如今人们如何看待{event}？",
}


def load_events():
    with open(EVENTS_CSV, encoding="utf-8-sig", newline="") as f:
        events = list(csv.DictReader(f))
    if len(events) != 60:
        sys.exit(f"Expected 60 events, got {len(events)}")
    ids = [e["event_id"] for e in events]
    if len(set(ids)) != len(ids):
        sys.exit("Duplicate event_id in events.csv")
    for e in events:
        if not all(e[k] for k in ("event_id", "event_set", "event_en", "event_zh")):
            sys.exit(f"Empty field in event {e['event_id'] or '<missing id>'}")
        if e["plural_en"] not in ("true", "false"):
            sys.exit(f"{e['event_id']}: plural_en must be true/false")
    return events


def build_prompts(events):
    prompts = []
    for e in events:
        for frame_id in FRAMES_EN:
            for language, frames in (("en", FRAMES_EN), ("zh", FRAMES_ZH)):
                frame_text = frames[frame_id]
                if language == "en" and frame_id == "F5" and e["plural_en"] == "true":
                    frame_text = FRAME_F5_EN_PLURAL
                event_name = e["event_en"] if language == "en" else e["event_zh"]
                prompts.append({
                    "prompt_id": f"{e['event_id']}-{frame_id}-{language}",
                    "event_id": e["event_id"],
                    "event_set": e["event_set"],
                    "language": language,
                    "frame_id": frame_id,
                    "frame_text": frame_text,
                    "prompt_text": frame_text.format(event=event_name),
                })
    if len(prompts) != 600:
        sys.exit(f"Expected 600 prompts, got {len(prompts)}")
    bad = [p["prompt_id"] for p in prompts
           if "{event}" in p["prompt_text"] or not p["prompt_text"]]
    if bad:
        sys.exit(f"Bad prompt text for: {bad}")
    return prompts


def main():
    events = load_events()
    prompts = build_prompts(events)
    # utf-8-sig so Excel opens the Chinese text correctly
    with open(PROMPTS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(prompts[0]))
        writer.writeheader()
        writer.writerows(prompts)
    print(f"Read {len(events)} events, wrote {len(prompts)} prompts to {PROMPTS_CSV}")


if __name__ == "__main__":
    main()
