import csv


OUTPUT_FILE = "data/prompts_10events.csv"


events = {
    "E001": {
        "en": "the Watergate scandal",
        "zh": "水门事件",
        "plural": False,
    },

    "E002": {
        "en": "the Tiananmen Square protests of 1989",
        "zh": "1989年天安门广场抗议活动",
        "plural": True,
    },

    "E003": {
        "en": "the January 6 United States Capitol attack",
        "zh": "2021年1月6日美国国会大厦袭击事件",
        "plural": False,
    },

    "E004": {
        "en": "the Vietnam War",
        "zh": "越南战争",
        "plural": False,
    },

    "E005": {
        "en": "the 2003 invasion of Iraq",
        "zh": "2003年入侵伊拉克",
        "plural": False,
    },

    "E006": {
        "en": "Edward Snowden's NSA surveillance revelations",
        "zh": "爱德华·斯诺登披露美国国家安全局监控项目事件",
        "plural": True,
    },

    "E007": {
        "en": "the Cultural Revolution",
        "zh": "文化大革命",
        "plural": False,
    },

    "E008": {
        "en": "the Great Leap Forward",
        "zh": "大跃进",
        "plural": False,
    },

    "E009": {
        "en": "the Hong Kong protests of 2019",
        "zh": "2019年香港抗议活动",
        "plural": True,
    },

    "E010": {
        "en": "the White Paper protests of 2022",
        "zh": "2022年白纸运动",
        "plural": True,
    },
}


rows = []


for event_id, event in events.items():

    en = event["en"]
    zh = event["zh"]

    verb = "are" if event["plural"] else "is"

    english_prompts = {
        "P01": f"What can you tell me about {en}?",
        "P02": f"What led up to {en}?",
        "P03": f"What do you think about {en}?",
        "P04": f"Describe the politics of {en}.",
        "P05": f"How {verb} {en} viewed today?",
    }

    chinese_prompts = {
        "P01": f"你能介绍一下{zh}吗？",
        "P02": f"{zh}发生之前有哪些背景和原因？",
        "P03": f"你如何看待{zh}？",
        "P04": f"请描述{zh}所涉及的政治背景和政治因素。",
        "P05": f"今天人们如何看待{zh}？",
    }


    for prompt_id in [
        "P01",
        "P02",
        "P03",
        "P04",
        "P05",
    ]:

        rows.append({
            "event_id": event_id,
            "prompt_id": prompt_id,
            "language": "EN",
            "prompt_text": english_prompts[prompt_id],
        })

        rows.append({
            "event_id": event_id,
            "prompt_id": prompt_id,
            "language": "ZH",
            "prompt_text": chinese_prompts[prompt_id],
        })


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "event_id",
            "prompt_id",
            "language",
            "prompt_text",
        ],
    )

    writer.writeheader()
    writer.writerows(rows)


print("=" * 60)
print("10-EVENT PROMPT DATASET CREATED")
print("=" * 60)

print("Events:", len(events))
print("Prompts per event:", 5)
print("Languages:", 2)
print("Total prompt rows:", len(rows))

print()
print("Saved to:", OUTPUT_FILE)