import json

with open("web/public/data/v1/catalog.json", "r", encoding="utf-8") as f:
    cat = json.load(f)

print(f"Total storms: {len(cat['storms'])}")
for s in cat["storms"]:
    print(f"{s['storm_id']}: {s['storm_name']} (Season {s['season']}, Basin {s['basin']}, Peak {s['peak_vmax_kt']} kt)")

