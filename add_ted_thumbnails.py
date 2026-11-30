import pandas as pd
import urllib.request
import urllib.parse
import json
import time
import shutil
from pathlib import Path
from datetime import datetime
catalog = Path(
    r"C:\Users\acer\OneDrive\Desktop\Microsoft Copilot Chat Files\ted_talks_milestone_3_completed\ted_talks_recommender_package\models\recommendation_catalog.csv"
)
if not catalog.exists():
    raise FileNotFoundError(f"Catalog not found: {catalog}")
backup = catalog.with_name(
    f"recommendation_catalog_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
)
shutil.copy2(catalog, backup)
print("Backup created:", backup)
df = pd.read_csv(catalog)
if "thumbnail_url" not in df.columns:
    df["thumbnail_url"] = ""
total = len(df)
success = 0
failed = 0
for i, row in df.iterrows():
    existing = row.get("thumbnail_url", "")
    if isinstance(existing, str) and existing.startswith("http"):
        success += 1
        continue
    url = row.get("url", "")
    if not isinstance(url, str) or not url.startswith("http"):
        failed += 1
        continue
    try:
        api = (
            "https://www.ted.com/services/v1/oembed.json?url="
            + urllib.parse.quote(url, safe="")
        )
        request = urllib.request.Request(
            api,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
        thumbnail = data.get("thumbnail_url")
        if thumbnail:
            df.at[i, "thumbnail_url"] = thumbnail
            success += 1
        else:
            failed += 1
    except Exception as error:
        failed += 1
        print(f"Could not retrieve row {i + 1}: {error}")
    if (i + 1) % 25 == 0:
        df.to_csv(catalog, index=False)
        print(f"Processed {i + 1}/{total} talks | Success: {success} | Failed: {failed}")
    time.sleep(0.3)
df.to_csv(catalog, index=False)
print("\nTHUMBNAIL UPDATE COMPLETED")
print("Total talks:", total)
print("Thumbnails retrieved or already present:", success)
print("Failed or unavailable:", failed)
print("Updated catalog:", catalog)
print("Backup:", backup)
