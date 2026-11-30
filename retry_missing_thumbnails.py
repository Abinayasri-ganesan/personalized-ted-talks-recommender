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
backup = catalog.with_name(
    f"recommendation_catalog_before_retry_{datetime.now():%Y%m%d_%H%M%S}.csv"
)
shutil.copy2(catalog, backup)
df = pd.read_csv(catalog)
missing = df.index[
    ~df["thumbnail_url"].fillna("").str.startswith("http")
].tolist()
print("Missing thumbnails to retry:", len(missing))
recovered = 0
for count, i in enumerate(missing, start=1):
    url = str(df.at[i, "url"]).strip()
    url = url.replace("\\n", "").replace("\n", "").strip()
    for attempt in range(1, 4):
        try:
            api = (
                "https://www.ted.com/services/v1/oembed.json?url="
                + urllib.parse.quote(url, safe="")
            )
            request = urllib.request.Request(
                api,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.loads(response.read().decode("utf-8"))
            thumbnail = data.get("thumbnail_url")
            if thumbnail:
                df.at[i, "thumbnail_url"] = thumbnail
                df.to_csv(catalog, index=False)
                recovered += 1
                print(f"Recovered row {i + 1} ({count}/{len(missing)})")
                break
            print(f"No thumbnail returned for row {i + 1}")
            break
        except Exception as error:
            print(f"Row {i + 1}, attempt {attempt}: {error}")
            if attempt < 3:
                time.sleep(3)
    time.sleep(1)
df.to_csv(catalog, index=False)
remaining = (~df["thumbnail_url"].fillna("").str.startswith("http")).sum()
print("\nRETRY COMPLETED")
print("New thumbnails recovered:", recovered)
print("Still missing:", remaining)
print("Catalog:", catalog)
print("Backup:", backup)
