import time
import random
import urllib.request
import json
import pandas as pd

# 1. Read REAL genes from your LINCS library
df = pd.read_parquet("data/lincs_subset.parquet")
genes = df.index.astype(str).tolist()
print(f"Loaded {len(genes)} real genes from data/lincs_subset.parquet")

sig_rows = [{"gene": g, "score": round(random.uniform(-3.0, 3.0), 4)} for g in genes]

# Save CSV so you can also upload it to index.html
pd.DataFrame(sig_rows).to_csv("data/real_full_signature.csv", index=False)
print(f"Saved data/real_full_signature.csv ({len(sig_rows)} real genes)")

# 2. Send the heavy job (n_perm=2000) to your running FastAPI server
url = "http://127.0.0.1:8000/jobs/rank"
payload = json.dumps({
    "signature": sig_rows,
    "remove_ieg": True,
    "n_perm": 2000
}).encode("utf-8")

req = urllib.request.Request(
    url,
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

t0 = time.time()
with urllib.request.urlopen(req) as resp:
    job = json.loads(resp.read().decode())
job_id = job["job_id"]
print(f"Queued job {job_id} in {time.time() - t0:.2f}s — polling...")

while True:
    with urllib.request.urlopen(f"http://127.0.0.1:8000/jobs/{job_id}") as resp:
        status_data = json.loads(resp.read().decode())
    if status_data["status"] in ("completed", "failed"):
        elapsed = time.time() - t0
        print(f"Status: {status_data['status']} in {elapsed:.2f}s")
        if status_data["status"] == "completed":
            ranking = status_data["result"].get("ranking", [])
            print(f"Total drugs ranked: {len(ranking)}")
            print("Top 5 drugs:", ranking[:5])
        else:
            print("Error:", status_data.get("error"))
        break
    time.sleep(0.3)