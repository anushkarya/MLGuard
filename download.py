import os
from adaption import Adaption

print("Starting download...")

api_key = os.environ.get("ADAPTION_API_KEY")

if not api_key:
    print("ERROR: API key not found.")
    exit()

print("API key found.")

client = Adaption(api_key=api_key)

dataset_id = "d41b5841-d284-4190-9b98-ed19432c975c"

print("Connecting to Adaption...")

download = client.datasets.download(dataset_id)

print("Saving dataset...")

download.write_to_file("dataset.csv")

print("Dataset downloaded successfully!")