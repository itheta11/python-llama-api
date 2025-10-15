import csv
import requests
from qdrant_client import QdrantClient
from qdrant_client.http import models


# identifier,name,unique_name,key_bcci,key_bcci_2,key_bigbash,key_cricbuzz,key_cricheroes,key_crichq,key_cricinfo,key_cricinfo_2,key_cricinfo_3,key_cricingif,key_cricketarchive,key_cricketarchive_2,key_cricketworld,key_nvplay,key_nvplay_2,key_opta,key_opta_2,key_pulse,key_pulse_2


client = QdrantClient(host="localhost", port=6333)

client.recreate_collection(
    collection_name="cricketers",
    vectors_config=models.VectorParams(size=4096, distance=models.Distance.COSINE)
)

def get_embeding(text: str):
    response = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "llama3:8b", "input": text}
    )

    data = response.json()
    return data["embedding"]

with open("./data/people.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        text = f"{row['title']} - {row['description']}"
        emb = get_embedding(text)

        client.upsert(
            collection_name="my_data",
            points=[
                models.PointStruct(
                    id=int(row["id"]),
                    vector=emb,
                    payload={"title": row["title"], "description": row["description"]}
                )
            ]
        )