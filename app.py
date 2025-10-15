import csv
import requests
from qdrant_client import QdrantClient
from qdrant_client.http import models
import uuid
from sentence_transformers import SentenceTransformer
import pandas as pd
from tqdm import tqdm


# identifier,name,unique_name,key_bcci,key_bcci_2,key_bigbash,key_cricbuzz,key_cricheroes,key_crichq,key_cricinfo,key_cricinfo_2,key_cricinfo_3,key_cricingif,key_cricketarchive,key_cricketarchive_2,key_cricketworld,key_nvplay,key_nvplay_2,key_opta,key_opta_2,key_pulse,key_pulse_2
collection_name = "palyers"
file_name="./data/players.csv"
model = SentenceTransformer("intfloat/e5-large-v2")
client = QdrantClient(host="host.docker.internal", port=6333)

client.recreate_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE)
)

def get_embeding(text: str):
    response = requests.post(
        "http://host.docker.internal:11434/api/embed",
        json={"model": "nomic-embed-text:v1.5", "input": text}
    )

    res = response.json()
    # Handle both possible response types
    if "embedding" in res:
        return res["embedding"]
    elif "embeddings" in res:
        return res["embeddings"][0]
    else:
        raise ValueError(f"Unexpected response: {res}")

# with open("./data/people.csv", "r", encoding="utf-8") as f:
#     reader = csv.DictReader(f)
#     for row in reader:
#         text = f"Player name - {row['name']}"
#         emb = get_embeding(text)

#         client.upsert(
#             collection_name="cricketers",
#             points=[
#                 models.PointStruct(
#                     id= str(uuid.uuid4()),
#                     vector=emb,
#                     payload={"identifier": row["identifier"], "player": row["name"]}
#                 )
#             ]
#         )

def combine_player_data(df: pd.DataFrame) -> list[str]:
    # columns of players.csv file id,firstname,lastname,fullname,image_path,dateofbirth,gender,battingstyle,bowlingstyle,position,updated_at,continent_id,continent_name,country_id,country_name,country_image_path
    def make_sentence(player_dict):
        fullname = player_dict["fullname"]
        position = player_dict["position"]
        image_path = player_dict["image_path"]
        dateofbirth = player_dict["dateofbirth"]
        gender = "male" if player_dict["gender"] == "m" else "female"
        battingstyle = player_dict["battingstyle"]
        bowlingstyle = player_dict["bowlingstyle"]
        country_name = player_dict["country_name"]
        combined_texts = f"{fullname}, hailing from {country_name} is a {position}, with batting style - {battingstyle} and bowling style - {bowlingstyle}. He is born on {dateofbirth}. Gender : {gender}, His picture - {image_path}"
        return combined_texts
    
    return df.apply(make_sentence, axis=1).tolist()

# ================== PROCESSING ==================

TEXT_COLUMN = "id"
id_counter = 0



for chunk in tqdm(pd.read_csv(file_name, chunksize=500)):
    # Make sure the text column exists
    if TEXT_COLUMN not in chunk.columns:
        raise ValueError(f"Column '{TEXT_COLUMN}' not found in CSV.")

    texts = combine_player_data(chunk)
    embeddings = model.encode(texts, show_progress_bar=False)

    payloads = chunk.to_dict(orient="records")

    # Build points for Qdrant
    points = [
        models.PointStruct(id=id_counter + i, vector=vector, payload=payload)
        for i, vector, payload in zip(range(len(embeddings)), embeddings, payloads)
    ]

    # Upsert to Qdrant
    client.upsert(collection_name=collection_name, points=points)
    id_counter += len(points)
print("Embedding complete")

# from flask import Flask
# from PyPDF2 import PdfReader
# from ollama import Client
# app = Flask(__name__)

# @app.route("/")
# def hello():
#     return "Hello Python api!"

# @app.route("/extractPdf")
# def extractPdf():
#     reader = PdfReader("./data/Test2.pdf")
#     page = reader.pages[0]
#     content = page.extract_text()
#     client = Client(host='host.docker.internal:11434')
#     response = client.chat(
#         model='llama3:8b',
#         messages=[
#             {'role': 'user', 'content': 'Explain large language models in simple terms.'},
#         ],
#     )

#     return response['message']['content']

# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=5001, debug=True)

