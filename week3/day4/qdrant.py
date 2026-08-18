import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

print("Connection to qdrant cloud!")

COLLECTION_NAME = "knowledge"
EMBEDDING_SIZE = 384


# Delete collection if it already exists
if client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    client.delete_collection(COLLECTION_NAME)

# Create collection
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE,
    ),
)


print(f"Created collection: {COLLECTION_NAME}")
print(f"Vector size: {EMBEDDING_SIZE}")
print("Distance: COSINE")


# Part 4 - Load our Knowledge
with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip()
    ]

print(f"Loaded {len(documents)} documnets")


# Part 5 - Create Embeddings
print("Loading embedding model....")

# model = SentenceTransformer("all-MiniLM-L6-v2")  #384
model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

print("Embedding model ready!")

embeddings = model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")


# Part 6 - Create Qdrant Points
points = []

for i, embedding in enumerate(embeddings):

    point = PointStruct(
        id = i + 1,
        vector = embedding.tolist(),
        payload = {
            "text": documents[i]
        }
    )
    points.append(point)



# Part 7 - Upload to Qdraant
client.upsert(  # upload + insert (if point not available then upload othervise ignore them)
    collection_name = COLLECTION_NAME,
    points = points
)

print(f"Uploaded {len(points)} documents to Qdrant!")


# Part 8 - Search Qdrant
def search(query, top_k=3):

    # Convert the question into an embedding
    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True,
    ).points

    return results


# Part 9 - Test Search
query = "Employes How much money get as Internet allowance each month?"

results = search(query, top_k=3)

print("\nSearch results:")

for result in results:
    print(f"Score: {result.score:.3f}")
    print(result.payload["text"])



# Part 10 - Connect to Groq
groq_client = Groq(
    api_key = GROQ_API_KEY
)

# Part 11 - Ask the LLM
def ask_llm(question, context):

    prompt = f"""
Answer the question using only the information provided below.

Context:
{context}

Question:
{question}

If th answer is not present in the context, say:
"I don't know based on the provided information."
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer only using the provided context."
            },

            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# Part 12 - Complete RAG PIPELINE

question = "Employes How much money get as Internet allowance each month?"

results = search(question, top_k=3)


# Extract text from the search results
context = "\n".join(
    result.payload["text"]
    for result in results
)


answer = ask_llm(question, context)

print("\nFinal Answer:")
print(answer)