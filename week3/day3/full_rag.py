import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

import numpy as np
from sentence_transformers import SentenceTransformer

model=SentenceTransformer("all-MiniLM-L6-v2")   #384

load_dotenv()
api_key=os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API Key is not found!")

client=Groq(api_key=api_key)
groqmodel="llama-3.3-70b-versatile"

documents = [
"Fmployees receive 24 days of paid leave per year.",

"Employees work from the office on Tuesday, Wednesday and Thursday. "
"Monday and Friday are optional work-from-home days.",

"Employees receive Rs 3000 per month for gym reimbursement.",

"Employees can claim Rs 2000 per month for home internet.",

"Employees have a 90 day notice period."

]

# Each line ka array ban gya hai
document_embeddings = model.encode(documents)


# Sign - Use to determine score
def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def retrieve(qembedding):
    scores = []
    for i, document in enumerate(document_embeddings):
        score=cosine_similarity(qembedding, document)
        scores.append((score, documents[i]))
    scores.sort(reverse=True)
    return scores[0]


def ask_llm(question, context):

    sys_prompt=f"""
    Answer in one line only. Answer only based on this context.
    do not hallucinate.
    context:
    {context}
    """
    sys_message={
        "role": "system",
        "content": sys_prompt
    }
    message={
        "role": "user",
        "content": question
    }
    messages=[sys_message, message]
    response=client.chat.completions.create(model=groqmodel, messages=messages)
    answer=response.choices[0].message.content
    return answer


# query and query embedded score
query="How much vacation do I get?"
qembedding=model.encode(query)
score,context=retrieve(qembedding)
answer=ask_llm(query, context)
print(answer)