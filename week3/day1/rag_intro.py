import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
api_key=os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API Key is not found!")

client=Groq(api_key=api_key)
model="llama-3.3-70b-versatile"


# step 1
Knowledge_base={
    "age" : "The Age of Alok Kumar is 21 years",
    "net worth": "The net woth of Alok Kumar is 10Lakhs"
}

# step 2 Retreieval
def retrieve_info(question):
    question=question.lower()
    context = []

    if "age" in question:
        context.append(Knowledge_base["age"])

    if "net worth" in question:
        context.append(Knowledge_base["net worth"])

    if context:
        return "\n".join(context)

    return None



def ask_llm(question):
    context=retrieve_info(question)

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
    response=client.chat.completions.create(model=model, messages=messages)
    answer=response.choices[0].message.content
    return answer


question="how oldest Alok Kumar?"
print(ask_llm(question))