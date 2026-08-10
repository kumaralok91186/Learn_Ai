import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API Key is not found!")

client=Groq(api_key=my_api_key)

model="llama-3.3-70b-versatile"
role="user"



# Structure it
from pydantic import BaseModel
class Ticket(BaseModel):
    name:str
    email:str
    issue:str

schema=Ticket.model_json_schema()

response_format={
    "type": "json_object"
}

system_prompt=f"""
Extract the personal informtion from the ticket strictly based on this schema and give a json output. {schema}
"""

message_system={
    "role": "system",
    "content": system_prompt
}


text="Hello My name is Alok Kumar. I have an iphone which is not working at all. My address is delhi. my email is alok@gmail.com, my phone mumber is 788092, my college name abes Engineering college ghaziabad"

prompt=f"""
This is customer ticket. Please extract the personal information from this {text}
"""
message={
    "role": role,
    "content": prompt
}

messages=[message_system, message]

response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)
# print(response)


print("------------------------------------------------------------")

answer = response.choices[0].message.content
print(answer)


# isko kise padhte hai
import json
raw_json=answer
data_file=json.loads(raw_json)
ticket=Ticket(**data_file)

print(ticket.name)
print(ticket.email)
print(ticket.issue)


# HomeWork

# take resume in pdf or word
# have hr give you a list of things like skill, experience, projects
# Extract against the Hr list
# Generate a percentage of matching