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
prompt1="Hi!"
prompt2="Explain time travel in detail but under 100 words"
prompt3="Write a 1000 word essay on Machine Learning"

prompts = [prompt1, prompt2, prompt3]
for prompt in prompts:
    message={
        "role": role,
        "content": prompt
    }
    messages=[message]
    response=client.chat.completions.create(model=model, messages=messages, max_tokens=5000)
    usage=response.usage
    print(f"Prompt: {prompt} -->Your token: {usage.prompt_tokens} completion_tokens: {usage.completion_tokens} Finish Reason: {response.choices[0].finish_reason}")

# message={
#     "role": role,
#     "content": prompt
# }

# messages=[message_system, message]

# # Temperature by default is 0 meaning safe. range is 0 to 2
# response=clien.chat.completions.create(model=model, messages=messages, temperature=1)
# print(response)


# print("------------------------------------------------------------")

# answer = response.choices[0].message.content
# print(answer)