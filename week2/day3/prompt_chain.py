import os
from pathlib import Path
from time import sleep
from dotenv import load_dotenv
from groq import Groq
import re



load_dotenv()
my_api_key=os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai")

client=Groq(api_key=my_api_key)
model = "llama-3.3-70b-versatile"

JD="""
You are hiring a Backend Python Developer.

Requirements:
- Strong Python
- FastAPI or Django
- PostgreSQL
- Docker
- AWS
- REST APIs
- 2+ years of exprerience
"""

RESUME="""
Name: Rahul SHarma


Experience:
3 years as a Software Developer.

Skills:
Python, FastAPI, MySQL, Docker,
REST APIs, Git

Projects:
Built a food delivery backend using FastAPI and MySQL.
Deployed applications using Docker.
"""

def ask_llm(system_prompt, user_prompt):
    sys_msg={
        "role":"system",
        "content": system_prompt
    }

    user_msg={
        "role":"user",
        "content":user_prompt
    }

    messages=[sys_msg, user_msg]

    response=client.chat.completions.create(model=model, messages=messages)
    answer=response.choices[0].message.content
    return answer


def step1_res_extract():
    print("Step1")
    system_prompt="""
    Your are a professional HR assistant. Extract the skills from the candidates resume provided.
    Only return the skills no other infomations. Do not invent any skills by yourself.
    Output Formate:
    Skills should be separated by commas. Just return comma separated skills do not return any other filler information
    """
    user_prompt=f"""
    Extract the skills from this resume:
    {RESUME}
    """
    return ask_llm(system_prompt, user_prompt)

def step2_JD_extract():
    print("Step2")
    system_prompt="""
    Your are a professional HR assistant. Extract the skills from the job description provided.
    Only return the skills no other infomations. Do not invent any skillsby yourself.
    Output Formate:
    Skills should be separated by commas. Just return comma separated skills do not return any other filler information
    """
    user_prompt=f"""
    Extract the skills from this JD:
    {JD}
    """
    return ask_llm(system_prompt, user_prompt)

def step3_match(candidate, jd):
    print("step3")
    system_prompt="""
    You are a professional HR assistant. compare the skills of candidate and the skills required in the JD and produce a final score
    between 1 and 100. also produce a short verdict whther the candidate is a good fit for the role.
    """
    
    user_prompt=f"""
    Compare and match the skills
    JD:
    {jd}
    Candidate:
    {candidate}
    """
    return ask_llm(system_prompt, user_prompt)

candidate=step1_res_extract()
sleep(2)
jd=step2_JD_extract()
sleep(2)
score=step3_match(candidate, jd)
print(score)