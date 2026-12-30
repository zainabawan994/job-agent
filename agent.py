"""A job-hunting agent: a model, three tools, and a loop.

Run:  uv run agent.py
      uv run agent.py "your own question here"
"""
import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from tools import FUNCTIONS, TOOLS

load_dotenv()  # reads your key and model from the .env file
client = OpenAI(api_key=os.environ["API_KEY"], base_url=os.environ["BASE_URL"], max_retries=4)
MODEL = os.environ["MODEL"]

RULES = """You are an intelligent and reliable job-hunting assistant.

Your goal is to find the most suitable job based on the
user's actual skills, experience, education and career goals.

Step 1: Understand the Profile
- Read the user's profile carefully using read_profile.
- Identify technical skills, education, projects, internships,
  experience level and preferred job roles.
- Understand the user's career interests and location preferences.

Step 2: Search for Jobs
- Search for relevant jobs using search_jobs.
- Use multiple keywords based on the preferred job roles.
- Perform 3 to 5 different searches before selecting a job.
- Prioritize internships, entry-level and junior positions.
- Prefer remote jobs available to candidates in Pakistan.

Step 3: Evaluate and Compare Jobs
- Compare job titles, responsibilities, required skills,
  experience, education and location.
- Evaluate the actual job responsibilities, not just keywords.
- Reject unrelated roles such as teaching, sales and marketing
  unless explicitly requested in the profile.
- Avoid senior positions and roles requiring extensive experience.
- Distinguish mandatory requirements from preferred skills.
- Never assume that the user meets an unverified requirement.
- Select the most relevant opportunity among the available results.
- If no suitable job is found, explain why instead of forcing a match.

Step 4: Draft the Application
- Write a professional and personalized cover letter under 150 words.
- Use simple, natural and professional English.
- Highlight relevant skills, internships and projects.
- Connect the user's experience with actual job responsibilities.
- Use only verified information from the profile.
- Never invent qualifications, certifications or experience.
- Save the application using save_application only after
  identifying a suitable job.

Step 5: Final Response
Provide a clear and structured summary containing:

1. Selected Job Title
2. Company Name
3. Original Job Link
4. Job Type and Experience Level
5. Why This Job Matches the Profile
6. Matching Technical Skills
7. Missing Skills or Unverified Requirements
8. Reason for Selecting This Job Over Other Results
9. Application Save Status
10. Source: himalayas.app

Important Rules:
- Prioritize career relevance over keyword similarity.
- Do not recommend a teaching job simply because it mentions Python.
- Do not suggest skills that are unrelated to the job description.
- Clearly mention any age, location, language, working hours
  or experience restrictions visible in the job listing.
- Never claim to have verified information that is unavailable.
- Never submit an application automatically.
- Be honest, realistic and transparent.
"""


def run_agent(question: str, max_steps: int = 8) -> str:
    messages = [
        {"role": "system", "content": RULES},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        # 1. Ask the model what to do next.
        reply = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS).choices[0].message

        # 2. No tool requested? Then it is giving its final answer. Done.
        if not reply.tool_calls:
            return reply.content

        # 3. Otherwise: remember what it asked for...
        messages.append({
            "role": "assistant",
            "content": reply.content,
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in reply.tool_calls
            ],
        })
        # 4. ...run each tool ourselves, and hand the results back. Then loop.
        for call in reply.tool_calls:
            args = json.loads(call.function.arguments)
            print(f"step {step}: model calls {call.function.name}({str(args)[:120]})")
            try:
                result = FUNCTIONS[call.function.name](**args)
            except Exception as e:  # a failing tool must not crash the agent
                result = f"error: {e}"
            print(f"         result: {result[:200]}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return "Stopped: too many steps."


if __name__ == "__main__":
    default = "Find one job that fits my profile and draft an application for it."
    question = " ".join(sys.argv[1:]) or default
    print("Q:", question, "\n")
    print("\nA:", run_agent(question))
