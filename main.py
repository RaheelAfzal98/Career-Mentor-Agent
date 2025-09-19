import os
import asyncio
from dotenv import load_dotenv
from agents import (
    Agent, Runner, AsyncOpenAI,
    OpenAIChatCompletionsModel, function_tool,
    RunConfig,
    ModelSettings
)

# ==============================
# Load Environment & Config
# ==============================
load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=client
)

config = RunConfig(model=model, tracing_disabled=True)


# ==============================
# Agents
# ==============================

career_agent = Agent(
    name="CareerAdvisor",
    instructions="Analyze the user's interests and recommend the most suitable career field briefly.",
    model=model
)

Skills_agent = Agent(
    name="SkillsAgent",
    instructions="Suggest essential skills required briefly for the selected career path.",
    model=model,

)

jobs_agent = Agent(
    name="JobGuide",
    instructions="Suggest job titles briefly in the selected career path.",
    model=model
)


# ==============================
# Main Program
# ==============================

async def career_chat():
    print("\n🎓 Welcome to Career Mentor Agent!\n")

    while True:
        interest = input("📝 Share your interests ➡ ").strip()
        if not interest:
            print("⚠️ Please enter something meaningful.")
            continue

        # Step 1: Suggest Career
        res1 = await Runner.run(career_agent, interest, run_config=config)
        field = res1.final_output.strip()
        print(f"\n📌 Suggested Career: {field}")
        
        # Step 2: Show Skills
        res2 = await Runner.run(Skills_agent, field, run_config=config)
        print(f"\n📚 Required Skills:\n{res2.final_output}")

        # Step 3: Suggest Jobs
        res3 = await Runner.run(jobs_agent, field, run_config=config)
        print(f"\n💼 Possible Job Roles:\n{res3.final_output}")

        again = input("\n🔁 Do you want to explore another career? (yes/no): ").lower()
        if again not in ("yes", "y"):
            print("\n🙌 Thanks for exploring with Career Path Mentor. Good luck!")
            break


def main():
    asyncio.run(career_chat())


if __name__ == "__main__":
    main()
