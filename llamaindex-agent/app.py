import os

from dotenv import load_dotenv
from smolagents import CodeAgent, OpenAIServerModel

from retriever import load_guest_dataset
from tools import (
    search_tool,
    weather_info_tool,
    hub_stats_tool
)


# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError(
        "Gemini API key not found. Check your .env file."
    )


# Initialize Gemini model through its OpenAI-compatible endpoint
model = OpenAIServerModel(
    model_id="gemini-3.5-flash-lite",
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=api_key,
    temperature=0.2
)


# Load guest information retriever
print("\nLoading guest information...")
guest_info_tool = load_guest_dataset()


# Assemble Alfred
alfred = CodeAgent(
    tools=[
        guest_info_tool,
        weather_info_tool,
        hub_stats_tool,
        search_tool
    ],
    model=model,
    add_base_tools=True,
    planning_interval=3
)


def run_alfred(query):

    print("\n" + "=" * 65)
    print("USER:", query)
    print("=" * 65)

    response = alfred.run(query)

    print("\nALFRED'S RESPONSE:")
    print(response)


if __name__ == "__main__":

    print("\n" + "=" * 65)
    print("WELCOME TO ALFRED, YOUR GALA ASSISTANT")
    print("=" * 65)

    run_alfred(
        "Tell me about Lady Ada Lovelace."
    )

    run_alfred(
        "What is the weather like in Paris tonight?"
    )

    run_alfred(
        "What is the most popular model from Qwen on Hugging Face?"
    )

    run_alfred(
        "Help me prepare for a conversation with Dr. Nikola Tesla "
        "about recent advancements in wireless energy. "
        "Use his guest information and search the web for relevant developments."
    )

    print("\n" + "=" * 65)
    print("ALFRED SESSION COMPLETED")
    print("=" * 65)

print("\n========== MEMORY TEST ==========")

response1 = alfred.run(
    "Tell me about Lady Ada Lovelace."
)

print("\nFIRST RESPONSE:")
print(response1)

response2 = alfred.run(
    "What is her relationship with me?",
    reset=False
)

print("\nSECOND RESPONSE:")
print(response2)

print("\n========== MEMORY TEST COMPLETED ==========")