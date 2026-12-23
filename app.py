import os

from dotenv import load_dotenv

from smolagents import (
    CodeAgent,
    DuckDuckGoSearchTool,
    OpenAIModel,
    GradioUI,
)

from tools.custom_tools import (
    get_current_time_in_timezone,
    analyze_text,
)


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY not found. Configure it in your environment or .env file."
    )


# --------------------------------------------------
# 2. Initialize Gemini LLM
# --------------------------------------------------

MODEL_ID = "gemini-3.5-flash-lite"

model = OpenAIModel(
    model_id=MODEL_ID,
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=GEMINI_API_KEY,
    max_tokens=2096,
    temperature=0.2,
)


# --------------------------------------------------
# 3. Initialize tools
# --------------------------------------------------

search_tool = DuckDuckGoSearchTool()

tools = [
    search_tool,
    get_current_time_in_timezone,
    analyze_text,
]


# --------------------------------------------------
# 4. Initialize CodeAgent
# --------------------------------------------------

agent = CodeAgent(
    model=model,
    tools=tools,
    max_steps=6,
    verbosity_level=2,
)


# --------------------------------------------------
# 5. Launch Gradio interface
# --------------------------------------------------

if __name__ == "__main__":

    print("Initializing smolagents...")
    print(f"Model: {MODEL_ID}")
    print(f"Registered tools: {len(tools)}")

    GradioUI(agent).launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
