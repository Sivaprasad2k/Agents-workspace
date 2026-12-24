import random

from smolagents import Tool, DuckDuckGoSearchTool
from huggingface_hub import list_models


search_tool = DuckDuckGoSearchTool()


class WeatherInfoTool(Tool):

    name = "weather_info"

    description = (
        "Fetches dummy weather information "
        "for a given location."
    )

    inputs = {
        "location": {
            "type": "string",
            "description": "The location to get weather information for."
        }
    }

    output_type = "string"

    def forward(self, location: str):

        weather_conditions = [
            {"condition": "Rainy", "temp_c": 15},
            {"condition": "Clear", "temp_c": 25},
            {"condition": "Windy", "temp_c": 20}
        ]

        data = random.choice(weather_conditions)

        return (
            f"Weather in {location}: "
            f"{data['condition']}, {data['temp_c']}°C"
        )


class HubStatsTool(Tool):

    name = "hub_stats"

    description = (
        "Fetches the most downloaded model from "
        "a specific author on the Hugging Face Hub."
    )

    inputs = {
        "author": {
            "type": "string",
            "description": (
                "The username or organization "
                "whose models should be searched."
            )
        }
    }

    output_type = "string"

    def forward(self, author: str):

        try:

            models = list(
                list_models(
                    author=author,
                    sort="downloads",
                    limit=1
                )
            )

            if models:

                model = models[0]

                return (
                    f"The most downloaded model by {author} "
                    f"is {model.id} with "
                    f"{model.downloads:,} downloads."
                )

            return f"No models found for author {author}."

        except Exception as error:

            return (
                f"Error fetching models for {author}: "
                f"{str(error)}"
            )


weather_info_tool = WeatherInfoTool()
hub_stats_tool = HubStatsTool()


if __name__ == "__main__":

    print("\n========== ALFRED TOOL TESTING ==========")

    print("\n1. Testing Weather Tool")
    print(weather_info_tool.forward("Paris"))

    print("\n2. Testing Hugging Face Hub Stats Tool")
    print(hub_stats_tool.forward("facebook"))

    print("\n3. Testing DuckDuckGo Search Tool")
    print(search_tool("Who is the current President of France?"))

    print("\n========== TOOL TESTING COMPLETED ==========")