# SmolAgents First Agent



An AI-powered assistant built with **Python**, **Hugging Face smolagents**, and **Google Gemini**, featuring an interactive **Gradio** interface. It understands natural-language requests, selects appropriate tools, executes tasks, and delivers results.



## Features



- **AI Agent:** Gemini-powered reasoning using the smolagents CodeAgent framework.

- **Web Search:** Retrieves information through DuckDuckGo.

- **Timezone Lookup:** Fetches current time across different time zones using pytz.

- **Text Analysis:** Analyses word count, character count, sentences, and estimated reading time.

- **Multi-Tool Execution:** Combines multiple tools to handle requests in a single workflow.

- **Interactive Interface:** Browser-based experience powered by Gradio.



## Installation



**Prerequisites:** Python 3.12+ and a Gemini API key.



```powershell

git clone https://github.com/Sivaprasad2k/smolagents-first-agent.git

cd smolagents-first-agent



python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1



pip install -r requirements.txt

```



## Configuration



Create a `.env` file in the project root:



```env

GEMINI\_API\_KEY=your\_api\_key

```



Get your API key from \[Google AI Studio](https://aistudio.google.com/).



## Run Locally



```powershell

python app.py

```



Open **http://127.0.0.1:7860** in your browser.



## Project Status



Core agent functionality, custom tools, web search, and multi-tool execution have been implemented and tested.






---




