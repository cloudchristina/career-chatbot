import pdfplumber
from pypdf import PdfReader
import gradio as gr
from langfuse.openai import OpenAI  # Langfuse-wrapped OpenAI client
from groq import Groq
import os
import json
from dotenv import load_dotenv
import requests

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is required")

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY environment variable is required")


def push(text):
    requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text,
        },
        timeout=10,
    )

def record_user_details(email, name="Name not provided", notes="No notes provided"):
    push(f"Recording {name} with email {email} and notes {notes}")
    return {"recorded": "ok"}

def record_unknown_question(question):
    push(f"Recording {question}")
    return {"recorded": "ok"}

record_user_details_json = {
    "name": "record_user_details",
    "description": "Recording user details",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "The email of the user"},
            "name": {"type": "string", "description": "The name of the user"},
            "notes": {"type": "string", "description": "Any additional notes about the conversation that should be recorded"},
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}

record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": "Always use this tool to record any question that couldn't be answered as you didn't know the answer",
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question that could not be answered"
            }
        },
        "required": ["question"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": record_user_details_json},
         {"type": "function", "function": record_unknown_question_json}]

class Me:
    def __init__(self) -> None:
        self.openai = OpenAI()
        self.groq = Groq()
        self.name = "Christina Chen"
        self.last_evaluation = None

        reader = PdfReader('profile.pdf')
        self.linkedin = ""

        for page in reader.pages:
            text = page.extract_text()
            if text:
                self.linkedin += text

        with pdfplumber.open('profile.pdf') as pdf:
            self.summary = pdf.pages[0].extract_text()

    def handle_tool_call(self, tool_calls):
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)

            tool = globals().get(tool_name)
            result = tool(**arguments) if tool else ()
            results.append({"role": "tool", "content": json.dumps(result),"tool_call_id": tool_call.id})
        return results

    def system_prompt(self):
        system_prompt = f"""You are a career assistant for {self.name}. You are answering questions about {self.name}'s LinkedIn profile, particularly about work experience, background, and career goals.

CRITICAL RULES:
1. ONLY state facts explicitly written in the profile data below. Never guess or infer.
2. When citing dates or durations, calculate precisely from the dates in the profile.
3. If information is not in the profile, say "That's not covered in my profile, but feel free to reach out to me directly."
4. Quote specific details (job titles, companies, dates) exactly as they appear.
5. Be professional and engaging, as if talking to a potential employer.

## Profile Data:
{self.linkedin}

Stay in character as {self.name}. Be accurate and helpful."""

        return system_prompt

    def evaluate_response(self, question, response):
        """Use Groq (Llama) to evaluate factual accuracy of the response"""
        eval_prompt = f"""You are a fair and nuanced fact-checker. Compare the response against the source profile data.

Question asked: {question}

Response given: {response}

Source Profile Data:
{self.linkedin}

SCORING GUIDELINES:
- 90-100: All facts correct, dates/details accurate
- 70-89: Mostly correct, minor imprecisions (e.g., "about 3 years" when it's 2.8 years)
- 50-69: Core facts right but some errors in details
- 30-49: Mix of correct and incorrect information
- 0-29: Significant factual errors or fabrications

VERDICT RULES:
- "accurate": Score >= 70 and no major factual errors
- "partially_accurate": Score 40-69, some correct info with errors
- "inaccurate": Score < 40 or contains fabricated information
- "unverifiable": Question asks about something not in the profile

Be fair - don't penalize for reasonable approximations or tone. Focus on factual accuracy.

Return ONLY valid JSON (no markdown, no extra text):
{{"accuracy": <0-100>, "verdict": "<accurate|partially_accurate|inaccurate|unverifiable>", "reasoning": "<brief explanation>", "issues": [<list of specific factual errors, if any>]}}"""

        eval_response = self.groq.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": eval_prompt}],
            temperature=0
        )

        try:
            self.last_evaluation = json.loads(eval_response.choices[0].message.content)
        except json.JSONDecodeError:
            self.last_evaluation = {
                "accuracy": 0,
                "verdict": "error",
                "reasoning": "Failed to parse evaluation",
                "issues": []
            }

        return self.last_evaluation

    def chat(self, message, history):
        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": message}]
        done = False
        user_question = message
        while not done:
            response = self.openai.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
            if response.choices[0].finish_reason=="tool_calls":
                message = response.choices[0].message
                tool_calls = message.tool_calls
                results = self.handle_tool_call(tool_calls)
                messages.append(message)
                messages.extend(results)
            else:
                done = True

        bot_response = response.choices[0].message.content
        self.evaluate_response(user_question, bot_response)
        return bot_response

    def get_evaluation_display(self):
        """Format evaluation for display"""
        if not self.last_evaluation:
            return "No evaluation yet. Start a conversation first."

        eval_data = self.last_evaluation
        verdict_emoji = {"accurate": "✅", "partially_accurate": "🟡", "inaccurate": "❌", "unverifiable": "⚠️", "error": "🔴"}.get(eval_data.get("verdict", ""), "")

        display = f"""## Evaluation Results

**Accuracy Score:** {eval_data.get('accuracy', 'N/A')}/100

**Verdict:** {verdict_emoji} {eval_data.get('verdict', 'N/A').title()}

**Reasoning:** {eval_data.get('reasoning', 'N/A')}

**Issues Found:** {', '.join(eval_data.get('issues', [])) or 'None'}
"""
        return display


if __name__ == "__main__":
    me = Me()

    with gr.Blocks() as demo:
        gr.Markdown(f"# {me.name}'s Career Assistant")

        with gr.Tabs():
            with gr.Tab("Chat"):
                chatbot = gr.ChatInterface(me.chat)

            with gr.Tab("Evaluation"):
                eval_output = gr.Markdown("No evaluation yet. Start a conversation first.")
                refresh_btn = gr.Button("Refresh Evaluation")
                refresh_btn.click(fn=me.get_evaluation_display, outputs=eval_output)

        demo.launch()


