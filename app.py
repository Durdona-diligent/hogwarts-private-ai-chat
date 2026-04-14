from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from groq import Groq
import os
from dataclasses import dataclass
from typing import Dict, Any

load_dotenv()

class APIKeyMissingError(Exception):
    pass

@dataclass
class ChatMessage:
    role: str
    content: str

class HogwartsAIChat:
    def __init__(self):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise APIKeyMissingError("GROQ_API_KEY is missing in .env file!")
        
        self.client = Groq(api_key=self.api_key)
    
    @property
    def is_ready(self) -> bool:
        return bool(self.api_key)
    
    def get_ai_reply(self, user_message: str) -> str:
        if not self.is_ready:
            raise APIKeyMissingError("API key not loaded")
        
        try:
            message = ChatMessage(role="user", content=user_message)
            
            completion = self.client.chat.completions.create(
                messages=[{"role": message.role, "content": message.content}],
                model="llama-3.1-8b-instant",
            )
            return completion.choices[0].message.content
            
        except Exception as e:
            raise RuntimeError(f"AI request failed: {str(e)}") from e

app = Flask(__name__)
chat_app = HogwartsAIChat()  

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        user_message = request.json.get('message')
        if not user_message:
            return jsonify({"error": "No message provided"}), 400
        
        ai_reply = chat_app.get_ai_reply(user_message)
        return jsonify({"reply": ai_reply})
        
    except APIKeyMissingError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": "Something went wrong"}), 500

if __name__ == '__main__':
    app.run(debug=True)