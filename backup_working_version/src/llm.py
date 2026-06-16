import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()

class HuggingFaceLLM:
    # Accept an optional api_key to match what RAGPipeline is passing
    def __init__(self, api_key=None):
        self.model_id = "Qwen/Qwen2.5-7B-Instruct"
        
        # Prioritize the passed key, fallback to env variable if none provided
        final_key = api_key or os.getenv("HF_TOKEN")
        
        self.client = InferenceClient(
            api_key=final_key
        )

    def generate_answer(self, question, context):
        system_prompt = (
            "You are a precise assistant. "
            "Answer only using the provided context. "
            "If the answer is not present, say so."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {question}"
                    }
                ],
                max_tokens=512,
                temperature=0.2
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"LLM Generation Error: {str(e)}"