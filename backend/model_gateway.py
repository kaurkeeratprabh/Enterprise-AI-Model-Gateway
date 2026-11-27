import os
import requests
from fastapi import HTTPException


class OllamaProvider:
    """Connects the application to locally hosted Ollama models."""

    def __init__(self):
        self.base_url = os.getenv(
            "OLLAMA_URL",
            "http://localhost:11434"
        )
        self.default_model = os.getenv(
            "OLLAMA_MODEL",
            "qwen2.5:1.5b"
        )

    def generate(self, prompt, model=None):
        selected_model = model or self.default_model

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": selected_model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )

            response.raise_for_status()

            result = response.json()

            return {
                "answer": result.get("response", "").strip(),
                "model": selected_model
            }

        except requests.exceptions.ConnectionError:
            raise HTTPException(
                status_code=503,
                detail="Ollama is not running."
            )

        except requests.exceptions.Timeout:
            raise HTTPException(
                status_code=504,
                detail="Model response timed out."
            )

        except requests.exceptions.RequestException as error:
            raise HTTPException(
                status_code=502,
                detail=f"Model gateway error: {error}"
            )

    def list_models(self):
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )
            response.raise_for_status()

            return [
                model["name"]
                for model in response.json().get("models", [])
            ]

        except requests.exceptions.RequestException:
            raise HTTPException(
                status_code=503,
                detail="Could not retrieve local models."
            )