# auth_langchain.py
import os
from dotenv import load_dotenv   # optional, for .env files
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_cohere import ChatCohere
from langchain_huggingface import HuggingFaceEndpoint
from langchain_azure_openai import AzureChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import BedrockChat

# ------------------------------------------------------------------
# 1. Load credentials (from .env, shell, or secret manager)
# ------------------------------------------------------------------
load_dotenv()   # <-- remove if you set env vars another way

# Helper to raise a clear error if a required var is missing
def require(var: str):
    val = os.getenv(var)
    if not val:
        raise EnvironmentError(f"Missing required env var: {var}")
    return val

# ------------------------------------------------------------------
# 2. Instantiate authenticated LLM objects
# ------------------------------------------------------------------
def get_openai():
    api_key = require("OPENAI_API_KEY")
    return ChatOpenAI(model="gpt-4o-mini", api_key=api_key)

def get_anthropic():
    api_key = require("ANTHROPIC_API_KEY")
    return ChatAnthropic(model="claude-3-5-sonnet-20241022", api_key=api_key)

def get_cohere():
    api_key = require("COHERE_API_KEY")
    return ChatCohere(model="command-r-plus", api_key=api_key)

def get_hf_endpoint(repo_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"):
    token = require("HF_TOKEN")
    return HuggingFaceEndpoint(repo_id=repo_id, huggingfacehub_api_token=token)

def get_azure_openai():
    key       = require("AZURE_OPENAI_API_KEY")
    endpoint  = require("AZURE_OPENAI_ENDPOINT")
    deployment= os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    return AzureChatOpenAI(
        azure_deployment=deployment,
        api_key=key,
        azure_endpoint=endpoint,
        api_version="2024-08-01-preview"
    )

def get_google_gemini():
    api_key = require("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key)

def get_bedrock():
    # Bedrock uses default AWS credential chain (env, ~/.aws, IAM role, etc.)
    region = os.getenv("AWS_REGION", "us-east-1")
    return BedrockChat(model_id="anthropic.claude-3-5-sonnet-20241022-v2:0", region_name=region)

# ------------------------------------------------------------------
# 3. Quick test – pick any LLM and ask a question
# ------------------------------------------------------------------
if __name__ == "__main__":
    # Choose one (or loop through many):
    llm = get_openai()          # <-- change this line to test another provider

    response = llm.invoke("Explain quantum entanglement in one sentence.")
    print("\n=== Response ===")
    print(response.content)