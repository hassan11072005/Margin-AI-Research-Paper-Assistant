import os

# Keep tests deterministic and offline even when backend/.env contains a real OpenRouter key.
# OpenRouter behaviour is covered separately with a mock HTTP transport.
os.environ["ANSWERER"] = "extractive"
