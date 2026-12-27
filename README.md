# OSADAagent — E-commerce AI Agent

OSADAagent is an AI agent for e-commerce customer support and ordering. This repository contains its WhatsApp deployment: a demo built on public information from a real electric scooter store in Nador.

Project page and demo video: https://osamada19.github.io/OSADAagents-landing-page/

## What it does

- Answers product, price, shipping, and policy questions from a ChromaDB knowledge base.
- Uses tools for knowledge search, demo order lookup, owner notification, and human escalation.
- Collects order details and forwards the request to the store owner only after customer confirmation.
- Replies in the customer's language and dialect, including Arabic and Darija variants.
- Keeps per-customer conversation checkpoints in SQLite.
- Includes an owner dashboard for conversation threads and unread messages, plus Telegram alerts for operational failures.

## Flow

WhatsApp message → FastAPI webhook → LangGraph ReAct agent → tools (knowledge base, order lookup, owner notification/escalation) → WhatsApp reply.

## Tech stack

Python · FastAPI · LangGraph · LangChain · DeepSeek · Gemini embeddings · ChromaDB · SQLite · WhatsApp Cloud API · Telegram Bot API

## Implementation

`agent.py` builds the ReAct agent and memory, `tools.py` contains the business tools, `main.py` handles the webhook and message flow, and `ingest.py` / `vector_store.py` manage knowledge-base retrieval.

## Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Requires a local `.env` with DeepSeek and Google API credentials, plus WhatsApp Cloud API configuration. Knowledge-base ingestion runs on startup by default.

## Current scope

Live demo only: mock order records, knowledge-base product/stock data, owner-forwarded purchase requests, and no payment processing or external commerce orders.
