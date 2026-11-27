
from dotenv import load_dotenv
load_dotenv()

import os
import hashlib  
import logging
from collections import OrderedDict
from tools import escalate_to_human
import requests
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent import agent
from fastapi import BackgroundTasks
from alerts import send_alert
import asyncio
from contextlib import asynccontextmanager
from ingest import ingest
from chat_log import log_message
from dashboard import register_dashboard


#universal logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Cache storing recently processed message IDs to avoid answering duplicates sent by Meta retries.
_processed = OrderedDict()

# replacement for ingest()

# Manages application startup and shutdown lifecycle events.
# Automatically indexes the knowledge base into the vector store when the server starts or redeploys.
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs automatically on every startup / redeploy."""
    
    if os.getenv("AUTO_INGEST_ON_STARTUP", "true").lower() in ("true", "1", "yes"):
        logger.info("Redeploy/startup detected: running knowledge base ingestion...")
        try:
            
            await asyncio.to_thread(ingest, sync_alert=True)
            logger.info("Knowledge base ingestion finished successfully on startup.")
        except Exception as e:
            logger.error(f"Startup knowledge base ingestion failed: {e}", exc_info=True)
            
    yield

app = FastAPI(lifespan=lifespan)

register_dashboard(app)

# WhatsApp tokens 
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
PHONE_NUMBER_ID = os.getenv("PHONE_NUMBER_ID")


@app.get("/webhook")
async def verify(request: Request):
    params = dict(request.query_params)
    return PlainTextResponse(params.get("hub.challenge")) if params.get("hub.verify_token") == VERIFY_TOKEN else PlainTextResponse("Invalid", status_code=403)


def process_customer_message(phone: str, text: str):
    """Process agent logic in the background so Meta gets a 200 OK immediately."""
    log_message(phone, "customer", text)
    reply = None
    try:
        config = {"configurable": {"thread_id": phone}}
        n_before = len(agent.get_state(config).values.get("messages", []))
        result = agent.invoke(
            {"messages": [HumanMessage(content=f"{text}\n\n[Internal Context: Customer WhatsApp {phone}]")]},
            config=config
        )
        
        reply = result["messages"][-1].content

        if isinstance(reply, list):
            reply = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in reply)
        elif reply is not None:
            reply = str(reply)

        new_messages = result["messages"][n_before:]
        
        # Check if the agent called the escalation tool during this turn to hand off to human support.
        try:
            for m in new_messages:

                if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                    esc_call = next(
                        (tc for tc in m.tool_calls if tc.get("name") == "escalate_to_human"),
                        None
                    )
                    if esc_call:
                        lang = esc_call.get("args", {}).get("language", "english")
                        if not lang:
                            lang = "english"
                        lang = str(lang).lower()

                        esc_id = esc_call.get("id")
                        esc_result = None
                        for tm in new_messages:
                            if isinstance(tm, ToolMessage) and tm.tool_call_id == esc_id:
                                esc_result = tm.content
                                break
    
                        failed = esc_result is None or "failed" in str(esc_result).lower()
                        if failed:
                            retry_args = esc_call.get("args", {})
                            retry_result = escalate_to_human.invoke(retry_args)
                            failed = "failed" in str(retry_result).lower()
                             
                        
                        logger.info(f"Escalation triggered for {phone} in lang={lang}")
                        break

                    
        except Exception as esc_err:
            logger.error(f"Escalation intercept failed for {phone}: {esc_err}", exc_info=True)

    # Handle timeouts if the agent takes too long to respond.
    except TimeoutError as e:
        logger.error(f"Agent timed out for {phone}: {e}", exc_info=True)
        reply = (
            "طلبك خد وقت بزاف — جرب عاود من جديد 🙏\n"
            "Ça a pris trop de temps — veuillez réessayer 🙏\n"
            "That took too long. Please try again."
        )
    # Handle general exceptions, log them, notify the admin team, and send a friendly customer notice.
    except Exception as e:
        err_str = str(e).lower()
        logger.error(f"Agent error for {phone}: {e}", exc_info=True)

        send_alert("agent_crash", "Agent processing error",
                    f"Error for customer {phone}: {e}")


        if any(kw in err_str for kw in ("tool_use_failed", "failed to call", "tool call", "toolexception")):
            reply = (
                "معلاش، كاين مشكل صغير مع واحد من الأدوات. واش تقدر تعاود تسأل بطريقة أخرى؟ 🙏\n"
                "Un petit problème technique — pouvez-vous reformuler votre question? 🙏\n"
                "I'm having trouble accessing that right now. Could you try asking differently?"
            )
        elif "timeout" in err_str or "timed out" in err_str:
            reply = (
                "طلبك خد وقت بزاف — جرب عاود من جديد 🙏\n"
                "Ça a pris trop de temps — veuillez réessayer 🙏\n"
                "That took too long. Please try again."
            )
        elif "rate limit" in err_str or "quota" in err_str or "429" in err_str:
            reply = (
                "كاين ضغط دابا — صبر شوية وجرب عاود 🙏\n"
                "Trop de demandes en ce moment — réessayez dans un instant 🙏\n"
                "We're a bit busy right now. Please try again in a moment."
            )
        else:
            reply = (
                "معلاش، كاين مشكل تقني دابا. صبر شوية وجرب عاود، ولا تواصل معانا: +212-6XX-XXXXXX\n"
                "Désolé, problème technique. Réessayez plus tard ou contactez-nous: +212-6XX-XXXXXX\n"
                "Sorry, I'm having trouble. Please try again or contact support at +212-6XX-XXXXXX."
            )

        print(config)

    # If an answer was generated, send it back to the customer on WhatsApp.
    if reply:
        _send(phone, reply)


# Receives incoming webhook events (messages, status updates) from Meta WhatsApp Cloud API
@app.post("/webhook")
async def receive(request: Request, background_tasks: BackgroundTasks):
    data = await request.json()

    # Generate a unique hash for the message to detect and ignore duplicate webhook requests
    msg_id = _get_msg_id(data)
    if msg_id and msg_id in _processed:
        return {"status": "duplicate"}
    if msg_id:
        _processed[msg_id] = True
        # Keep the deduplication set at 10,000 entries max to prevent memory bloat
        if len(_processed) > 10000:
            _processed.popitem(last=False)  # smoothly evict the oldest entry

    try:
        entry = data["entry"][0]["changes"][0]["value"]

        
        for status in entry.get("statuses", []):
            s = status.get("status")
            recipient = status.get("recipient_id", "unknown")
            # If WhatsApp could not deliver a message, log the error and trigger an alert
            if s == "failed":
                err = status.get("errors", [{}])[0]
                code = err.get("code", "?")
                title = err.get("title", "unknown error")
                logger.error(f"WhatsApp delivery failed to {recipient}: [{code}] {title}")
                send_alert("wa_delivery_failed", "WhatsApp delivery failed",
                            f"Recipient: {recipient}\nError: [{code}] {title}")
            else:
                logger.debug(f"WhatsApp status '{s}' for {recipient}")

        if "messages" not in entry:
            return {"status": "ignored"}
        msg = entry["messages"][0]
        phone = msg["from"]

        # # Ignore incoming messages from the owner's phone number 
        # if phone == os.getenv("OWNER_PHONE"):
        #     return {"status": "ignored"}

        # Identify the type of message received (text, image, audio, location).
        msg_type = msg.get("type")

        # 1. Images
        if msg_type == "image":
            _send(phone, "ما كنقدرش نشوف الصور — صيفط لينا سؤالك كتابةً وغادي نعاونك دابا 🙏\n"
                         "I can't view images — could you describe what you're looking for and I'll help you right away!\n"
                         "Je ne peux pas voir les images — décrivez ce que vous cherchez et je vous aide tout de suite 🙏\n")
            return {"status": "ok"}

        # 2. Audio Voice Notes
        if msg_type in ("audio", "voice"):
            _send(phone, "ما كنقدرش نسمع الرسائل الصوتية دابا — عفاك كتب ليا سؤالك وغادي نجاوبك فالحين 🙏\n"
                         "Je ne peux pas écouter les messages vocaux pour le moment — écrivez votre message et je vous réponds tout de suite 🙏")
            return {"status": "ok"}

        # 3. Location Pins
        if msg_type == "location":
            loc = msg.get("location", {})
            lat = loc.get("latitude")
            lng = loc.get("longitude")
            text = f"📍 Customer sent their delivery location: https://maps.google.com/?q={lat},{lng}"
            background_tasks.add_task(process_customer_message, phone, text)
            return {"status": "ok"}

        # 4. Standard Text
        if msg_type == "text":
            text = msg["text"]["body"]
            background_tasks.add_task(process_customer_message, phone, text)
            return {"status": "ok"}

    except Exception as e:
        logger.error(f"Error parsing webhook message: {e}", exc_info=True)

    return {"status": "ok"}

def _get_msg_id(data):
    try:
        msg = data["entry"][0]["changes"][0]["value"]["messages"][0]
        return hashlib.sha256(f"{msg['id']}:{msg['timestamp']}".encode()).hexdigest()[:16]
    except:
        return None


def _send(to, text):
    try:
        # Normalize the text to a clean string if it was provided as a list of chunks.
        if isinstance(text, list):
            text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in text)
        else:
            text = str(text) if text is not None else ""

        # Set up the Meta Cloud API URL, authorization bearer token, and JSON message body.
        url = f"https://graph.facebook.com/v19.0/{PHONE_NUMBER_ID}/messages"
        headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
        payload = {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}}
        # Send HTTP POST request to Meta with a 10-second timeout.
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        # Check if the API returned an error response status code 
        if resp.status_code >= 400:
            logger.error(f"WhatsApp API error [{resp.status_code}]: {resp.text}")
            # Alert: outbound message delivery failed
            send_alert("wa_send_fail", "WhatsApp send failed",
                        f"Status {resp.status_code} sending to {to}.\nAPI response: {resp.text}")
        else:
            logger.info(f"WhatsApp message sent successfully to {to} [{resp.status_code}]")
            log_message(to, "agent", text)
    
    except Exception as e:
        logger.error(f"Send failed: {e}")
        send_alert("wa_send_exception", "WhatsApp send exception",
                    f"Exception sending to {to}: {e}")