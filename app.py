import json
import os

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

ALLOWED = {".json", ".md", ".txt"}
MAX_BYTES = 2 * 1024 * 1024
MAX_CHARS = 120_000

SYSTEM = (
    "You are DocTract, a precise document extraction assistant. Use only the content of the "
    "document provided. Never invent facts. If something is not in the document, say so or "
    "use null. No emojis, no em dashes."
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES


@app.get("/")
def home():
    return send_from_directory(BASE, "index.html")


def read_document(f):
    name = f.filename or "document"
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED:
        raise ValueError("Only .json, .md and .txt files are supported")
    raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if ext == ".json":
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}")
    return name, ext, text


def build_prompt(task, extra, text):
    if task == "summary":
        ins = ("Summarise the document. Give a 2 to 3 sentence overview, then 5 to 8 key points "
               "as short lines starting with '- '.")
        as_json = False
    elif task == "entities":
        ins = ("Extract entities from the document. Return JSON with the keys: people, "
               "organisations, locations, dates, amounts, emails, urls, phone_numbers. Each is "
               "an array of strings (empty array if none).")
        as_json = True
    elif task == "fields":
        fields = [x.strip() for x in extra.split(",") if x.strip()]
        if not fields:
            raise ValueError("Enter at least one field name")
        ins = ("Extract these fields from the document and return one JSON object with exactly "
               f"these keys: {json.dumps(fields)}. Use null when a value is not present.")
        as_json = True
    elif task == "ask":
        if not extra.strip():
            raise ValueError("Enter a question")
        ins = f"Answer this question using only the document: {extra.strip()}"
        as_json = False
    else:
        raise ValueError("Unknown task")
    return f"{ins}\n\nDOCUMENT:\n\"\"\"\n{text}\n\"\"\"", as_json


@app.post("/api/extract")
def extract():
    if not API_KEY:
        return jsonify(error="GEMINI_API_KEY is not set in .env"), 503
    f = request.files.get("file")
    if not f:
        return jsonify(error="No file uploaded"), 400
    try:
        name, ext, text = read_document(f)
        if not text.strip():
            raise ValueError("The file is empty")
        truncated = len(text) > MAX_CHARS
        prompt, as_json = build_prompt(request.form.get("task", "summary"),
                                       request.form.get("extra", ""), text[:MAX_CHARS])
    except ValueError as e:
        return jsonify(error=str(e)), 400

    cfg = {"temperature": 0.2, "maxOutputTokens": 2000}
    if as_json:
        cfg["responseMimeType"] = "application/json"
    try:
        r = requests.post(
            URL,
            headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"},
            json={"system_instruction": {"parts": [{"text": SYSTEM}]},
                  "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                  "generationConfig": cfg},
            timeout=60,
        )
        r.raise_for_status()
        out = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return jsonify(error=f"Model request failed: {e}"), 502

    if as_json:
        try:
            out = json.dumps(json.loads(out), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return jsonify(result=out, is_json=as_json, filename=name, type=ext,
                   chars=len(text), truncated=truncated)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="File is larger than 2 MB"), 413


if __name__ == "__main__":
    app.run(debug=True, port=5001)
