# Omnichannel Clinical Trial Triage Engine

An AI-powered clinical trial pre-screening agent that decouples **LLM entity extraction** from **deterministic clinical safety logic**. Built with FastAPI, Pydantic, and the Groq API, it supports omnichannel patient intake (SMS and Web Chat) alongside a real-time Clinical Research Coordinator (CRC) audit dashboard.

> **Live Demo:** `[Paste your Render URL here once deployed]`

## Architecture

To prevent hallucinations and brittle multi-turn routing in healthcare workflows, the agent splits responsibilities into two layers:

1. **LLM Extraction Router (`route_and_extract`):** Uses strict JSON Schema structured outputs (`openai/gpt-oss-20b` via Groq) at `temperature=0.0` to extract only explicitly stated clinical facts (`age`, `has_type_2_diabetes`, `active_medications`, `has_kidney_disease`).
2. **Deterministic State Machine (`evaluate_protocol`):** Merges extracted entities into a per-patient Pydantic session state (`TrialState`) and applies hard-coded protocol rules:
   - **Inclusion:** Age 18–75, diagnosed with Type 2 Diabetes.
   - **Exclusion:** History of severe kidney disease or renal failure.
   - **Routing:** Automatically determines the next missing question or transitions the patient to `ELIGIBLE` / `DISQUALIFIED`.

## Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Patient Simulator & Real-Time CRC Audit UI |
| `POST` | `/api/sms` | SMS gateway webhook for patient turns |
| `POST` | `/api/webchat` | Web chat widget endpoint for patient turns |
| `GET` | `/api/coordinator/patient/{patient_id}` | Fetch current structured triage state for a patient |

## Environment Variables

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | — | Your Groq API key |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Groq-hosted model supporting strict JSON schemas |

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/trial-triage-engine.git](https://github.com/YOUR_USERNAME/trial-triage-engine.git)
   cd trial-triage-engine
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows (PowerShell):
   .\venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set your Groq API key**
   ```bash
   # Windows (PowerShell):
   $env:GROQ_API_KEY="your_groq_api_key_here"
   # macOS / Linux:
   export GROQ_API_KEY="your_groq_api_key_here"
   ```

5. **Start the server**
   ```bash
   uvicorn app:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser to use the simulator, or `http://127.0.0.1:8000/docs` for the interactive Swagger API docs.