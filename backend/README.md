# Safe Space backend, version 1.0

What this adds to your project (modules in brackets):
- real DistilBERT predictions in the API instead of the 503 placeholder [9, 20]
- context analysis across several messages [3, 10]
- severity score and level [11]
- explanation, safety steps and prevention tips [12, 13, 14]
- SQLite database that stores NO message text, plus user feedback [15, 16, 17]
- a simple web page at `/` where a user pastes a message or conversation, sees a warning with the text hidden until they choose to show it, and can give feedback [1, 2, 12]
- admin dashboard at /admin [18]
- 25 automated tests [21] and a Dockerfile [22]

## Step 1. Save the trained model from Colab
1. Open your Colab notebook (it must still be connected; if it was closed, run Cells 1 to 7 again).
2. Paste the code of **Cell 12** (file `colab_cell12_save_model.py`) into a new cell and run it.
3. Your browser downloads `safespace_distilbert_model.zip` (about 250 MB) into Downloads.

## Step 2. Replace the backend code (PowerShell)
```powershell
cd C:\Users\nivet\Documents\SAFE-SPACE
Rename-Item backend backend_old          # safe backup of your earlier work
Expand-Archive "$HOME\Downloads\safespace_backend_v1.zip" -DestinationPath backend
cd backend
```
Your old virtual environment may be inside `backend_old\venv`. Simplest is to make a new one:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
(`torch` is large, so this takes several minutes.)

## Step 3. Put the model in place
```powershell
mkdir models\safespace_distilbert
Expand-Archive "$HOME\Downloads\safespace_distilbert_model.zip" -DestinationPath models\safespace_distilbert
dir models\safespace_distilbert
```
You must see `config.json`, `model.safetensors`, `safespace_meta.json` and tokenizer files such as `vocab.txt`.
If they are inside one more sub-folder, move them up so they sit directly in `models\safespace_distilbert`.

## Step 4. Run the tests (about 1 minute)
```powershell
python -m pytest -q
```
Expected: `25 passed`.

## Step 5. Start the server
```powershell
$env:ADMIN_API_KEY = "choose-a-long-secret"
uvicorn app.main:app --reload
```
Always start it from the `backend` folder. Open http://127.0.0.1:8000/health. It must show `"model_ready": true`.
If it shows false, the model folder is wrong. Check the server window for the reason.

## Step 6. Try it
Open http://127.0.0.1:8000/ (the Safe Space page) and paste a message. For the raw API open http://127.0.0.1:8000/docs and use "Try it out", or in a second PowerShell window:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/analyze -ContentType "application/json" -Body '{"text":"you are a stupid idiot"}'
```
Conversation (context analysis):
```powershell
$body = '{"messages":[{"text":"hi"},{"text":"you idiot"},{"text":"you stupid idiot"},{"text":"I will find you and hurt you"}]}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/analyze-conversation -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```
Feedback (use the `event_id` from a result):
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/feedback -ContentType "application/json" -Body '{"event_id":1,"is_correct":false,"suggested_category":"non_harassing"}'
```
Admin dashboard: http://127.0.0.1:8000/admin and enter the key you set in `ADMIN_API_KEY`.

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | /health | server and model status |
| POST | /api/analyze | one message: category, probabilities, severity, explanation, guidance |
| POST | /api/analyze-conversation | up to 200 messages: per-message results plus context indicators |
| POST | /api/feedback | "was this right?" for an event |
| GET | /api/admin/stats | aggregate numbers (header `X-Admin-Key`) |
| GET | /admin | dashboard page |

## Honest limits (say these in your report and viva)
- Context rules, severity weights and guidance are our own transparent rules. They are NOT validated by experts.
- Severity weights: insult 30, identity abuse 50, sexual 60, threat 75, scaled by model confidence, plus context bonuses, capped at 100.
- The model was trained on news comments, not on messages about women or children. Its threat recall on the test set is 0.36.
- Help-line numbers in `app/services/guidance.py` are for India. Check them before any real use.
- `CLASS_THRESHOLDS` (for example `$env:CLASS_THRESHOLDS='{"threat":0.3}'`) can raise threat sensitivity. Pick values on the validation set only. It is off by default because we have not tuned it.
- No message text is written to the database or logs. Only category, level, confidence and flags.

## Docker (optional)
```powershell
docker build -t safespace .
docker run -p 8000:8000 -e ADMIN_API_KEY=choose-a-long-secret safespace
```
