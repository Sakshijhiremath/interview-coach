# Interview Coach: practise with answers backed by your CV

Most interview-prep tools will happily write "I led a team of 10 engineers" for you.
If you never did, that sentence is a trap. **Interview Coach only lets you rehearse what your CV can prove.**

You paste a CV and a job description. The app:

1. lists what the job asks for,
2. shows which requirements your CV really proves (strong), only mentions (partial) or lacks (missing),
3. runs a mock interview, weak spots first,
4. **checks every sentence of your answer against your CV** and flags anything it cannot back.

Everything runs on a laptop: no database, no GPU, no paid service.

## Screenshots

Screenshot 1 uses the made-up sample CV. Screenshots 2 to 4 are the author's own CV (Gemini + tf-idf embeddings) run against a public Akamai job posting.

**1. Paste a CV and a job description, or upload a PDF**

![CV and job input](docs/1-cv-and-job.png)

**2. See what the CV proves.** Skills and tools are scored by exact rules; responsibilities are interview topics

![Requirement table](docs/2-gap-table.png)

**3. Check an answer.** Every sentence is matched to a CV line, or flagged

![Answer checker](docs/3-answer-checker.png)

![Per-sentence verdicts](docs/4-sentence-verdicts.png)

The last sentence is flagged on purpose: "a future locale change can't silently break it" is a conclusion the CV
never states.

> All data files in this repo (`data/sample_cv.txt`, the names, companies, numbers) are **made up**.
> The screenshots are the only place real CV text appears.
> Put your own CV in a file called `my_cv.txt`; it is git-ignored.

---

## How it works

```
CV text/PDF ──► cv_parser ──► chunks (C1, C2 ...)  one per bullet
                                   │
                          embeddings (vectors) ──► Qdrant (in memory)
                                   │
Job description ──► requirements ──┤──► gap check: strong / partial / missing
                                   │
                              mock questions
                                   │
Your answer ──► split into claims ─┴──► grounding check ──► supported / unsupported / contradicted
```

| File | Job |
|---|---|
| `app/cv_parser.py` | Splits the CV into small chunks with ids like `C7`. Skips name/phone/email lines. |
| `app/embeddings.py` | Turns text into vectors. `tfidf` (no download) or `fastembed` (small neural model). |
| `app/retrieval.py` | Stores vectors in Qdrant (in memory) and finds the closest CV lines. |
| `app/skills.py` + `skills.json` | A small vocabulary of tools (Python, Docker, AWS ...) for exact checks. |
| `app/analysis.py` | Job description to requirements, then the strong/partial/missing gap check. |
| `app/grounding.py` | **The core.** Decides if a claim is backed by the CV. |
| `app/interview.py` | Builds questions and drafts answers from CV facts only. |
| `app/scoring.py` | A plain, explainable 0-100 answer score. |
| `app/llm.py` | Optional AI providers (Gemini, local Llama via Ollama, or none). |
| `app/redact.py` | Removes phone, email and links before text reaches any model. |
| `app/main.py` | The FastAPI routes. Thin: no logic of its own. |

### The grounding check, step by step

For each sentence ("claim") in your answer:

1. **Find evidence.** Search the CV chunks for the closest lines.
2. **Tool check.** If the claim names a tool (AWS, Kafka ...) that appears **nowhere** in your CV: `unsupported`.
3. **No close line.** If nothing is similar enough: `unsupported`.
4. **Number check.** Every number in the claim must appear in the evidence.
   If it does not, and the evidence has a *different* number with the same unit
   (`95%` vs `84%`, `5 years` vs `1 year`): `contradicted`. Otherwise `unsupported`.
5. Otherwise: `supported`, shown with the exact CV line.

**Fixed code decides. The AI may only make the verdict stricter.** (The one exception is the gap table's
*responsibility* rows, which are not scored: there the AI may say a CV line shows a responsibility, but only by
citing real CV line ids; an answer that cites none is ignored. Skills and tools are always judged by exact rules.) If a language model is configured,
it gets a second look at claims the rules accepted and can downgrade them. It can never upgrade a
claim the rules rejected. This is covered by `tests/test_grounding.py`.

Example (sample CV says "Hit@3 of 84%"):

```
SUPPORTED     I built a RAG assistant that answers questions from PDF manuals...
UNSUPPORTED   I also managed a team of 30 engineers.        No line in your CV matches this statement.
CONTRADICTED  I reached a Hit@3 of 95% on my tests.         Your CV says 84, not 95.
```

### "Draft an answer"

The app never asks a model to freestyle.
* **No model configured:** it shows the CV facts that support the question plus a Situation/Task/Action/Result outline.
* **Model configured:** the model gets only those facts, then **every sentence of its draft is re-checked**
  and unbacked sentences are removed and listed.
* If the CV has nothing relevant it says `[Add real experience here]` instead of inventing something.
* **Known limit:** the re-check verifies facts, not how your *role* is worded. A draft once said "developing
  DevTrack" for a single pull request: the words were all in the CV, so it passed. The prompt now tells the model
  to describe the role exactly, but always read a draft before you say it out loud.

---

## Run it

Python 3.10+.

```bash
# 1. install (option A: normal virtualenv)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

#    install (option B: no venv available, packages go in ./.deps)
pip install --target .deps -r requirements-dev.txt
export PYTHONPATH=.deps:.

# 2. start
python -m uvicorn app.main:app --reload
# open http://localhost:8000 and press "Use the sample CV and job"
```

Optional neural embeddings (downloads a ~130 MB model on first use):

```bash
pip install -r requirements-ai.txt
EMBEDDER=fastembed python -m uvicorn app.main:app
```

### AI providers (all optional)

| `LLM_PROVIDER` | Needs | What changes |
|---|---|---|
| `none` (default) | nothing | Requirements come from the skills vocabulary; drafts are outlines. |
| `gemini` | `GEMINI_API_KEY` (your own free key), optional `GEMINI_MODEL` | Better requirement extraction, STAR drafts, AI second opinion. |
| `ollama` | Ollama running locally, `OLLAMA_MODEL` (default `llama3.2:1b`) | Same, fully offline. |

Gemini model names are retired over time: `gemini-2.5-flash` already returns 404 for new accounts, so the default
is the `gemini-flash-lite-latest` alias. If a call fails, the app prints the error and falls back to rule-based
mode; set `GEMINI_MODEL` to a name from Google's current model list.
The Gemini path was checked against the live API (requirement extraction on a real job description).
The Ollama path is covered only by tests with a fake model: it was **not run against a real Ollama server**.

### Privacy

* Your CV is held in memory for the session (last 20 sessions) and is never written to disk.
* With `LLM_PROVIDER=none` or `ollama`, nothing leaves your machine.
* With `gemini`, text is sent to Google: the job description, your whole CV text, in one call when you analyse
  (to judge the *responsibility* rows), and the CV lines used for drafts and the AI second opinion on answers.
  Phone numbers, emails and links are removed first
  (`app/redact.py`, one function every prompt must pass through, tested).
* Do not commit your real CV. `my_cv*` and `private/` are in `.gitignore`.

---

## Tests and evaluation

```bash
python -m pytest -q                 # 33 tests, no network, no model
python eval/run_eval.py             # accuracy of the grounding check
EMBEDDER=fastembed python eval/run_eval.py
```

Tests prove the promises above: contact details never reach a model, invented claims are flagged,
a lenient AI judge cannot rescue a false claim, drafts never mention tools the CV lacks.

### Evaluation results

The checker is scored on labelled claims written against the sample CV (supported / unsupported / contradicted).
The two errors that matter:
* **false claims accepted**: the dangerous one (an invented claim passes as true),
* **true claims flagged**: the annoying one.

| Set | Embedder | Exact 3-way accuracy | False claims accepted | True claims flagged |
|---|---|---|---|---|
| Tuning set (30 claims) | tfidf | 100% | 0 / 18 | 0 / 12 |
| **Held-out set (10 claims)** | tfidf | **80%** | **0 / 6** | **0 / 4** |
| Tuning set (30 claims) | fastembed | 93.3% | 0 / 18 | 1 / 12 |
| **Held-out set (10 claims)** | fastembed | **80%** | **0 / 6** | **0 / 4** |

How to read this honestly:
* The tfidf threshold was set after looking at the tuning set (my first guess, 0.20, let one false claim through;
  the scores showed a clear gap, so it became 0.45). **100% there is optimistic.** The held-out set was written
  afterwards and not used for tuning: **80% is the fair number.**
* Both embedders accepted **zero** false claims on all 24 false claims.
* The held-out mistakes are `contradicted` labelled as `unsupported` (still flagged, just with a vaguer reason):
  `"100 tests"` does not match `"60 unit tests"` because the unit word differs (`test` vs `unit`).
* `fastembed` uses untuned starting thresholds (0.72 / 0.60) and did not beat tfidf here, because the sample
  claims share many words with the CV. It should help most on paraphrases.
* Ten held-out claims and one sample CV is a **small** evaluation. Treat it as a sanity check, not a benchmark.

---

## Limits

* The tool check only knows the skills in `app/skills.json`. A claim about a tool that is not in that list
  is judged by similarity and numbers alone.
* Soft statements ("I enjoy learning") have no CV evidence, so they come back `unsupported`.
* Number checking compares values and units, not meaning ("40 seconds to 12" vs "cut time by 70%").
* PDF extraction depends on the PDF; scanned CVs (images) are not supported.
* One embedding model, English only.
* **Not tested against a real service:** the Ollama provider. The Gemini draft was tried by hand on one CV only.
* A conclusion your CV never states ("so a future change can't break it") is flagged `unsupported`, even when
  it is reasonable. That is deliberate: say it as your own reasoning, or add the real fact to your CV.

## Ideas to extend

* Learn thresholds per embedder from a larger labelled set.
* Paraphrase-aware number checks (percentages and ratios).
* Interview history and an improvement chart.
* Let the AI propose questions from the job description, then validate them like the requirements.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Which AI provider and embedder are active |
| GET | `/api/sample` | Sample CV and job description |
| POST | `/api/parse-cv` | Upload a PDF or text file, get text |
| POST | `/api/session` | Analyse CV vs job: gaps and questions |
| POST | `/api/session/{id}/check` | Check an answer against the CV |
| POST | `/api/session/{id}/draft` | CV-backed outline or checked draft for a question |
| GET | `/api/session/{id}/report` | Readiness percentage, what to prove, what to learn |

Interactive docs: `http://localhost:8000/docs`.
