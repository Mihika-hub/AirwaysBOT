# System design: airline Q&A search

Ask a question in plain English and get the closest matching answer from the SkyNova Airways dataset. Everything runs on your own computer.

## Architecture diagram

![Architecture diagram](architecture.svg)

## How it works

**Indexing** (automatic when the app starts with new data)

1. `load_dataset.py` reads the "QA Dataset" sheet and checks it for missing columns or cells.
2. `rag.py` turns each Q&A pair into one chunk, and adds one chunk for each alternate phrasing in `alternate_questions.json`. It also adds 39 examples of questions it cannot answer, from `unavailable_questions.json`. That makes 254 chunks: 50 pairs, 165 phrasings and 39 unanswerable examples.
3. MiniLM converts each chunk into a vector of 384 numbers that represents its meaning.
4. ChromaDB saves the vectors, text and metadata in the `chroma_db/` folder.

**Asking** (`app.py`)

1. The question is converted to a vector by the same model.
2. ChromaDB finds the stored chunks whose vectors are closest to it.
3. If the best score is at least 0.45, the page shows that row's answer and up to two other close matches. If the best match is an unanswerable example, or nothing reaches 0.45, it says the information isn't available.

## Components

| Part | Technology | File |
|---|---|---|
| Data loading | pandas, openpyxl | `load_dataset.py` |
| Alternate phrasings | JSON, keyed by row ID | `alternate_questions.json` |
| Questions it cannot answer | JSON: example questions and the reply to give | `unavailable_questions.json` |
| Chunking, embedding, search | sentence-transformers | `rag.py` |
| Vector database | ChromaDB, saved to disk | `chroma_db/` |
| Web page | Streamlit | `app.py` |

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| Chunking | One Q&A pair per chunk, no overlap | Each pair is complete on its own. The longest is 62 tokens; the model's limit is 256. |
| Alternate phrasings | 3 to 6 extra wordings per question, each linked to the same answer | One wording per topic was not enough to tell "I cancel my flight" from "my flight was cancelled". |
| Unanswerable questions | Stored as examples and matched like any other chunk | "What is my seat number" resembles the seat-selection question, so a score cutoff alone cannot catch it. |
| Long answers | Split between sentences above 200 tokens, repeating the question | Protects longer rows added later. No current row needs it. |
| Similarity | Cosine | Compares meaning regardless of text length. 1.0 is the same meaning; near 0 is unrelated. |
| Answers | Stored answer shown word for word | Fees and rules cannot be made up. No API key is needed. |
| Cutoff | 0.45 | Chosen by testing sample questions. Change `MIN_SCORE` in `app.py` to adjust it. |

## Test results

Measured on questions written after the data files, so the system had not been built around them.

| New questions | Correct |
|---|---|
| 20 it cannot answer (own seat, gate, prices, routes) | 19 said "not available" |
| 20 it can answer, worded to be easily confused with those | 13 got the right answer first |
| 36 general questions | 23 got the right answer first |

Three of the misses in the second row were common questions, so their wording has since been added to the data. The scores above are from before that.

Off-topic inputs: 24 of 28 were turned away. The rest share words with the dataset, such as "refund for my Amazon order".

## Limits

- It finds answers; it does not write them. It cannot combine several rows or remember earlier questions.
- It only knows what is in the Excel file.
- It cannot see bookings or accounts.
- It has no login. Run locally it is reachable only from this computer; once hosted, anyone with access to the app can use it.

Adding a language model after the search step would let it write conversational answers from the top matches.

## Running it

```
pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

Then open http://localhost:8501. The app builds the database on first start and rebuilds it when the Excel file or either JSON file changes. `python rag.py` builds it by hand.

New rows work without alternate phrasings, but adding a few improves matching. If you renumber rows, update the IDs in `alternate_questions.json` too.

## Hosting on Streamlit Community Cloud

1. Push this folder to GitHub. `.gitignore` leaves out `chroma_db/`, which the app rebuilds.
2. At https://share.streamlit.io, sign in with GitHub and create an app from the repository, with `app.py` as the main file.

No secrets or API keys are needed. The first start is slow because it installs PyTorch and downloads the model.
