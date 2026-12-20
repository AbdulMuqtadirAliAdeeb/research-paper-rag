# Research Paper Assistant

A chat app that answers questions about a folder of research papers and shows which sections it used. It runs entirely on your own machine: Docling parses the PDFs, LlamaIndex handles the index, and Ollama serves Llama 3.1 8B and the embedding model. No API keys.

## Results

I tested it on 54 questions about 51 papers, mostly from a 2018 transport engineering conference. 46 have a checkable answer in one paper, and 8 cannot be answered from the papers.

| | First version | Current version |
|---|---|---|
| Passage with the answer is in the top 4 | 23 of 46 | **44 of 46** |
| Correct answers | 26 of 46 | **43 of 46** |
| Correct answers on held-out questions | 12 of 23 | **21 of 23** |
| Declined the unanswerable questions | 8 of 8 | 8 of 8 |
| Typical time per answer (RTX 4060 Laptop, 8 GB) | about 115 s | **2.5 s** |

The 2.5 s is the median for single questions with the model already loaded. In the app, the first question took about 7 s and a follow-up about 5 s.

Half of the questions (the dev split) guided the changes. The other half was held out until the design was fixed.

## What made the difference

The first version usually found the right paper (43 of 46 in the top 4) but often missed the passage inside it.

- **Even chunks.** Splitting only at headings gave chunks from under 100 to almost 35,000 characters. Sections are now split into pieces of about 400 tokens, each labelled with its paper's title. Reference lists and near-empty sections are dropped.
- **Hybrid search.** Embedding search is combined with BM25 keyword search, which catches exact names and terms. On the dev questions this raised passage recall in the top 6 from 21 to 23 of 23.
- **Embedding prefixes.** `nomic-embed-text` expects `search_query:` and `search_document:` prefixes, which were missing.
- **A sensible context window.** LlamaIndex asked Ollama for the model's full 131k-token window. That needed 21 GB, so the model ran on the CPU. At 8k tokens it fits on the GPU.
- **A stricter prompt.** The model must answer only from the excerpts, name the paper, and say so when the answer is not there.

## Where it fails

- **Similar papers get confused.** Asked about an airport concentration study, it answered from a different paper on Colombian airports, although the right passage was ranked first.
- **Two regressions.** The first version answered two questions that this one misses. In one, the passage was not retrieved. In the other, the passage was ranked first but the model left out one of the two figures.
- **Partial answers.** For a question about the Tesla Model 3's range, it gave a general range for electric cars before saying the exact figure was not there. The scoring counts that as declining.

## Limits of the evaluation

- The set is small, and the questions were written with AI assistance from the text of the papers, so real questions may be harder to match.
- Answers are scored by checking for the expected figures or terms, not by a human reading each one.
- Every answerable question is about a single paper. Questions that compare papers are not tested.
- First-version answers were scored with a 16k context window to make the run practical. Its 115 s is from four questions at the original setting.
- First-version numbers come from code that is not in this repository.

## Run it

Needs Python 3.12 and [Ollama](https://ollama.com).

```
ollama pull llama3.1:8b
ollama pull nomic-embed-text
pip install -r requirements.txt
```

Put PDFs in `data/`, then:

```
python build_index.py --no-chat   # parse and index new PDFs, resumes if interrupted
streamlit run app.py              # chat in the browser, or upload more PDFs there
```

`python build_index.py` without the flag chats in the terminal.

```
python -m pytest tests                      # unit tests, no Ollama needed
python eval/evaluate.py --retrieval-only    # retrieval scores
python eval/evaluate.py                     # retrieval and answers
```

The papers are not included, so the evaluation only reproduces with the same PDFs in `data/`. The file names are in `eval/questions.jsonl`, and the full answers are in `eval/results.json`.

## Files

| | |
|---|---|
| `rag.py` | parsing, chunking, hybrid search, chat engine |
| `app.py` | Streamlit interface |
| `build_index.py` | command-line indexing and chat |
| `eval/` | questions, scoring script, saved results |
| `tests/` | unit tests |
