# DocQuery Evaluation Report

- **PDF:** B.-Tech-AI-DS_-Course-Curriculum_as-per-NBA.pdf (88 pages, 178 chunks)
- **Embedding build time:** 35.124s

## Summary

| item | before | after |
| --- | --- | --- |
| change_made | BM25 | Embeddings (nomic-embed-text) |
| model | granite4.2:3b | granite4.2:3b |
| chunk_size | 120-150 words | 120-150 words |
| accuracy_percent | 44.0 | 52.0 |
| easy_accuracy_percent | 70.0 | 70.0 |
| hard_accuracy_percent | 10.0 | 10.0 |
| absent_accuracy_percent | 60.0 | 100.0 |
| made_up_percent | 0.0 | 0.0 |
| average_time_seconds | 31.21 | 29.43 |
| memory_used_gb | 2.508 | 2.85 |

## Three Worst Failures

### 1. Q6 (easy, After (Embeddings))
- **Question:** Who wrote the textbook prescribed for Quantum Physics?
- **Expected:** Arthur Beiser (Page 24)
- **Actual:** The model returned an unreadable response. Please try again.
- **Retrieved pages:** 23;24;24;26 | **Cited pages:** None
- **Likely cause:** Runtime error during evaluation: The model returned an unreadable response. Please try again.
- **Next fix:** Check Ollama service/model availability and inspect the failing query logs.

### 2. Q8 (easy, After (Embeddings))
- **Question:** What are the 3Vs of Big Data listed in the Big Data Management syllabus?
- **Expected:** Volume, Velocity, Variety (Page 60)
- **Actual:** The model returned an unreadable response. Please try again.
- **Retrieved pages:** 60;59;84;60 | **Cited pages:** None
- **Likely cause:** Runtime error during evaluation: The model returned an unreadable response. Please try again.
- **Next fix:** Check Ollama service/model availability and inspect the failing query logs.

### 3. Q12 (hard, After (Embeddings))
- **Question:** Which carries more credits, the final-year B.Tech Project or the seventh-semester Internship, and by how much?
- **Expected:** B.Tech Project, by 15 credits (16 vs 1) (Page 9)
- **Actual:** The model returned an unreadable response. Please try again.
- **Retrieved pages:** 9;8;7;12 | **Cited pages:** None
- **Likely cause:** Runtime error during evaluation: The model returned an unreadable response. Please try again.
- **Next fix:** Check Ollama service/model availability and inspect the failing query logs.
