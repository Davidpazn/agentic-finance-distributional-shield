# Agentic Finance — Agentic RAG Notebook + CSVs

This package adds an agentic retrieval-augmented generation layer on top of the Distributional Shield framework.

## Files

- `notebooks/Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb` — the notebook; reads the five shield evidence logs from its own directory when all five are there, and from `data/` otherwise. If neither place has all five, it stops and names the missing files. The Agent_Negotiator notebook writes all five. All_Examples writes three of them, so after a run of All_Examples alone the notebook still reads `data/`, and prints that it does not use the logs next to it.
- `data/agentic_rag_corpus.csv` — RAG corpus built from shield assumptions, audit rows, committee decisions, committee opinions, negotiator outcomes, and negotiation offers.
- `data/agentic_rag_queries.csv` — example governance and execution questions.
- `data/agentic_rag_retrieval_log.csv` — top-k retrieved evidence per query.
- `data/agentic_rag_agent_opinion_log.csv` — Retriever, EvidenceQuality, DistributionalRisk, and Compliance agent votes.
- `data/agentic_rag_answer_log.csv` — final grounded answers and execution/escalation/rejection status.

Running the notebook writes fresh copies of these next to it; curated sample copies are committed in `data/`.

## Design invariant

The RAG layer explains and grounds decisions; it does not authorize execution. For a question about a trade, if the retrieved evidence is weak, missing or contradictory, or the shield rejected or escalated the trade, the final answer fails closed. A conceptual question that matches one of the notebook's fixed answers (typed validation, audit and governance) gets that answer whatever the retrieval score; any other question with weak evidence escalates.
