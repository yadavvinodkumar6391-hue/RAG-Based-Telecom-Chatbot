
# RAG-Based Telecom Customer Support Chatbot

## 1. Project Overview

This project implements a Retrieval-Augmented Generation (RAG)
system for telecom customer support using an instruction-fine-tuned
GPT-2 Medium model with 355 million parameters.

The system retrieves relevant information from a telecom knowledge
base using semantic similarity search and integrates the retrieved
documents into the LLM prompt to generate context-aware responses.

The GPT-2 Transformer architecture was implemented from scratch
using PyTorch, with pretrained weights reused for instruction
fine-tuning.

Unlike a standalone language model, the RAG system enables the
LLM to access external domain-specific knowledge without
retraining its parameters.

The project uses a synthetic Airtel knowledge base for
educational and experimental purposes.

## 2. Google Colab Notebook

Run the complete implementation using Google Colab.

[![Open In Colab](https://colab.research.google.com/drive/1i5eGOHBdPqfcPIa7E8CtdqAvf7udTGof?usp=sharing)](YOUR_COLAB_LINK_HERE)

**Notebook:** RAG_System__For__the_Telecom_Customer_.ipynb

The notebook contains the complete implementation of document
processing, semantic retrieval, prompt augmentation, GPT-2
inference, evaluation and interactive chatbot functionality.

A compatible fine-tuned GPT-2 checkpoint and model architecture
file are required to execute the generation pipeline.

## 3. Project Objectives

- Develop an end-to-end RAG-based customer support system.
- Integrate external knowledge with a fine-tuned LLM.
- Implement semantic document retrieval using Sentence Transformers.
- Build a vector index using FAISS.
- Generate context-aware responses using a custom GPT-2 architecture.
- Reduce unsupported responses through knowledge retrieval.
- Compare LLM responses with and without RAG.
- Evaluate retrieval performance using Precision@K, Recall@K and MRR.
- Develop an interactive telecom customer support chatbot.

## 4. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| PyTorch | Deep learning and LLM inference |
| GPT-2 Medium | Response generation |
| Sentence Transformers | Semantic document embeddings |
| all-MiniLM-L6-v2 | Document and query embedding model |
| FAISS | Vector indexing and similarity search |
| Tiktoken | GPT-2 tokenization |
| Pandas | Knowledge base management |
| NumPy | Numerical computation |
| Matplotlib | Evaluation visualization |
| Google Colab | Development environment |
| Google Drive | Model and vector index storage |

## 5. System Architecture

```mermaid
flowchart TD
    A[Telecom Knowledge Base] --> B[Document Chunking]
    B --> C[Sentence Transformer]
    C --> D[384-Dimensional Embeddings]
    D --> E[FAISS Vector Index]

    F[Customer Query] --> G[Query Embedding]
    G --> H[Cosine Similarity Search]
    E --> H
    H --> I[Top-K Relevant Documents]
    I --> J[Similarity Threshold Filtering]
    J --> K[Context Window Management]
    F --> L[Augmented Prompt]
    K --> L
    L --> M[GPT-2 Tokenizer]
    M --> N[Fine-Tuned GPT-2 Medium]
    N --> O[Autoregressive Token Generation]
    O --> P[Customer Support Response]
```

## 6. Telecom Knowledge Base

The knowledge base consists of 15 synthetic telecom documents
covering recharge plans, network troubleshooting, broadband,
SIM activation, billing, roaming and customer support.

**Dataset:** airtel_database.csv

### Dataset Structure

| Column | Description |
|--------|-------------|
| Document_ID | Unique document identifier |
| Category | Customer support category |
| Content | Textual knowledge or support information |

### Knowledge Base Categories

| Document IDs | Category |
|--------------|----------|
| D01–D04 | Recharge plans |
| D05–D06 | Network troubleshooting |
| D07–D08 | Broadband services |
| D09–D10 | SIM activation and replacement |
| D11 | Billing |
| D12 | International roaming |
| D13 | OTT subscriptions |
| D14 | Data balance |
| D15 | Customer support |

### Sample Knowledge Base Entry

| Document_ID | Category | Content |
|-------------|----------|---------|
| D03 | Recharge | The Rs 349 recharge plan provides 2 GB data per day and unlimited calling for 28 days. |
| D05 | Network | If mobile internet is not working, restart the phone and check mobile data settings. |
| D12 | Roaming | International roaming packages can be activated through the Airtel application. |

**Disclaimer:** These documents are synthetic examples and do
not represent verified or current Airtel policies or recharge plans.

## 7. RAG Implementation Methodology

### 7.1 Document Chunking

The knowledge base documents are divided into smaller chunks
before generating semantic embeddings.

| Parameter | Value |
|-----------|-------|
| Chunk size | 100 words |
| Chunk overlap | 20 words |
| Total source documents | 15 |
| Total document chunks | 15 |

The source documents are short, so each document produces
a single chunk in the current implementation.

Document IDs and category information are preserved as metadata.

### 7.2 Semantic Embeddings

The all-MiniLM-L6-v2 Sentence Transformer model converts
text into dense 384-dimensional numerical vectors.

```python
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

document_embeddings = embedding_model.encode(
    chunks,
    normalize_embeddings=True,
    convert_to_numpy=True
)
```

The document embedding matrix has dimensions:

    (15, 384)

Semantically related documents are represented by vectors
that are close to one another in the embedding space.

### 7.3 FAISS Vector Index

FAISS is used to store and retrieve document embeddings.

The implementation uses IndexFlatIP for exact inner-product
similarity search.

```python
import faiss

embedding_dim = document_embeddings.shape[1]

index = faiss.IndexFlatIP(embedding_dim)

index.add(document_embeddings)
```

Since the document and query embeddings are normalized,
their inner product is equivalent to cosine similarity.

### 7.4 Cosine Similarity

Cosine similarity measures the semantic similarity between
a customer query and a knowledge base document.

$$
\text{CosineSimilarity}(q,d)=
\frac{q^Td}{\|q\|\|d\|}
$$

Where:

- q represents the query embedding.
- d represents the document embedding.

Documents are ranked according to their similarity scores.

### 7.5 Top-K Document Retrieval

When a customer submits a query:

1. Convert the query into a 384-dimensional embedding.
2. Normalize the query embedding.
3. Search the FAISS vector index.
4. Retrieve the Top-K most similar documents.
5. Filter documents using a similarity threshold.
6. Pass the selected documents to the prompt construction module.

Default retrieval configuration:

| Parameter | Value |
|-----------|-------|
| Top-K | 3 |
| Similarity threshold | 0.30 |
| Similarity metric | Cosine similarity |
| Vector index | FAISS IndexFlatIP |

The similarity threshold is experimental and requires
calibration on a larger evaluation dataset.

## 8. Large Language Model Architecture

The generation component uses a custom GPT-2 Medium
Transformer architecture implemented using PyTorch.

Pretrained GPT-2 weights were reused and subsequently
instruction fine-tuned.

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Model | GPT-2 Medium |
| Model parameters | 355M |
| Vocabulary size | 50,257 |
| Context length | 1,024 tokens |
| Embedding dimension | 1,024 |
| Transformer layers | 24 |
| Attention heads | 16 |
| Dropout rate | 0.0 |
| QKV bias | True |

### Transformer Components

- Token embeddings.
- Positional embeddings.
- Causal multi-head self-attention.
- Layer normalization.
- GELU activation.
- Feed-forward neural networks.
- Residual connections.
- Linear vocabulary projection layer.

### Model Loading

The trained model is loaded from Google Drive.

```python
from gpt_model import GPTModel

model = GPTModel(BASE_CONFIG)

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model = model.to(device)
model.eval()
```

The RAG system does not modify or retrain the LLM parameters.

## 9. Retrieval-Augmented Prompt Construction

The retrieved documents are combined with the customer query
using an instruction-based prompt template.

Example:

```text
### Instruction:
You are an Airtel customer support assistant.
Answer the customer question using only the provided context.
Do not invent information.
If the context is insufficient, say so.
Cite the relevant document ID.

### Input:

Context:
[D03] The Rs 349 recharge plan provides 2 GB data per day
and unlimited calling for 28 days.

Customer Question:
What are the benefits of the Rs 349 recharge plan?

### Response:
```

The augmented prompt is tokenized using the GPT-2 tokenizer
and passed to the fine-tuned language model.

The 384-dimensional retrieval embeddings are not directly
passed into the GPT-2 Transformer. Instead, retrieved text
is tokenized using the GPT-2 tokenizer and converted into
the model's own 1,024-dimensional token embeddings.

## 10. Autoregressive Token Generation

Without RAG, the language model predicts the next token
using the query and previously generated tokens.

$$
P(y_t \mid q,y_{<t})
$$

With RAG, the model also receives retrieved documents.

$$
P(y_t \mid D_q,q,y_{<t})
$$

Where:

- q represents the customer query.
- D_q represents the retrieved knowledge.
- y_t represents the next generated token.
- y_<t represents previously generated tokens.

### Generation Pipeline

```mermaid
flowchart TD
    A[Augmented Prompt] --> B[GPT-2 Tokenizer]
    B --> C[Input Token IDs]
    C --> D[Token and Positional Embeddings]
    D --> E[24 Transformer Blocks]
    E --> F[Vocabulary Logits]
    F --> G[Next Token Selection]
    G --> H[Append Generated Token]
    H --> I{Stopping Condition}
    I -->|Continue| C
    I -->|Stop| J[Decode Generated Tokens]
    J --> K[Final Response]
```

### Supported Generation Strategies

- Greedy decoding.
- Temperature-based sampling.
- Top-K token sampling.
- End-of-sequence token handling.

The default RAG response function uses greedy decoding
with temperature set to 0.0.

## 11. Context Window Management

GPT-2 Medium supports a maximum context length of 1,024 tokens.

The system reserves tokens for response generation before
adding retrieved documents to the prompt.

    Maximum input tokens = Context length - Generation budget

For the default configuration:

    Maximum input tokens = 1024 - 128 = 896

Documents are added only when the resulting prompt fits
within the available input token budget.

This prevents retrieved context from being truncated
during response generation under the configured budget.

## 12. Experimental Evaluation

The retrieval system was evaluated using eight customer
support queries with manually specified relevant document IDs.

### 12.1 Evaluation Metrics

#### Precision@K

Measures the proportion of retrieved documents that are relevant.

$$
Precision@K =
\frac{|Relevant \cap Retrieved|}{K}
$$

#### Recall@K

Measures the proportion of relevant documents successfully
retrieved within the top K results.

$$
Recall@K =
\frac{|Relevant \cap Retrieved|}{|Relevant|}
$$

#### Mean Reciprocal Rank (MRR)

Measures the ranking position of the first relevant document.

$$
MRR = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{rank_i}
$$

Queries without a relevant retrieved document receive
a reciprocal rank of zero.

### 12.2 Retrieval Evaluation Results

| Metric | Result |
|--------|--------|
| Precision@3 | 37.50% |
| Recall@3 | 100.00% |
| Mean Reciprocal Rank | 1.0000 |
| Hit Rate@3 | 100.00% |
| Evaluation queries | 8 |
| Knowledge base documents | 15 |

The retrieval system successfully retrieved all annotated
relevant documents within the top three results.

An MRR of 1.0 indicates that the first retrieved document
was relevant for every evaluation query.

Hit Rate@3 is derived from the recorded retrieval results.

### 12.3 Evaluation Across Different K Values

| K | Precision@K | Recall@K | MRR |
|---|-------------|----------|-----|
| 1 | 100.00% | 93.75% | 1.0000 |
| 2 | 50.00% | 93.75% | 1.0000 |
| 3 | 37.50% | 100.00% | 1.0000 |
| 4 | 28.13% | 100.00% | 1.0000 |
| 5 | 22.50% | 100.00% | 1.0000 |
| 6 | 18.75% | 100.00% | 1.0000 |
| 7 | 16.07% | 100.00% | 1.0000 |

K = 3 is the smallest evaluated retrieval depth that
achieves 100% recall on the current evaluation dataset.

Increasing K beyond 3 does not improve recall but
introduces additional irrelevant documents.

These results are specific to the small synthetic
knowledge base and evaluation dataset.

### 12.4 Generation Evaluation

The generated responses are compared against expected
answers and reference document IDs.

The notebook includes:

- Expected answer comparison.
- Expected source identification.
- Source mention checks.
- Comparative testing with and without RAG.
- Testing queries with insufficient knowledge.

Retrieval accuracy does not guarantee generation accuracy.
The GPT-2 model may still generate incorrect, incomplete
or repetitive responses despite retrieving relevant documents.

No verified aggregate generation accuracy is claimed.

## 13. Example Customer Queries

The following examples show the intended responses
according to the synthetic knowledge base.

### Recharge Plan Query

**Customer:**

What are the benefits of the Rs 349 recharge plan?

**Expected grounded response:**

The Rs 349 recharge plan provides 2 GB data per day
and unlimited calling for 28 days. [D03]

### Network Troubleshooting

**Customer:**

My mobile internet is not working. What should I do?

**Expected grounded response:**

Restart your phone and check mobile data settings.
You can also enable and disable airplane mode and
check network coverage. [D05, D06]

### International Roaming

**Customer:**

How can I activate international roaming?

**Expected grounded response:**

International roaming packages can be activated
through the Airtel application. [D12]

### Unknown Information

**Customer:**

Does Airtel provide free laptop insurance?

**Desired behavior:**

I do not have sufficient information in the telecom
knowledge base.

These are reference responses, not guaranteed model outputs.

## 14. RAG vs Standalone LLM

| Feature | Standalone LLM | RAG-Based LLM |
|---------|----------------|---------------|
| Knowledge source | Learned parameters | Parameters and retrieved documents |
| External knowledge retrieval | No | Yes |
| Knowledge updates | May require retraining | Update knowledge base and index |
| Domain-specific context | Limited | Retrieved dynamically |
| Source citations | Not inherently available | Supported through document metadata |
| Hallucination risk | Present | Can be reduced, but not eliminated |
| Context construction | Customer query | Query and retrieved documents |

The notebook implements both generation approaches
to support comparative evaluation.

## 15. Interactive Customer Support Chatbot

The final implementation provides an interactive
command-line chatbot.

The customer enters a query, and the system performs:

1. Query embedding.
2. Semantic document retrieval.
3. Similarity threshold filtering.
4. Context-aware prompt construction.
5. GPT-2 autoregressive token generation.
6. Response decoding.

```python
while True:

    query = input("Customer: ").strip()

    if query.lower() in ["exit", "quit", "bye"]:
        break

    if not query:
        continue

    response = generate_rag_response(
        query=query,
        model=model,
        tokenizer=tokenizer,
        device=device,
        retrieval_k=3,
        max_new_tokens=128,
        min_similarity=0.30,
        verbose=False
    )

    print("Assistant:", response)
```

The chatbot currently supports independent single-turn queries.

## 16. Repository Structure

Suggested repository organization:

```text
RAG-Telecom-Customer-Support/
|
|-- RAG_System__For__the_Telecom_Customer_.ipynb
|-- README.md
|-- requirements.txt
|
|-- data/
|   |-- airtel_database.csv
|
|-- models/
|   |-- gpt_model.py
|   |-- config.json
|
|-- vector_store/
|   |-- airtel_vector.index
|   |-- airtel_chunks.json
|
|-- results/
    |-- retrieval_evaluation.png
```

The fine-tuned GPT-2 checkpoint is stored separately
in Google Drive because of its large file size.

The CSV database, FAISS index and chunk metadata
can be generated by executing the notebook.

## 17. Installation and Execution

### Step 1: Install Dependencies

```bash
pip install torch sentence-transformers faiss-cpu pandas numpy tiktoken matplotlib
```

### Step 2: Open Google Colab

Open the project notebook using the Google Colab link
provided in Section 2.

Enable GPU acceleration for faster model inference:

    Runtime > Change runtime type > GPU

### Step 3: Mount Google Drive

```python
from google.colab import drive

drive.mount('/content/drive')
```

### Step 4: Configure Model Files

Place the following files in Google Drive:

```text
MyDrive/
|
|-- GPT_Model/
    |-- gpt_model.py
    |-- config.json
    |-- gpt2-medium355M-sft.pth
```

These files must correspond to the same GPT-2 architecture
and instruction-fine-tuned checkpoint.

### Step 5: Execute the Notebook

Run the notebook cells sequentially:

1. Create the synthetic telecom knowledge base.
2. Perform document chunking.
3. Generate document embeddings.
4. Build the FAISS vector index.
5. Implement semantic document retrieval.
6. Construct RAG-augmented prompts.
7. Load the fine-tuned GPT-2 model.
8. Implement autoregressive generation.
9. Evaluate retrieval and generation performance.
10. Launch the interactive chatbot.

## 18. Model and Vector Database Persistence

The trained model and RAG knowledge base are stored
separately in Google Drive.

```text
MyDrive/
|
|-- GPT_Model/
|   |-- gpt_model.py
|   |-- config.json
|   |-- gpt2-medium355M-sft.pth
|
|-- Airtel_RAG/
    |-- airtel_database.csv
    |-- airtel_vector.index
    |-- airtel_chunks.json
```

Saving the vector index and chunk metadata allows
future sessions to reuse document embeddings without
recomputing the entire knowledge base.

## 19. Key Achievements

- Developed an end-to-end RAG-based telecom customer support system.
- Integrated an instruction-fine-tuned GPT-2 Medium model
  with an external knowledge retrieval pipeline.
- Implemented 384-dimensional semantic embeddings using MiniLM.
- Developed FAISS-based exact cosine similarity search.
- Implemented context-aware autoregressive token generation.
- Achieved 100% Recall@3 on eight evaluation queries.
- Achieved 37.5% Precision@3 and an MRR of 1.0.
- Evaluated retrieval performance across seven different K values.
- Implemented context window management and similarity filtering.
- Developed comparative testing with and without RAG.
- Built an interactive customer support chatbot.

## 20. Business Applications

The proposed system can support telecom use cases such as:

- Automated customer support.
- Recharge plan information.
- Network troubleshooting.
- Broadband service assistance.
- SIM activation and replacement guidance.
- Billing-related queries.
- International roaming assistance.
- Frequently asked question automation.

Potential business benefits include reduced support workload,
faster response times and improved access to domain knowledge.

These business improvements have not been measured
in a production environment.

## 21. Limitations

- The knowledge base contains only 15 synthetic documents.
- Retrieval evaluation uses eight test queries.
- GPT-2 Medium has a limited context window of 1,024 tokens.
- The model may generate inaccurate or repetitive responses.
- Similarity threshold filtering does not guarantee factual correctness.
- Exact vector search may become expensive for large knowledge bases.
- The system does not currently access live customer account data.
- Multi-turn conversation memory is not implemented.
- Production-level security and privacy controls are not implemented.
- The project is not an official Airtel customer support service.

## 22. Future Scope

- Expand the knowledge base using verified telecom documentation.
- Integrate hybrid search using BM25 and semantic embeddings.
- Implement cross-encoder document reranking.
- Explore larger instruction-tuned language models.
- Fine-tune the LLM using domain-specific instruction datasets.
- Evaluate answer faithfulness using RAGAS or DeepEval.
- Implement multilingual customer support.
- Add multi-turn conversational memory.
- Integrate authenticated customer account APIs.
- Implement human-agent escalation.
- Develop a Streamlit or Gradio interface.
- Deploy the system using FastAPI and Docker.
- Explore Agentic AI for automated customer support workflows.

## 23. References and Acknowledgements

- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
  https://arxiv.org/abs/2005.11401

- Attention Is All You Need.
  https://arxiv.org/abs/1706.03762

- Build a Large Language Model (From Scratch), Sebastian Raschka.
  https://github.com/rasbt/LLMs-from-scratch

- OpenAI GPT-2.
  https://github.com/openai/gpt-2

- FAISS.
  https://github.com/facebookresearch/faiss

- Sentence Transformers.
  https://www.sbert.net/

- MiniLM Embedding Model.
  https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

- PyTorch.
  https://pytorch.org/

## 24. Author

**Vinod Kumar Yadav**

M.Tech in Computer Science
Indian Statistical Institute (ISI), Kolkata

Research Interests:
Data Science, Machine Learning, Deep Learning,
Natural Language Processing, Generative AI,
Large Language Models and Retrieval-Augmented Generation.

---

If you find this project useful, consider giving the
repository a star.

