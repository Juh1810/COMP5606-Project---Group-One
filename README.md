
# COMP5606 – Local Coffee Processing and Roasting Chatbot

**Sultan Qaboos University | College of Science | Department of Computer Science**

**Natural Language Processing (COMP5606) – Fall 2026**

**Submission Date:** 5 December 2026

---

## 1. Project Overview

This project implements a local document-grounded chatbot for coffee processing and roasting. The system uses four research papers as its knowledge corpus, retrieves relevant passages, and generates answers with source and page citations using a locally running language model.

The chatbot is designed to:

- Answer in-scope questions using the prepared corpus.
- Provide answers supported by source citations.
- Request clarification for ambiguous questions.
- Decline unsupported and out-of-scope questions.
- Handle conversational follow-up questions.
- Operate locally without relying on cloud-based language models.
- Record queries and responses for evaluation and analysis.

The baseline system uses BM25 retrieval and returns the highest-ranked passage. The improved system combines BM25 and dense retrieval through Reciprocal Rank Fusion (RRF), with Llama 3.2 3B for response generation.

---

## 2. Team Members

| Member | Student ID | Main Responsibility |
|---|---|---|
| Juhaina Hamed Al Subhi | 140615 | Corpus preparation, preprocessing, configurable chunking, evaluation dataset, dataset splitting and chunk-size experiment |
| Asma Ali Al Mughairi | 142111 | Retrieval implementation, retrieval metrics, evaluation dataset and Top-k experiment |
| Rinad Rashid Al Kindi | 140592 | Response generation, clarification and abstention, conversation handling, evaluation dataset and evaluation harness |

---

## 3. System Architecture

The system consists of the following main components:

1. Source inventory and document validation.
2. PDF extraction and text preprocessing.
3. Configurable overlapping chunking.
4. Document indexing and retrieval.
5. Hybrid retrieval using Reciprocal Rank Fusion.
6. Response generation using a local language model.
7. Clarification, abstention and conversation handling.
8. Evaluation, logging and failure analysis.

### Retrieval Methods

- TF-IDF
- BM25
- Dense semantic retrieval
- Hybrid retrieval (BM25 + Dense + RRF)

### Models

| Model | Purpose |
|---|---|
| all-MiniLM-L6-v2 | Sentence embeddings and semantic retrieval |
| llama3.2:3b | Local response generation |
| distilbert-base-uncased | BERTScore evaluation |

---

## 4. Repository Structure

```text
COMP5606-Project---Group-One/
│
├── README.md
├── requirements.txt
├── .gitignore
├── COMP5606_M2_Group_One.ipynb
│
├── chunking_config.json
├── generation_config.json
├── chunk_size_experiment_config.json
├── topk_experiment_config.json
├── prompt_experiment_config.json
│
├── data/
│   ├── corpus/
│   │   └── Four research papers (PDF)
│   │
│   └── eval/
│       ├── development.csv
│       ├── test_frozen.csv
│       └── freeze_date.txt
│
└── outputs/
    ├── source_inventory.csv
    ├── pages_extracted.csv
    ├── pages_cleaned.csv
    ├── chunks_prepared.csv
    ├── corpus_statistics.csv
    ├── chunks_per_source.png
    ├── evaluation_with_gold.csv
    ├── development_retrieval_metrics.csv
    ├── test_retrieval_metrics.csv
    ├── retrieval_ranks_per_question.csv
    ├── development_retrieval_failures.csv
    ├── retrieval_timing.csv
    ├── retrieval_memory.csv
    ├── chunk_size_results.csv
    ├── chunk_size_raw_results.csv
    ├── topk_experiment.csv
    ├── topk_raw_results.csv
    ├── cleaning_comparison.csv
    ├── hybrid_comparison.csv
    ├── experiment_log.jsonl
    └── chat_log.jsonl
```

The Jupyter notebook contains the implementation, evaluation code, technical report and required appendices.

Model weights are not included in the repository and must be downloaded during the initial setup.

---

## 5. Hardware and Software Environment

### Development Environment

The following specifications were recorded during the submitted Google Colab execution:

| Component | Specification |
|---|---|
| Environment | Google Colab |
| Operating System | Linux |
| Architecture | x86-64 |
| Python Version | 3.13.16 |
| CPU Cores | 2 |
| RAM | 13.6 GB |
| GPU | NVIDIA Tesla T4 |
| Ollama Version | 0.40.21 |

The project also supports CPU-only local execution, although response generation and evaluation may take longer without GPU acceleration.

### Main Dependencies

| Library | Recorded Version |
|---|---|
| PyPDF | 7.2.0 |
| NumPy | 2.4.6 |
| Pandas | 2.2.3 |
| Matplotlib | 3.10.0 |
| Scikit-learn | 1.6.1 |
| Rank-BM25 | 0.2.2 |
| Sentence Transformers | 5.7.0 |
| PyTorch | 2.14.1 |
| Transformers | 5.24.0 |
| Hugging Face Hub | 1.33.0 |
| Tokenizers | 0.23.3 |
| SciPy | 1.16.3 |
| psutil | 5.9.5 |
| Requests | 2.32.4 |
| ROUGE Score | 0.1.2 |
| BERTScore | 0.3.13 |

The Colab environment used the CUDA build of PyTorch (2.14.1+cu130). The appropriate PyTorch build should be selected according to the available hardware.

JupyterLab and IPython are also required; their exact versions were not recorded.

All Python dependencies are listed in `requirements.txt`.

---

## 6. Installation and Setup

### 6.1 Clone the Repository

```bash
git clone https://github.com/Juh1810/COMP5606-Project---Group-One.git
cd COMP5606-Project---Group-One
```

### 6.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 6.3 Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

If the recorded PyTorch version or build is unavailable for your platform, select a compatible CPU or CUDA build from:

https://pytorch.org/get-started/locally/

The recorded dependency versions are based on the submitted notebook. Installation on every platform has not been independently verified.

### 6.4 Install Ollama

Download and install Ollama from:

https://ollama.com/download

Download the language model:

```bash
ollama pull llama3.2:3b
```

Verify the downloaded model:

```bash
ollama list
```

Start the Ollama server if it is not already running:

```bash
ollama serve
```

The system communicates with Ollama through the local endpoint:

```text
http://localhost:11434
```

No cloud API key is required.

### 6.5 Download the Embedding and Evaluation Models

Run the following code once with internet access:

```python
from sentence_transformers import SentenceTransformer
from bert_score import score

SentenceTransformer(
    "all-MiniLM-L6-v2",
    cache_folder="data/models"
)

score(
    ["coffee"],
    ["coffee"],
    model_type="distilbert-base-uncased",
    lang="en",
    verbose=False
)
```

The embedding model is required for dense and hybrid retrieval. The DistilBERT model is required for BERTScore evaluation.

After the initial downloads, the models can be loaded locally.

---

## 7. Corpus and Data Preparation

The knowledge corpus consists of four research papers covering coffee processing, roasting, chemical changes, aroma formation and sensory properties.

| Source ID | Document | Pages |
|---|---|---:|
| S1 | Coffee Processing Methods, Coffee Quality and Related Environmental Issues | 9 |
| S2 | The Changes in Chemical Properties of Coffee During Roasting: A Review | 9 |
| S3 | Effects of Postharvest Processing on Aroma Formation in Roasted Coffee – A Review | 21 |
| S4 | Coffee Roasting, Blending, and Grinding: Nutritional, Sensorial and Sustainable Aspects | 11 |
| | **Total** | **50** |

### Source References

- S1: https://doi.org/10.11648/j.jfns.20210906.12
- S2: https://doi.org/10.1088/1755-1315/974/1/012115
- S3: https://doi.org/10.1111/ijfs.16261
- S4: https://doi.org/10.3390/agriculture13112116

### Data Preparation Pipeline

1. Validate source files and page counts.
2. Extract text from PDF documents.
3. Normalize and clean extracted text.
4. Remove irrelevant sections and publisher metadata.
5. Generate overlapping chunks.
6. Preserve source and page metadata.
7. Validate and export the prepared corpus.

### Final Corpus Statistics

| Property | Value |
|---|---:|
| Number of documents | 4 |
| Original PDF pages | 50 |
| Cleaned words | 22,172 |
| Number of chunks | 160 |
| Chunk size | 160 words |
| Chunk overlap | 20 words |

To rebuild the corpus, place the original PDFs in `data/corpus/` and execute Sections 3–6 of the notebook.

The prepared corpus is available in:

```text
outputs/chunks_prepared.csv
```

Chunking parameters can be configured using `chunking_config.json`.

---

## 8. Running the Chatbot

Launch JupyterLab from the repository root:

```bash
jupyter lab
```

Open:

```text
COMP5606_M2_Group_One.ipynb
```

### Execution Steps

1. Run the setup and corpus preparation sections.
2. Run the evaluation dataset and retrieval implementation sections.
3. Set `FREEZE = False` in Section 8 because the datasets are already frozen.
4. Skip the Colab-specific installation cells when running locally.
5. Ensure Ollama is running and the required model is installed.
6. Run Section 10 for response generation.
7. Run the chatbot demonstration in Section 10.5.

### Interactive Mode

In Section 10.5, set:

```python
RUN_INTERACTIVE = True
```

Execute the cell and enter questions in the input box.

Example interaction:

```text
You: What is honey processing?
Bot: ...
```

Available commands:

- `reset`: Start a new conversation.
- `quit`: Exit interactive mode.
- `exit`: Exit interactive mode.

### Example Questions

- What is honey processing?
- What are the stages of coffee roasting?
- What is the difference between wet and dry processing?
- What temperature should I use?
- Which café in Muscat has the best coffee?

The last two examples test clarification and out-of-scope question handling.

Queries and responses are recorded in:

```text
outputs/chat_log.jsonl
```

---

## 9. System Configuration

The final system uses the following configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 160 words |
| Chunk Overlap | 20 words |
| Retrieval Method | Hybrid RRF |
| Top-k | 3 |
| Embedding Model | all-MiniLM-L6-v2 |
| Generation Model | llama3.2:3b |
| Temperature | 0.0 |
| Prompt Version | grounded_v2 |
| Minimum Dense Score | 0.25 |
| Context Window | 4096 tokens |
| Maximum Generated Tokens | 300 |

Configuration files allow selected system parameters to be modified without changing the main implementation.

---

## 10. Evaluation Dataset

The evaluation dataset contains 100 test units represented by 115 question rows.

| Test Case | Description | Number of Units |
|---|---|---:|
| T1 | Direct factual questions | 40 |
| T2 | Synthesis and multi-part questions | 20 |
| T3 | Paraphrase pairs | 15 |
| T4 | Ambiguous questions | 10 |
| T5 | Unsupported and out-of-scope questions | 10 |
| T6 | Dialogue and follow-up questions | 5 |
| | **Total** | **100** |

### Development and Test Split

| Dataset | Test Units | Question Rows |
|---|---:|---:|
| Development | 50 | 57 |
| Frozen Test | 50 | 58 |
| Total | 100 | 115 |

Paraphrase pairs are kept within the same split to prevent data leakage.

**Freeze Date:** 5 December 2026

The datasets are available in:

```text
data/eval/development.csv
data/eval/test_frozen.csv
data/eval/freeze_date.txt
```

The frozen test set must not be modified or used for parameter tuning.

When reproducing the evaluation, load the submitted datasets after Section 8:

```python
import ast
import pandas as pd

dev_df = pd.read_csv(
    EVAL_DIR / "development.csv",
    keep_default_na=False,
    converters={"gold_chunks": ast.literal_eval}
)

test_df = pd.read_csv(
    EVAL_DIR / "test_frozen.csv",
    keep_default_na=False,
    converters={"gold_chunks": ast.literal_eval}
)

assert len(dev_df) == 57
assert len(test_df) == 58

assert (
    EVAL_DIR / "freeze_date.txt"
).read_text().strip() == "2026-12-05"
```

---

## 11. Evaluation Methods

### Retrieval Evaluation

- Recall@K
- Hit@K
- Mean Reciprocal Rank (MRR)
- Source-level retrieval coverage
- Retrieval latency
- Memory usage

### Response Generation Evaluation

- Exact Match (EM)
- Token-level F1
- ROUGE-L
- BERTScore
- Citation validity
- Correct clarification and refusal behaviour
- Answer correctness and faithfulness
- Cohen's Kappa

### Controlled Experiments

| Experiment | Tested Values |
|---|---|
| Chunk Size | 80, 120, 160 words |
| Top-k | 1, 3, 5 |
| Prompt Design | minimal_v1, grounded_v2 |

### Reproducing the Evaluation

| Notebook Section | Component |
|---|---|
| Section 11 | Evaluation metrics and development evaluation |
| Section 12 | Chunk-size controlled experiment |
| Section 13 | Top-k and prompt-design experiments |
| Section 14 | Frozen test evaluation |
| Section 15 | Failure analysis and error-driven improvements |
| Section 17 | Experiment log and required appendices |

Evaluation results and raw outputs are stored in the `outputs/` directory.

Run new experiments in a separate working copy to preserve the original submitted results.

---

## 12. Main Results

The following results were obtained using the final 160-word chunk configuration.

| System | Development Recall@3 | Test Recall@3 |
|---|---:|---:|
| TF-IDF | 0.6259 | 0.7500 |
| BM25 | 0.6294 | 0.6563 |
| Dense | 0.6933 | 0.5729 |
| Hybrid | 0.7181 | 0.6806 |

Hybrid retrieval achieved the strongest Recall@3 on the development set, while TF-IDF achieved the strongest Recall@3 on the frozen test set.

The chunk-size experiment supported the selection of 160-word chunks with a 20-word overlap.

A Top-k value of 3 was selected as a balance between retrieval performance and context length.

These results represent retrieval performance, not overall chatbot answer accuracy.

---

## 13. Offline Execution Check

Internet access is required during the initial installation and model downloads only.

To test the system offline:

1. Install all required dependencies.
2. Download the embedding, generation and evaluation models.
3. Ensure Ollama is running locally.
4. Disconnect internet access.
5. Start a fresh Jupyter kernel.
6. Skip package-installation and model-download cells.
7. Load the embedding model using `local_files_only=True`.
8. Execute the retrieval and response-generation components.
9. Test direct answers, clarification, abstention and follow-up questions.
10. Verify that queries and responses are logged successfully.

Offline loading can be enforced by setting the following environment variables before importing or loading the models:

```python
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
```

The system is designed to operate using local documents, locally cached models and the local Ollama server.

The submitted notebook contains a Colab demonstration. A disconnected local execution should be performed to independently verify offline operation.

---

## 14. Limitations and Future Work

- The knowledge corpus is limited to four research papers.
- Retrieval performance varies depending on question wording and complexity.
- Generated answers may require additional citation and faithfulness verification.
- Local response generation can be slow on CPU-only hardware.
- Full answer-generation evaluation, prompt-design evaluation and human scoring were not completed in the submitted archive due to execution-time limitations.

Future improvements include:

- Expanding the knowledge corpus.
- Improving retrieval and citation validation.
- Optimizing local response-generation performance.
- Completing comprehensive answer-generation and human evaluation.
- Improving dialogue and ambiguity handling.

---

## 15. Attribution and Documentation

Research paper references, external libraries, pretrained models and AI-assisted contributions are documented in the notebook's attribution register.

The notebook also includes:

- Experiment log.
- Contribution record.
- Individual learning reflections.
- Failure analysis.
- Failed attempts and negative results.
- Final conclusion.

Third-party resources remain subject to their respective licences.

---

**COMP5606 – Natural Language Processing**

**Sultan Qaboos University – Fall 2026**

**Group One**
