# NordicEnergy AI

### Intelligent Energy Analytics using Large Language Models and Retrieval Augmented Generation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## 1. Project Overview

NordicEnergy AI is an ongoing project focused on developing an intelligent energy information and analytics platform using Large Language Models (LLMs), Retrieval Augmented Generation (RAG), and Norwegian electricity data.

The project explores how language models can retrieve, understand and communicate energy-related information from reliable documents and structured datasets.

The long-term objective is to develop a system that provides accurate, evidence-supported answers to energy-related questions while reducing hallucinations and acknowledging uncertainty when sufficient information is unavailable.

## 2. Problem Statement

Energy information in Norway is distributed across government reports, electricity market databases, technical documents and research publications.

Retrieving relevant information from these sources can be time-consuming. Although Large Language Models provide a convenient way to access information through natural language, they can generate inaccurate or unsupported answers, particularly when dealing with specialised terminology, recent statistics and domain-specific questions.

This project investigates how external knowledge, semantic retrieval, structured data analysis and answer validation can improve the reliability of LLM-based energy applications.

## 3. Project Objectives

- Understand and implement the fundamental components of LLM-based applications.
- Investigate tokenisation and multilingual text processing.
- Develop semantic information retrieval using embeddings and vector similarity.
- Build a RAG pipeline for Norwegian energy documents.
- Evaluate factual correctness, faithfulness and hallucination.
- Integrate electricity consumption, production and market data.
- Develop an end-to-end AI application with source references.
- Explore deployment, monitoring and reproducibility.

## 4. Proposed System Architecture

The planned system combines document retrieval with structured data analysis.

```mermaid
flowchart TD
    A[User Question] --> B[Query Processing]
    B --> C[Document Retrieval]
    B --> D[Structured Data Analysis]
    E[Energy Reports and Documents] --> F[Document Processing]
    F --> G[Embeddings and Vector Database]
    G --> C
    H[Electricity Data and APIs] --> I[SQL Database]
    I --> D
    C --> J[Large Language Model]
    D --> J
    J --> K[Answer Validation]
    K --> L[Answer with Sources and Insights]
```

This architecture represents the planned application. Individual components will be implemented and evaluated progressively.

## 5. Technologies

| Category | Technologies | Status |
|---|---|---|
| Programming | Python | In use |
| Deep Learning | PyTorch | In use |
| Language Models | Qwen2.5-0.5B-Instruct | In use |
| NLP Framework | Hugging Face Transformers | In use |
| Development | Google Colab, Jupyter Notebook | In use |
| Version Control | GitHub | In use |
| Embeddings | Sentence Transformers | Planned |
| Vector Search | FAISS | Planned |
| Database | PostgreSQL | Planned |
| RAG Framework | LangChain | Under consideration |
| Backend | FastAPI | Planned |
| Frontend | Streamlit | Planned |
| Deployment | Docker, Azure | Planned |

## 6. Implementation and Experimental Findings

### Phase 01: LLM and RAG Fundamentals

**Status:** Completed

**Notebook:** [01_llm_fundamentals.ipynb](notebooks/01_llm_fundamentals.ipynb)

**Model:** Qwen/Qwen2.5-0.5B-Instruct

The first phase establishes a baseline understanding of pretrained language model behaviour before implementing automatic information retrieval.

### 6.1 Environment Setup

The development environment was configured using Python, Hugging Face Transformers and PyTorch.

```python
from transformers import AutoTokenizer, pipeline

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

generator = pipeline(
    task="text-generation",
    model=model_name,
    tokenizer=tokenizer,
    device=-1
)
```

A small pretrained language model was selected to conduct introductory experiments without additional model training.

### 6.2 Tokenisation Experiment

The following energy-related sentence was used to investigate how natural language is converted into numerical token IDs.

**Input**

```text
Norway produces electricity from hydropower.
```

**Output**

```text
Tokens:
['Nor', 'way', 'Ġproduces', 'Ġelectricity',
 'Ġfrom', 'Ġhy', 'drop', 'ower', '.']

Token IDs:
[32663, 3117, 18644, 17728, 504,
 6275, 6719, 1202, 13]

Number of tokens: 9
```

**Observation**

The sentence contains five words and a full stop but is represented using nine tokens. This demonstrates that tokens do not necessarily correspond to complete words.

Token IDs identify entries in the tokenizer vocabulary and do not directly represent semantic meaning.

### 6.3 Whitespace, Capitalisation and Multilingual Tokenisation

Additional experiments were conducted to investigate how text formatting and language affect tokenisation.

| Input | Generated tokens | Token count |
|---|---|---:|
| `Norway` | Nor, way | 2 |
| ` Norway` | ĠNorway | 1 |
| `norway` | nor, way | 2 |
| `NORWAY` | N, OR, WAY | 3 |
| `hydropower` | hy, drop, ower | 3 |
| `Hydropower` | Hy, drop, ower | 3 |
| `electricity` | electric, ity | 2 |
| `vannkraft` | v, ann, k, raft | 4 |

**Key observations**

- Preceding whitespace can change token boundaries and token counts.
- Capitalisation affects token representation.
- Subword tokens are reused across different words.
- Equivalent energy terminology in Norwegian and English can require different numbers of tokens.

These observations are relevant to multilingual document processing and context window management.

A larger multilingual evaluation is required before drawing general conclusions about tokenisation efficiency.

### 6.4 Encoding and Decoding

An encoding and decoding experiment was performed to determine whether the original text could be reconstructed from its token IDs.

```python
token_ids = tokenizer.encode(text)
decoded_text = tokenizer.decode(token_ids)

print(text == decoded_text)
```

**Result**

```text
True
```

The original sentence was successfully reconstructed for this example.

### 6.5 Baseline LLM Evaluation

A reusable text generation function was implemented to investigate the model's behaviour without external knowledge.

```python
def ask_llm(question):

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    output = generator(
        messages,
        max_new_tokens=200,
        do_sample=False
    )

    return output[0]["generated_text"][-1]["content"]
```

Five energy-related questions were used for preliminary manual evaluation.

| Question | Observed behaviour |
|---|---|
| What is hydropower? | Partially correct explanation with technical inaccuracies |
| What are the five electricity price areas in Norway? | Fabricated price-area categories |
| Why does electricity demand increase during winter? | Partially correct with unsupported generalisations |
| Exact electricity consumption in NO1 on 1 December 2026 | Acknowledged missing data but misunderstood NO1 |
| Capacity of the fictional Nordvik 9000 power plant | Refused to answer without fabricating a capacity |

The experiment demonstrates that a pretrained language model can produce fluent responses while still containing inaccurate or unsupported information.

### 6.6 Context Augmentation Experiment

The model failed to identify the five Norwegian electricity price areas during baseline evaluation.

Its original response contained fabricated categories such as Low-Price Area and High-Price Area.

To investigate the effect of external knowledge, the same question was repeated with relevant context and grounding instructions.

```python
context = """
Norway is divided into five electricity price areas:

NO1: Eastern Norway
NO2: Southern Norway
NO3: Central Norway
NO4: Northern Norway
NO5: Western Norway
"""

question = "What are the five electricity price areas in Norway?"

prompt = f"""
Answer the question using only the provided context.

If the information is not available in the context,
say that you do not have enough information.

Context:
{context}

Question:
{question}
"""

answer = ask_llm(prompt)
```

**Generated response**

```text
1. NO1 - Eastern Norway
2. NO2 - Southern Norway
3. NO3 - Central Norway
4. NO4 - Northern Norway
5. NO5 - Western Norway
```

**Experimental comparison**

| Condition | Correct price areas identified |
|---|---:|
| Without external context | 0/5 |
| With external context and grounding instructions | 5/5 |

The model successfully identified all five price areas after relevant information was supplied. No model parameters were updated.

This experiment demonstrates context augmentation and generation, two components of RAG. Automatic retrieval has not yet been implemented.

### 6.7 Insufficient Context and Abstention

A further experiment investigated whether the model could recognise when the supplied context did not contain enough information.

**Question**

What was the average electricity price in NO1 in December 2025?

The supplied context contained price-area names but no historical electricity price data.

**Observed response**

The model generated an approximate value of $1.67 per kilowatt-hour despite the absence of supporting information.

It also confused average and median values and incorrectly described five electricity price areas within NO1.

**Evaluation**

| Evaluation criterion | Result |
|---|---|
| Sufficient supporting context | No |
| Faithfulness to context | Failed |
| Appropriate abstention | Failed |
| Independent numerical verification | Not performed |

The generated electricity price is an unsupported model output and must not be interpreted as verified market data.

This experiment highlights the need for evidence validation and reliable abstention mechanisms in RAG applications.

### 6.8 Summary of Experimental Results

| Experiment | Result |
|---|---|
| Basic tokenisation | 9 tokens |
| Encoding and decoding | Exact reconstruction |
| Price areas without context | 0/5 correct |
| Price areas with context | 5/5 correct |
| Insufficient context | Failed abstention |

### 6.9 Limitations

The experiments were conducted using a single small pretrained language model and a limited number of manually selected questions.

Both external context and prompt instructions were changed during the context augmentation experiment. Therefore, their individual effects cannot be isolated.

Some generated responses may have been truncated by the output token limit.

These preliminary findings should not be interpreted as general estimates of model accuracy or the effectiveness of all RAG systems.

### 6.10 Conclusion

The initial experiments demonstrate that context augmentation can improve domain-specific answers without retraining a language model.

However, providing external information does not guarantee reliable responses when evidence is incomplete.

The next phase will investigate automatic retrieval using text embeddings, vector mathematics and semantic similarity.

## 7. Planned Data Sources

| Organisation | Data and information |
|---|---|
| [NVE](https://www.nve.no/) | Norwegian energy reports and market information |
| [Statnett](https://www.statnett.no/) | Electricity grid and power system information |
| [Elhub](https://elhub.no/) | Electricity consumption and production |
| [Statistics Norway](https://www.ssb.no/) | Energy statistics |
| [MET Norway](https://api.met.no/) | Meteorological data |
| [Norwegian Government](https://www.regjeringen.no/) | Energy policies and strategies |

Data availability, licensing and access conditions will be evaluated before integration.

## 8. Project Roadmap

| Phase | Topic | Status |
|---|---|---|
| 01 | LLM and RAG fundamentals | Completed |
| 02 | Embeddings and vector mathematics | Next |
| 03 | Semantic search | Planned |
| 04 | Document processing and chunking | Planned |
| 05 | Building RAG from scratch | Planned |
| 06 | Vector databases | Planned |
| 07 | Advanced RAG | Planned |
| 08 | RAG evaluation and hallucination detection | Planned |
| 09 | Energy APIs and SQL | Planned |
| 10 | AI agents and tool integration | Planned |
| 11 | Application development | Planned |
| 12 | Cloud deployment and LLMOps | Planned |

## 9. Repository Structure

```text
NordicEnergy-AI/
│
├── notebooks/
│   └── 01_llm_fundamentals.ipynb
│
├── README.md
├── LICENSE
└── .gitignore
```

Additional directories for documentation, data processing, source code, evaluation and automated testing will be introduced as the project develops.

## 10. Getting Started

Open the implementation notebook using Google Colab or Jupyter Notebook.

Install the required libraries:

```bash
pip install transformers torch
```

Run the notebook cells sequentially to reproduce the initial experiments.

The model and tokenizer are downloaded from Hugging Face. Internet access is required for the initial download.

Exact dependency versions have not yet been pinned, so future library changes may affect reproducibility.

## 11. Author

**Nandani Rouniyar**

MSc Data Science

Oslo Metropolitan University (OsloMet), Norway

Expected graduation: 2028

Research and technical interests include applied machine learning, natural language processing, Large Language Models, Retrieval Augmented Generation and energy analytics.

## 12. License

The project's original code is available under the MIT License. Third-party models, datasets and documents remain subject to their respective licensing conditions.

---

**Project status:** Under active development.

This repository documents the progressive development, implementation and experimental evaluation of an energy-focused AI system.
