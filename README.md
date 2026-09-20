# Korean Grammar Coach — Edge LLM Bilingual Grammar Correction System

[![Gemma 2B](https://img.shields.io/badge/Model-google%2Fgemma--2b--it-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://huggingface.co/google/gemma-2b-it)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Google Impact Challenge](https://img.shields.io/badge/Kaggle-Google%20Impact%20Challenge-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

Repository: [https://github.com/DEEPAK21072005/Korean-Grammar-Coach-Gemma-2B-CLI-Tool](https://github.com/DEEPAK21072005/Korean-Grammar-Coach-Gemma-2B-CLI-Tool)

---

## 1. Executive Overview & Problem Statement

Language learners acquiring Korean encounter severe morphological complexity:
1. **Particle Inversion & Dropping**: Misapplication of subjective, topic, and objective particles (e.g., 은/는 vs. 이/가, 을/를) substantially alters clause semantics.
2. **Honorific & Speech Level Registers**: Subtle shifts between informal (*banmal*), polite (*haeyoche*), and formal (*hasipsioche*) verb conjugation schemes.
3. **Lack of Offline Pedagogical Feedback**: Cloud-based language models introduce privacy concerns and require active internet connectivity, restricting study in low-connectivity contexts.

**Korean Grammar Coach** is an offline, edge-capable Command-Line Interface (CLI) tool powered by Google's instruction-tuned **Gemma 2B (`google/gemma-2b-it`)** language model. Developed as a submission for the **Google Impact Challenge on Kaggle**, the system ingests user-submitted Korean sentences, detects morphological and syntactic anomalies, outputs corrected canonical forms, and provides detailed bilingual (Korean and English) pedagogical explanations directly within the local terminal.

---

## 2. System Architecture & LLM Inference Pipeline

```mermaid
graph TD
    subgraph "1. Command-Line Ingress & Argument Parsing"
        CLIInput[User CLI Prompt: Sentence + Language Flag]
        ArgParser[CLI Argument & Mode Validator: KO | EN | Bilingual]
    end

    subgraph "2. Prompt Engineering & Conditioning"
        TemplateEngine[Few-Shot Prompt Template Engine]
        SystemPrompt[Grammar Specialist System Persona]
        ContextBuilder[Instruction & Example Formatter]
    end

    subgraph "3. Local LLM Inference Engine"
        Tokenizer[Gemma Tokenizer: SentencePiece]
        GemmaEngine[Gemma 2B Instruction-Tuned Weights]
        Quantization[4-Bit / 8-Bit BitsAndBytes Quantization Layer]
        Sampler[Greedy / Low-Temperature Sampler: T=0.2]
    end

    subgraph "4. Output Formatting & Terminal Presentation"
        ResponseParser[Structured Section Parser: Correction + Explanation]
        TerminalRenderer[Rich / ANSI Colored Terminal Formatter]
    end

    CLIInput --> ArgParser
    ArgParser --> TemplateEngine
    TemplateEngine --> SystemPrompt
    TemplateEngine --> ContextBuilder
    ContextBuilder --> Tokenizer
    Tokenizer --> GemmaEngine
    GemmaEngine --> Quantization
    Quantization --> Sampler
    Sampler --> ResponseParser
    ResponseParser --> TerminalRenderer
```

### Prompt Engineering Architecture
To enforce deterministic output formats across small parameter counts (2 Billion parameters), the system employs a structured few-shot prompt harness:
```text
<start_of_turn>user
You are an expert Korean language instructor. Analyze the following Korean sentence:
Sentence: "{user_sentence}"

Output your response strictly in the following format:
[Original]: <Input sentence>
[Corrected]: <Grammatically correct sentence>
[Grammar Point]: <Rule violated: e.g., Subject vs. Topic particle, Honorific ending>
[Explanation (English)]: <Clear pedagogical breakdown in English>
[Explanation (Korean)]: <Explanation in accessible Korean>
<end_of_turn>
<start_of_turn>model
```

---

## 3. Core Capabilities & Technical Specifications

### 3.1. Grammatical Error Coverage
- **Particle Selection**: Disambiguation between topic (`은/는`), subject (`이/가`), and object (`을/를`) markers based on discourse focus.
- **Tense & Aspect Conjugation**: Past, present, future, and continuous auxiliary verb structures (`-고 있다`, `-았/었-`).
- **Speech Register Alignment**: Normalizing mismatched politeness levels across complex compound sentences.

### 3.2. Hardware & Quantization Profile
- **Model Footprint**: 4-bit quantized execution via `bitsandbytes` reduces VRAM / RAM requirements to $< 2.5\text{ GB}$, enabling smooth inference on standard consumer laptops without dedicated enterprise GPUs.
- **Inference Latency**: Average response time of $1.5\text{s}$ to $3.0\text{s}$ per sentence on consumer CPU/GPU hardware.

---

## 4. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Model** | Google Gemma 2B (`gemma-2b-it`) | Compact, high-capability instruction-tuned generative LLM |
| **ML Framework** | PyTorch 2.0+ & Transformers | Tensor operations and model loading pipeline |
| **Quantization** | BitsAndBytes | 4-bit and 8-bit weight compression for low-resource execution |
| **CLI Runtime** | Python 3.10+ & Rich | Terminal formatting and argument orchestration |

---

## 5. Local Setup & Execution Guide

### Prerequisites
- Python `3.10` or higher
- Hugging Face account with access to Google Gemma weights

### Installation

```bash
# Clone the repository
git clone https://github.com/DEEPAK21072005/Korean-Grammar-Coach-Gemma-2B-CLI-Tool.git
cd Korean-Grammar-Coach-Gemma-2B-CLI-Tool

# Set up virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Log in to Hugging Face
huggingface-cli login
```

### CLI Usage Examples

```bash
# Analyze a sentence with default bilingual output
python main.py --sentence "저는 사과를 먹었어요 하지만 그는 밥을 먹다."

# Request English-only pedagogical explanation
python main.py --sentence "어제 친구를 만나요." --lang en

# Request Korean-only explanation
python main.py --sentence "날씨가 좋습니다 그래서 산에 가요." --lang ko
```

---

## 6. License & Attribution

- **Author**: POLISETTI M N V SAI DEEPAK ([DEEPAK21072005](https://github.com/DEEPAK21072005))
- **Competition**: Google Impact Challenge via Kaggle
- **Base Model**: Google Gemma (governed by the [Gemma Terms of Use](https://ai.google.dev/gemma/terms))
- **License**: MIT License. See [LICENSE](LICENSE) for details.
