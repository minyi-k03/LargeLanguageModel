# Large Language Model 실습 · 파인튜닝 아카이브

> LLM을 **API로 호출하는 단계에서 끝내지 않고**, 오픈소스 모델을 직접 띄우고(4-bit 양자화) · 파인튜닝하고(LoRA · Prompt/Prefix/P-Tuning) · 벤치마크로 성능을 재고 · RAG 파이프라인을 만든 실습 기록입니다.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers%20·%20PEFT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI%20API-412991?style=flat-square&logo=openai&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat-square&logo=ollama&logoColor=white)
![Colab](https://img.shields.io/badge/Colab%20T4-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

## 한눈에 보기

| 영역 | 실습 수 | 대표 키워드 |
|---|:---:|---|
| [LangChain](./LangChain) | 19 | RAG · Self-Query · Multi-Vector · Text-to-SQL · LCEL 마이그레이션 |
| [Llama 모델](./Llama-Model%28PBL%29) | 9 | Llama 2 / 3 / 3.1 / 3.2(Vision) · 4-bit 양자화 · Unsloth · 벤치마크 |
| [OpenAI API](./OpenAI-Model%28PBL%29) | 12 | Function Calling · Responses API · File Search · Guardrails · Fine-Tuning |
| [PEFT](./PEFT%28PBL%29) | 4 | LoRA · Prompt Tuning · Prefix Tuning · P-Tuning |

```mermaid
flowchart LR
    A[모델 로드<br/>4-bit 양자화] --> B[프롬프트 설계<br/>Few-shot · Chat Template]
    B --> C[파인튜닝<br/>LoRA · Prompt/Prefix/P-Tuning]
    B --> D[RAG<br/>LangChain · Chroma]
    C --> E[평가<br/>KorQuAD · HellaSwag · ChartQA · MGSM]
    D --> E
```

## 주요 결과

| 실습 | 무엇을 했나 | 결과 |
|---|---|---|
| [특허 분류 Prompt-Tuning](./Llama-Model%28PBL%29/Llama-3.1/Patent_Categories_Classification_Prompt-Tuning) | Llama-3.1-8B 오분류를 카테고리별로 분석하고, 제약·정의를 넣은 프롬프트로 재설계 (가중치 업데이트 없음) | 정확도 **42.68% → 70.09%** |
| [Llama-3.1 T4 구동](./Llama-Model%28PBL%29/Llama-3.1) | A100 기준 실습을 무료 Colab T4로 옮기며 NF4 4-bit 양자화 적용 | VRAM **약 16GB → 5.5GB** |
| [ChartQA (Vision 11B)](./Llama-Model%28PBL%29/Llama-3.2/Vision_ChartQA_Test) | Llama-3.2-11B-Vision을 4-bit로 T4에서 구동, 영어·한국어 질문 비교 | 영어 **80%** · 한국어 **50%** (10문항) |
| [Korean HellaSwag](./Llama-Model%28PBL%29/Llama-3.2/Hellaswag_test) | SLM 3종과 GPT-4o-mini 제로샷 비교 | GPT-4o-mini 9/10 · Llama-3.1-8B 7/10 · Gemma-2-2B 6/10 |
| [Prompt Tuning](./PEFT%28PBL%29/Prompt_Tuning) | bloomz-560m을 가상 토큰만 학습해 분류기로 사용 | 학습 파라미터 **0.0014%** |

> 표본이 10문항인 실습은 경향 확인용입니다.

## 실습 목차

<details open>
<summary><b>🦙 Llama 모델 (9)</b> — 오픈소스 모델 로드 · 양자화 · 파인튜닝 · 벤치마크</summary>

| 모델 | 실습 | 핵심 |
|---|---|---|
| Llama-2 7B | [KorQuAD 파인튜닝](./Llama-Model%28PBL%29/Llama-2) | AutoTrain Advanced CLI, INT4 PEFT |
| Llama-3 8B | [QuickStart](./Llama-Model%28PBL%29/Llama-3/QuickStart) · [KorQuAD 파인튜닝](./Llama-Model%28PBL%29/Llama-3/KorQuad_Fine-Tuning) | Chat Template, Unsloth + LoRA SFT |
| Llama-3.1 8B | [특허 분류](./Llama-Model%28PBL%29/Llama-3.1/Patent_Categories_Classification) · [Prompt-Tuning](./Llama-Model%28PBL%29/Llama-3.1/Patent_Categories_Classification_Prompt-Tuning) · [다국어 MGSM](./Llama-Model%28PBL%29/Llama-3.1/%EB%8B%A4%EA%B5%AD%EC%96%B4%20%ED%85%8C%EC%8A%A4%ED%8A%B8) | AI Hub 특허 데이터, 12개 언어 수학 추론 |
| Llama-3.2 | [HellaSwag](./Llama-Model%28PBL%29/Llama-3.2/Hellaswag_test) · [Vision VQA](./Llama-Model%28PBL%29/Llama-3.2/Vision_VQA_Test) · [Vision ChartQA](./Llama-Model%28PBL%29/Llama-3.2/Vision_ChartQA_Test) | SLM 비교, 멀티모달 11B 4-bit |

</details>

<details>
<summary><b>🧩 PEFT (4)</b> — 적은 파라미터로 미세조정</summary>

| 기법 | 실습 | 모델 · 태스크 |
|---|---|---|
| LoRA | [Token Classification](./PEFT%28PBL%29/Token_Classification) | RoBERTa · BioNER |
| Prompt Tuning | [Prompt_Tuning](./PEFT%28PBL%29/Prompt_Tuning) | bloomz-560m · 트윗 불만 분류 |
| Prefix Tuning | [Prefix_Tuning](./PEFT%28PBL%29/Prefix_Tuning) | T5-large · 금융 뉴스 감성 |
| P-Tuning | [P_Tuning](./PEFT%28PBL%29/P_Tuning) | RoBERTa-large · 문장 유사도 |

</details>

<details>
<summary><b>🔗 LangChain (19)</b> — RAG와 질의 분석</summary>

| 분류 | 실습 |
|---|---|
| 문서 처리 | [Document Loader](./LangChain/Document_Loader) · [Document Transformer](./LangChain/Document_Transformer) · [Embedding](./LangChain/Embedding) · [ChromaDB CRUD](./LangChain/ChromaDB_CRUD) |
| RAG | [기본 RAG](./LangChain/LangChain_RAG) · [Semi-Structured RAG](./LangChain/Semi-Structed-RAG) · [Multi-Vector Retriever](./LangChain/Multi_Vector_Retriever) · [Multiple Retrievers](./LangChain/Multiple_Retriever) · [Self-Query Retriever](./LangChain/Self_Query_Retriever) |
| 질의 분석 | [Query Analysis](./LangChain/Query_Analysis) · [Query Structuring](./LangChain/Query_Analysis_Structuring) |
| SQL | [Text-to-SQL](./LangChain/Text-to-SQL) · [SQL Query Validation](./LangChain/Query_Validation) |
| 응용 | [상품 추천](./LangChain/Product_Recommended) · [특허 분석](./LangChain/Patent_Analysis) · [판례 요약](./LangChain/Legal_Summary) · [텍스트 요약](./LangChain/Text_Summarization) · [개체 추출](./LangChain/Entity_Extraction) · [Few-shot 프롬프트](./LangChain/LangChain_Fewshot_Prompt) · [챗봇 (v0.2 LCEL 마이그레이션)](./LangChain/ChatBot) |

</details>

<details>
<summary><b>🤖 OpenAI API (12)</b> — API 기능과 안전장치</summary>

| 분류 | 실습 |
|---|---|
| 생성 · 제어 | [Text Generation](./OpenAI-Model%28PBL%29/Text_Generation) · [Prompt Generation](./OpenAI-Model%28PBL%29/Prompt-Generation) · [GPT-5 QuickStart](./OpenAI-Model%28PBL%29/GPT5-QuickStart) |
| 도구 · 검색 | [Function Calling](./OpenAI-Model%28PBL%29/Function_Calling) · [Responses API 웹 검색](./OpenAI-Model%28PBL%29/ResponseAPI) · [File Search (RAG)](./OpenAI-Model%28PBL%29/File_Search) · [ChatPDF](./OpenAI-Model%28PBL%29/ChatPDF) |
| 멀티모달 | [Vision API](./OpenAI-Model%28PBL%29/Vision-API) |
| 안전 | [Moderation API](./OpenAI-Model%28PBL%29/ModerationAPI) · [Guardrails (asyncio 병렬 검사)](./OpenAI-Model%28PBL%29/GuardRails) |
| 학습 · 평가 | [GPT-3.5 Fine-Tuning](./OpenAI-Model%28PBL%29/Fine-Tuning) · [gpt-oss-20b GPQA 추론 테스트 (Ollama)](./OpenAI-Model%28PBL%29/ReasoningTest) |

</details>

## 기술 스택

| 분야 | 사용 기술 |
|---|---|
| 모델 | Llama 2 / 3 / 3.1 / 3.2-Vision, Gemma-2, RoBERTa, T5, bloomz, GPT-4o-mini, GPT-3.5-Turbo, gpt-oss-20b |
| 학습 · 경량화 | Hugging Face Transformers · PEFT · TRL, Unsloth, AutoTrain Advanced, bitsandbytes (4-bit NF4) |
| RAG · 에이전트 | LangChain (Classic · LCEL), Chroma DB, OpenAI Embeddings, ko-sroberta |
| 서빙 · 환경 | OpenAI API, Ollama, Google Colab (T4) |

## 작업 방식

- 각 폴더에는 **노트북 + README**(목적 · 핵심 코드 · 트러블슈팅)가 함께 있습니다.
- 강의 실습 코드(A100 기준)를 **무료 Colab T4에서 돌도록 직접 옮기고 디버깅**했습니다. 메모리 부족은 4-bit 양자화로, 라이브러리 버전 문제는 LangChain v0.2 LCEL 마이그레이션 등으로 해결했습니다.
- 디버깅 보조 도구로 Gemini를 사용했습니다.
