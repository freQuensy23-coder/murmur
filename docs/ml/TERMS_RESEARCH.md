# Murmur Dataset v3 — Hard-Terms ASR Research

Date: 2026-12-12.
Companion lexicon: `ml/roundtrip/probe/terms_v3.jsonl` (186 terms; 174 Latin hard terms active in `ml/data/synth/terms.py:hard_terms()`, 12 Cyrillic dev-slang terms).
Full mined artifacts: `/home/private/data/murmur-ml/mined_v3/` and S3 `s3://murmur-ml/v3/mined_v3/`.

## 1. Method

### 1.1 Lexicon construction and family-level splitting

We curated 189 raw terms (`lexicon_raw.json`) across 13 families covering frontier LLM releases, speech models, local/cloud inference runtimes, training/quantisation methods, AI accelerators, developer/cloud tools, and Russian ML slang, then deduplicated and normalised them into `ml/roundtrip/probe/terms_v3.jsonl` (186 entries) with written forms and Russian/English spoken renderings.

To prevent train/test memorisation across sibling versions (e.g., training on `Claude Sonnet 4.5` and testing on `Claude Sonnet 4.6`), `ml/data/synth/terms.py:family()` hashes each term by its product-line prefix (`HARD_SALT = "murmur-terms-v3c"`, target 70 / 12 / 18 %):

- Active Latin hard terms (`hard_terms()`): **174** across 5 categories (`model_names`: 90, `ai_ml_jargon`: 32, `hardware`: 19, `cloud_services`: 17, `ai_tools`: 16).
- Family-level split counts: **115 train** (83 families), **25 dev** (18 families), **34 test** (19 families). Every hard term has `well_known = False`: the cleanup model must never restore it unless supported by on-screen OCR context.

### 1.2 Probe sentences, TTS synthesis, and ASR matrix

From `terms_v3.jsonl` we generated **483** probe sentences (`probe_v3.jsonl`: **217 mixed**, **145 ru**, **121 en**) densely exercising all 186 terms across realistic dictation domains (`commit_pr`, `work_chat`, `notes`, `mail`, `messenger`, `search`).

Each probe sentence was synthesised on CPU (`--channels clean`, `--seed 31`) across three TTS engines:
- **Supertonic 3** (`supertonic3`, 10 voices `sid0`–`sid9`): `ru`, `mixed`, `en` (966 clips at 2 voices/sentence).
- **Piper** (`piper`, 11 English voices `en_US`/`en_GB` + 2 Russian voices `ru_RU-denis-medium`, `ru_RU-dmitri-medium`): 966 clips at 2 voices/sentence.
- **Kokoro-82M** (`kokoro1`, 28 `af_*`/`am_*`/`bf_*`/`bm_*` voices): `en` only (242 clips at 2 voices/sentence).

Total audio synthesised: **2,174** unique utterances.

We ran **10 real ONNX ASR models** from the Murmur hub (`ml/roundtrip/mine/hub_map.json`) with **0 runtime errors**, producing **14,492** raw round-trip rows:
- **Priority 8-model batch** (2 voices/sentence, `v3.jsonl`, 12,318 rows): `gigaam-v3-e2e-rnnt@onnx-int8` (1,448), `gigaam-v3-e2e-ctc@onnx-int8` (1,448), `t-one@onnx` (1,448), `parakeet-tdt-0.6b-v3@onnx-int8` (2,174), `parakeet-ultra-0.6b@onnx-int8` (2,174), `nemotron-3.5-asr-streaming-0.6b@onnx-int8-560ms` (2,174), `nemotron-speech-streaming-en-0.6b@onnx-int8-560ms` (726), `distil-large-v3.5@onnx-int8` (726).
- **Secondary 2-model batch** (1 voice/sentence reusing the same TTS audio, `v3_extra.jsonl`, 2,174 rows): `qwen3-asr-0.6b@onnx-int8` (1,087), `whisper-large-v3-turbo@onnx-int8` (1,087).
- **Omitted**: `whisper-small@onnx-int8` and `whisper-medium@onnx-int8` were intentionally skipped in this rebuild (CPU `whisper-medium` runs at ~0.17x realtime, >2 h wall time alone, and both already have calibrated profiles in `ml/roundtrip/samples/mined/full/profiles.json`).

### 1.3 Filtering and scoring

Rows were filtered deterministically by `ml.roundtrip.mine.clean_rows` (rules R1–R6):
- Input: **14,492** rows.
- Excluded: **5,068** `R1_piper_ru` (Piper Russian voices excluded from primary tables per `ROUNDTRIP.md`), **74** `R5_tts_fail` (clip-level TTS unintelligibility where best ASR WER >= 0.50), **4** `R4_loop` (repetition loop), **2** `R3_empty`.
- Kept for primary mining: **9,344** rows across **1,439** clips, covering **186 / 186 (100.0%)** of `terms_v3.jsonl` (3,094 term-mangling entries across 260 unique annotated spans).

Scoring (`ml.roundtrip.mine.mine_errors`):
- **WER**: conventional normalised WER (case, punctuation, and `ё` folded).
- **Style-aware WER**: additionally forgives digits-vs-words and faithful Latin↔Cyrillic transliteration so only genuine recognition errors are counted.
- **Term WER / Term exact**: style-aware WER and exact-string match rate over annotated hard-term spans.

## 2. Sources by Term Family

All 13 families from `/home/private/data/murmur-ml/research/families.json` and supplemental lookups in `extra_sources.json`:

| Family | Category | Terms | Reference URLs |
|---|---|---:|---|
| `anthropic` | `model_names` | 19 | https://platform.claude.com/docs/en/about-claude/models/overview ; https://claude.com/product/claude-code ; https://code.claude.com/docs/en/overview |
| `openai` | `model_names` | 12 | https://developers.openai.com/api/docs/models ; https://openai.com/index/introducing-gpt-6-sol-and-luna/ ; https://developers.openai.com/api/docs/models/all |
| `google` | `model_names` | 13 | https://aistudio.google.com/docs/models ; https://deepmind.google/models/gemma/gemma-4/ ; https://gemma.ai/models/gemma-4/ |
| `qwen` | `model_names` | 7 | https://try-qwen-ai.com/updates/latest-qwen-model/ ; https://try-qwen-ai.com/updates/release-history/ ; https://huggingface.co/collections/Qwen/qwen35 |
| `chinese_labs` | `model_names` | 13 | https://toloka.ai/blog/deepseek-and-chinese-ai-models-explained/ ; https://api-docs.deepseek.com/updates/ ; https://www.deepseek.com/en/news/deepseek-v4-1-flash/ |
| `mistral` | `model_names` | 9 | https://docs.mistral.ai/models ; https://mistral.ai/news/mistral-large-4/ ; https://mistral.ai/news/voxtral-3/ |
| `other_labs` | `model_names` | 12 | https://www.taskade.com/blog/xai-grok-history ; https://www.cnbc.com/2026/12/01/nvidia-nemotron-4-open-models.html ; https://llama.online/models/llama-history ; https://www.liquid.ai/models ; https://azure.microsoft.com/en-us/products/phi ; https://benchlm.ai/best/xai-models |
| `speech_models` | `model_names` | 8 | `docs/research/asr-catalog.json` (repo) ; https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 ; https://huggingface.co/mistralai/Voxtral-Small-24B-2507 |
| `runtimes` | `ai_tools` | 17 | https://niteagent.com/blog/vllm-vs-sglang-vs-tensorrt-llm-2026/ ; https://docs.pytorch.org/executorch/1.0/android-qualcomm.html ; https://contabo.com/blog/ollama-vs-lm-studio-which-local-llm-runtime-should-you-use-in-2026/ ; https://github.com/ggml-org/llama.cpp ; https://github.com/ai-dynamo/dynamo ; https://developer.nvidia.com/dynamo ; https://github.com/kvcache-ai/ktransformers ; https://ktransformers.net/en ; https://github.com/turboderp-org/exllamav3 |
| `training_quant` | `ai_ml_jargon` | 32 | https://arxiv.org/abs/2402.09353 ; https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/ ; https://build.nvidia.com/playbooks/nvfp4-quantization ; https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md ; https://kaitchup.substack.com/p/choosing-a-gguf-model-k-quants-i ; https://unsloth.ai/docs/get-started/fine-tuning-llms-guide ; https://kellerjordan.github.io/posts/muon/ ; https://github.com/linkedin/Liger-Kernel ; https://github.com/modelscope/ms-swift |
| `gpus_cloud` | `hardware` | 19 | https://www.nvidia.com/en-us/data-center/hgx/ ; https://vrlatech.com/nvidia-gpu-roadmap-2026-2030/ ; https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/ ; https://www.amd.com/en/products/accelerators/instinct/mi400.html ; https://www.apple.com/newsroom/2026/03/apple-introduces-macbook-pro-with-all-new-m5-pro-and-m5-max/ ; https://www.techpowerup.com/forums/threads/qualcomm-unveils-snapdragon-8-elite-gen-5-soc-with-impressive-performance-claims.341312/ ; https://docs.cloud.google.com/tpu/docs/tpu7x ; https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/ ; https://aws.amazon.com/ai/machine-learning/trainium/ ; https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip ; https://www.nvidia.com/en-us/products/workstations/dgx-spark/ ; https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/ ; https://nvidianews.nvidia.com/news/nvidia-unveils-rubin-cpx-a-new-class-of-gpu-designed-for-massive-context-inference |
| `dev_cloud_tools` | `cloud_services` | 24 | https://caprock.dev/guides/windsurf-alternatives/ ; https://csuite.so/blog/ai-coding-tool-landscape ; https://www.braintrust.dev/articles/best-ai-coding-tools-2026 ; https://crazyrouter.com/en/blog/ai-coding-assistants-comparison-2026 ; https://medium.com/@atharvachaugale22/ai-agent-frameworks-explained-langchain-vs-pydantic-ai-249f949631e9 |
| `ru_jargon` | `dev_slang_ru` | 16 | `ml/roundtrip/probe/terms.jsonl` (`dev_slang_ru`, `ai_ml_jargon_ru`; owner Telegram ML usage) |

## 3. GigaAM v3 e2e (`e2e_rnnt` and `e2e_ctc`) — Priority Russian ASR Analysis

Murmur ships `gigaam-v3-e2e-rnnt@onnx-int8` (`ai-sage/GigaAM-v3`) as the default Russian ASR, with `gigaam-v3-e2e-ctc@onnx-int8` as its CTC sibling. In dataset v3 (`ml/data/synth/channel.py:GIGAAM_SHARE`), **50% of GigaAM-eligible `ru` and `mixed` (`ru_terms`, excluding full-English `switch` clauses) transcripts** are drawn from these two profiles (**40% `e2e-rnnt`**, **10% `e2e-ctc`**).

Both models ran on all 1,448 `ru`+`mixed` clips (Supertonic 3 + Piper ru); after R1–R6 filtering, **715 primary rows** each (**290 `ru`**, **425 `mixed`**; 1,413 annotated term occurrences each, 10,545 reference words) were mined.

### 3.1 Output style comparison (RNNT vs CTC)

| Property | `gigaam-v3-e2e-rnnt@onnx-int8` (app default) | `gigaam-v3-e2e-ctc@onnx-int8` | Implication for cleanup LLM |
|---|---:|---:|---|
| Speed (CPU 2 threads/worker) | 8.09x realtime | 9.81x realtime | Both fast on-device |
| Overall WER / style-aware WER | 16.4% / 14.2% | 16.8% / 14.6% | Nearly identical overall WER |
| `ru` WER / style-aware WER / CER | 6.2% / 5.4% / 1.8% | 5.6% / 5.1% / 1.3% | Strong ordinary Russian (non-term WER 3.0% for both) |
| `mixed` WER / style-aware WER / CER | 23.0% / 19.9% / 10.8% | 23.9% / 20.7% / 10.5% | Mixed code-switched speech is the main failure mode |
| `mixed` term error / exact rate (n=837) | **73.8%** / **15.4%** | **71.5%** / **16.5%** | Over 70% of Latin tech terms in Russian speech are mangled |
| `ru` term error / exact rate (n=576) | 28.3% / 60.6% | 27.6% / 61.3% | Russian dev slang (`засабмитить`, `ресёрчить`) still mangled ~28% |
| Casing (`first_upper` / `proper_case_kept`) | `sentence` (100.0% / 97.0%) | `sentence` (100.0% / 95.3%) | Preserves capitalisation well; preserves `ё` 89.1% / 86.8% |
| Punctuation (`any` / `terminal_kept` / `question_kept` / `comma_ratio`) | **`full`** (100.0% / **99.7%** / **75.0%** / 87.2%) | **`partial`** (90.5% / **26.2%** / **22.7%** / 89.5%) | RNNT produces full punctuation (sometimes over-splitting with periods/colons/guillemets); CTC drops ~74% of sentence-final periods and ~77% of question marks |
| Digits (`kept_digits` / `spelled` / `digit error_rate`) | `digits` (92.9% / 7.1% / **37.3%**) | `digits` (95.4% / 4.6% / **43.3%**) | Normalises spoken numbers to digits, **but collapses version decimals** (`3.6 -> 36`, `4.7 -> 47`, `5.5 -> 5 5`, `4.5 -> 4 пять`) and drops `:00` (`15:00 -> 15`) |
| Latin script retention (`mixed`, n=1,143 words) | 74.7% Latin / 25.4% Cyrillic (error 68.9%) | 79.2% Latin / 20.8% Cyrillic (error 68.0%) | Emits broken Latin approximations (`CloudHiku`, `Defstrol 2`) ~3/4 of the time and Cyrillic phonetic approximations (`Лагер Кернел`, `педантик AI`, `Киоси Моро`) ~1/4 of the time; CTC occasionally mixes Latin+Cyrillic glyphs inside one token (`внуtри`, `ZИPU`) |

### 3.2 Real side-by-side sentences (GigaAM v3 e2e RNNT vs CTC)

1. **Decimal collapse + Cyrillic mishearing ("восемь" -> "осень") + punctuation divergence:**
   - **REF**: `Слушай, Gemini 3.8 Flash реально быстрее отвечает, переключил на него нашего бота поддержки.`
   - **RNNT**: `Слушай Джмини 3. Осень Флеш реально быстрее отвечает. Переключил на него нашего бота поддержки.`
   - **CTC**: `Слушай, Джемини 3. ОSm Flash реально быстрее отвечает. Переключил на него нашего бота поддержки` *(dropped final period)*
2. **Product-name homophone (`Sol -> Soul`, `Claude -> Cloud`) + CTC `&` substitution + mixed script:**
   - **REF**: `Сравни ответы GPT-6 Astra и Claude Opus 5 на этом промпте и выдели главные расхождения.`
   - **RNNT**: `Сравни ответы GPT6, Astra и Cloud Opus 5, на этом промпте и выдели главные расхождения.`
   - **CTC**: `Сравни ответы GPT6 Astra& Cloud Opus 5, на этом промпте и выдели главные расхождения`
3. **Homophone + mixed Cyrillic/Latin token in CTC:**
   - **REF**: `Слушай, Паша, а ты уже пробовал GPT-6 Sol внутри Antigravity? У меня он за вечер переписал весь модуль авторизации без единой ошибки.`
   - **RNNT**: `Слушай, Паша, а ты уже пробовал GPT Shess, Soul внутри антигравити? У меня он за вечер переписал весь модуль авторизации без единой ошибки.`
   - **CTC**: `Слушай, Паша, а ты уже пробовал GPT Shes Sol внуtри аntigravity? У меня он за вечер переписал весь модуль авторизации без единой ошибки`
4. **Hardware suffix loss + RNNT over-punctuation (`:` and `«...»`):**
   - **REF**: `На новых картах 141 ГБ памяти HBM3e, этого должно хватить для модели целиком.`
   - **RNNT**: `На новых картах 141 ГБяти HBM-3, этого должно хватить для моделей целиком.`
   - **CTC**: `На новых картах 141 ГБ памяти HBM3, этого должно хватить для модели целиком`
5. **Version & sub-name garbling (`GPT-6.1 Terra`):**
   - **REF**: `Вчера прогнал наш набор из 200 задач через GPT-6.1 Terra, сегодня разберу ошибки и отпишусь Лене к обеду.`
   - **RNNT**: `Вчера прогнал наш набор из 200 задач через GPT-6а. Сегодня разберу ошибки и отпишусь Лене к обеду.`
   - **CTC**: `Вчера прогнал наш набор из 200 задач через GPT-6. Ediotera. Сегодня разберу ошибки и отпишусь Лене к обеду`

### 3.3 Per-term error stats — `gigaam-v3-e2e-rnnt@onnx-int8`

Selected high-error terms (all observed at 100.0% error / 0.0% exact on primary `supertonic3` clips, n >= 6):

| Term | n | Errors | Observed RNNT manglings |
|---|---:|---:|---|
| `засабмитить` | 48 | 48 (100%) | `засобметить` (x15), `засобитить` (x12), `засобмитить` (x7), `засабметить` (x5) |
| `B300` | 8 | 8 (100%) | `B30` (x3), `B-3`, `B-30`, `B3` |
| `Gemini 3.8 Flash` | 8 | 8 (100%) | `Jamini 38 Flash` (x2), `Джимини 3. Осень — флащ` (x2), `Gemine 3, ochen Flash` |
| `Gemini CLI` | 8 | 8 (100%) | `Джеммини Силай` (x2), `Gamini Si`, `Jamini CL`, `Jamini CLI` |
| `Zhipu` | 8 | 8 (100%) | `Agip` (x2), `JIPU` (x2), `Chip`, `ZIP` |
| `L40S` | 8 | 8 (100%) | `Ausorues`, `L Fors`, `LC` |
| `Claude Haiku 4.5` | 6 | 6 (100%) | `Cloud Higoot 4 5`, `Cloud Hyk 4`, `CloudHiku 4`, `Cload` |
| `DGX Spark` | 6 | 6 (100%) | `DJ Spack`, `DJ Spark`, `Digage Spark`, `Diject Spark` |
| `DeepSeek V4.1 Flash` | 6 | 6 (100%) | `Deepsic V4 and Flash`, `Deeps Wich 4 иdum Flash`, `Deeepswitch Teration Flash` |
| `Devstral 2` | 6 | 6 (100%) | `Defstrol 2`, `Defstrold 2`, `Depstrol2`, `Defstral View` |
| `Grok 4.7` | 6 | 6 (100%) | `Gro 47` (x2), `грок Чтри. Сим`, `грокчичи. Семья` |
| `HBM3e` | 6 | 6 (100%) | `HBM` (x2), `HBM-3`, `HBM-tre` |
| `IQ2_XXS` | 6 | 6 (100%) | `IQ2S`, `IQ2X`, `IQS`, `2x` |
| `LFM2.5-1.2B` | 6 | 6 (100%) | `LFM,5BB`, `LFM. 52B`, `FM` |
| `MLC LLM` | 6 | 6 (100%) | `MLCLM` (x4), `MLC LM` (x2) |
| `MiMo V2.6 Pro` | 6 | 6 (100%) | `Mimo V 6 Pro`, `Mimo V6 про`, `Mimo V6O`, `Mimo Vidvays. Шесть про` |
| `Mistral Large 4` | 6 | 6 (100%) | `Mistroll Lage 4`, `Mistrollarge 4`, `Misterge 4` |
| `Muon` | 6 | 6 (100%) | `Моон` (x2), `Moon`, `Мон` |
| `NVFP4` | 6 | 6 (100%) | `MVFP4` (x2), `MVFP-4`, `NV4`, `MV` |
| `Pydantic AI` | 6 | 6 (100%) | `Pedantic AI` (x4), `педантик AI` |
| `Q8_0` | 6 | 6 (100%) | `Kiosia`, `Киоси Моро`, `Куосино`, `Кюошин` |
| `Qualcomm AI Engine Direct` | 6 | 6 (100%) | `Qualcom AI AngenDirect` (x2), `Qualcom AI Angen Direct`, `Qualcom AA Angene Direct` |

### 3.4 Per-term error stats — `gigaam-v3-e2e-ctc@onnx-int8`

Selected high-error terms (all observed at 100.0% error / 0.0% exact on primary `supertonic3` clips, n >= 6):

| Term | n | Errors | Observed CTC manglings |
|---|---:|---:|---|
| `Gemini 3.8 Flash` | 8 | 8 (100%) | `Jemini 38 Flash`, `Jamini 3 8 Flash`, `Jemini 3. В общем, flash`, `Gмиini ри. Осенью флаш` |
| `L40S` | 8 | 8 (100%) | `LSRS`, `Lcrcess`, `SortS`, `usorues` |
| `Zhipu` | 8 | 8 (100%) | `ZIPU`, `ZИPU`, `chpU`, `ЖИП` |
| `Claude Haiku 4.5` | 6 | 6 (100%) | `Clodhyc 45`, `CloudHic 45i`, `CloudHicoot 4 5`, `CloуdHyco` |
| `Core ML` | 6 | 6 (100%) | `CoRML`, `Cor MN`, `CrML`, `корM` |
| `DGX Spark` | 6 | 6 (100%) | `DGX Spak`, `Dejets Spark`, `DgXpak`, `DigXpark` |
| `DeepSeek V4.1 Flash` | 6 | 6 (100%) | `DeepSQW4 Flash`, `DeepSQu4 Aden Flash`, `Deeps QuitchTerratun Flash` |
| `Devstral 2` | 6 | 6 (100%) | `Defstrol 2`, `Defstral Dwie`, `2B Steftrl2`, `2Bs Defstrol2` |
| `GPT-5.6 Sol` | 6 | 6 (100%) | `GPT-5. Шеть сол`, `GPT-5: ше сол`, `GPT-6, сол`, `GPT, T есть сол` |
| `GPT-6 Cyber` | 6 | 6 (100%) | `GPT6 Ciber` (x3), `GPT Shixtsiber`, `GPT6hstsiber` |
| `HBM3e` | 6 | 6 (100%) | `HBM3` (x2), `HBMT`, `хасбиометрии`, `хачбмри` |
| `IQ2_XXS` | 6 | 6 (100%) | `IQ`, `IQ2SXS`, `IQ2WXS`, `IQVXS` |
| `LFM2.5-1.2B` | 6 | 6 (100%) | `LFM2` (x2), `LFM2. 5P2B`, `LFM2: 5N2B` |
| `Liquid AI` | 6 | 6 (100%) | `Liqued AI` (x2), `Lik Id AI`, `Liket AA`, `LiquedA` |
| `MI355X` / `MI455X` | 6 / 6 | 6 / 6 | `355`, `3CP5x`, `Mtрисe PDC Pax` / `MI 4Ppaxs`, `MIPT5P`, `Mi4PP` |
| `MiMo V2.6 Pro` | 6 | 6 (100%) | `MimoWi 26 Pro`, `мимо Vид26Pro`, `мимо виидвейс. Шесть Про` |
| `Mistral Large 4` | 6 | 6 (100%) | `Mistro Large4`, `Mistrol Lage 4`, `Mistrolarge 4`, `Mtr. Larg 4` |
| `Muon` | 6 | 6 (100%) | `Mon` (x2), `Mone`, `Moon` |
| `NVIDIA Dynamo` | 6 | 6 (100%) | `Envidiadinemo`, `MVD Dinamo`, `NVdоDйнамоo`, `Nвидеоdйнамо` |
| `Pydantic AI` | 6 | 6 (100%) | `Pedantic AI` (x2), `Pedantik AI`, `Pedentic AI`, `пeдантик AI` |
| `Q8_0` | 6 | 6 (100%) | `Киоси Мору`, `Кэйсменого`, `Кюошиннуру` |
| `Qwen3.8 Max` | 6 | 6 (100%) | `Quen 3. Oaisimi Max`, `Quent Ire, ohoy Max`, `Quent Riosh Max` |

## 4. Per-ASR Comparison Table (All 10 Measured Models)

Primary filtered rows (`9,344` total across `1,439` clips; 0 runtime errors). Speed is measured per worker with 2 CPU threads (`--workers 6 --threads 2`).

| ASR model | Voices/sent | Langs | Primary rows | WER | Style-aware WER | CER | Term WER | Non-term WER | Term exact | Casing | Punct | Numbers | Latin terms | Speed (x RT) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|
| `gigaam-v3-e2e-rnnt@onnx-int8` | 2 | ru, mixed | 715 | 16.4% | 14.2% | 7.1% | 62.1% | 3.0% | 33.8% | sentence | full | digits | latin | 8.09 |
| `gigaam-v3-e2e-ctc@onnx-int8` | 2 | ru, mixed | 715 | 16.8% | 14.6% | 6.7% | 64.3% | 3.0% | 34.8% | sentence | partial | digits | latin | 9.81 |
| `t-one@onnx` | 2 | ru, mixed | 715 | 26.0% | 18.5% | 17.5% | 76.1% | 5.1% | 23.0% | lowercase | none | words | cyrillic | 4.37 |
| `parakeet-ultra-0.6b@onnx-int8` | 2 | ru, en, mixed | 1,439 | 14.5% | 10.1% | 4.7% | 39.0% | 2.5% | 34.6% | sentence | full | digits | latin | 6.39 |
| `parakeet-tdt-0.6b-v3@onnx-int8` | 2 | ru, en, mixed | 1,438 | 18.3% | 12.4% | 7.6% | 45.9% | 3.5% | 32.5% | sentence | full | digits | latin | 5.99 |
| `nemotron-3.5-asr-streaming-0.6b@onnx-int8-560ms` | 2 | ru, en, mixed | 1,436 | 28.9% | 18.4% | 16.7% | 62.0% | 6.8% | 20.0% | sentence | partial | words | latin | 1.60 |
| `nemotron-speech-streaming-en-0.6b@onnx-int8-560ms` | 2 | en | 722 | 33.0% | 18.7% | 20.5% | 58.4% | 7.1% | 11.0% | sentence | partial | words | latin | 1.90 |
| `distil-large-v3.5@onnx-int8` | 2 | en | 724 | 13.3% | 8.5% | 3.5% | 30.4% | 2.1% | 32.5% | sentence | full | digits | latin | 0.63 |
| `whisper-large-v3-turbo@onnx-int8` | 1 | ru, en, mixed | 720 | 13.3% | 9.3% | 4.3% | 34.8% | 2.6% | 41.6% | sentence | full | digits | latin | 0.58 |
| `qwen3-asr-0.6b@onnx-int8` | 1 | ru, en, mixed | 720 | 32.2% | 20.8% | 17.5% | 70.3% | 7.6% | 20.6% | sentence | full | words | latin | 0.94 |

Key observations across the fleet:
- Every model handles ordinary words well (`non-term WER` 2.1%–7.6%), **yet mangles current AI/ML hard terms heavily** (`term WER` 30.4%–76.1%, `term exact` 11.0%–41.6%).
- Even the strongest multilingual model (`whisper-large-v3-turbo`) only gets 41.6% of v3 hard terms exact; `parakeet-ultra` achieves 34.6% at 11x the speed (6.39x RT vs 0.58x RT).
- Streaming models (`nemotron-3.5`, `nemotron-speech-streaming-en`) and `t-one` spell out numbers (`four point five`, `три`) and struggle with versioned names (`LFM2.5-24B-A2B`, `Qwen3.8 27B`).
- Hallucination tails are near zero across all 10 models on clean audio (0.0% except `parakeet-tdt-0.6b-v3` at 0.1%).

## 5. Top 30 Most-Garbled Terms Across All 10 Measured ASR Models

Ranked by aggregated error rate across all 10 ASR models (minimum `n >= 20` primary occurrences in `mined_v3/term_manglings.jsonl`), showing real observed manglings and the primary ASR model(s) that produced each mangling:

| # | Term | Category | n | Error rate | Exact | Real observed manglings & producing ASR(s) |
|---:|---|---|---:|---:|---:|---|
| 1 | `Qwen3.8 27B` | `model_names` | 86 | 100.0% | 0.0% | `eight twenty seven B` (`nemotron-3.5`, `nemotron-en` x14); `QN 3.827B` (`distil-large-v3.5`, `parakeet-ultra` x6); `Quen 3.827B` (`distil-large-v3.5`, `parakeet-tdt` x6); `when 3.827B` (`distil-large-v3.5`, `parakeet-tdt` x4) |
| 2 | `Qwen3.5 27B` | `model_names` | 64 | 100.0% | 0.0% | `QN 3.527B` (`distil-large-v3.5`, `parakeet-ultra` x6); `Q when three point five twenty seven B` (`nemotron-3.5`, `nemotron-en` x5); `Quen 3.527` (`parakeet-tdt`, `parakeet-ultra` x3) |
| 3 | `Zhipu` | `model_names` | 56 | 100.0% | 0.0% | `щипу` (`nemotron-3.5`, `t-one` x4); `Shipu` (`parakeet-tdt`, `parakeet-ultra` x4); `ZIPU` (`gigaam-v3-e2e-ctc`, `nemotron-3.5` x3); `аджипа` (`gigaam-v3-e2e-ctc`, `t-one` x2) |
| 4 | `Qwen3.8-Omni-Flash` | `model_names` | 50 | 100.0% | 0.0% | `QN 3.8 Omni Flash` (`parakeet-tdt`, `parakeet-ultra` x5); `Quen 3.8 Omni Flash` (`distil-large-v3.5`, `parakeet-tdt` x3); `point eight on me flash` (`nemotron-en`, `parakeet-tdt` x3); `Quinn three point eight Omni Flash` (`nemotron-3.5`, `qwen3-asr` x2) |
| 5 | `IQ2_XXS` | `ai_ml_jargon` | 42 | 100.0% | 0.0% | `IQS` (`gigaam-v3-e2e-rnnt`, `nemotron-3.5` x2); `IQ2S XSS` (`parakeet-tdt`, `parakeet-ultra` x2); `IQWXS` (`parakeet-tdt`, `parakeet-ultra` x2); `IQ` (`gigaam-v3-e2e-ctc`) |
| 6 | `LFM2.5-230M` | `model_names` | 42 | 100.0% | 0.0% | `2strMM`, `523`, `52630CM` (`gigaam-v3-e2e-ctc`); `LFM 2.23`, `A23M` (`gigaam-v3-e2e-rnnt`) |
| 7 | `Muon` | `ai_ml_jargon` | 42 | 100.0% | 0.0% | `Мон` (`gigaam-v3-e2e-rnnt`, `nemotron-3.5` x4); `Муан` (`parakeet-tdt`, `nemotron-3.5` x4); `Mon` (`gigaam-v3-e2e-ctc` x2); `Moon` (`gigaam-v3-e2e-ctc`, `gigaam-v3-e2e-rnnt` x2) |
| 8 | `Qwen-Image 2.1` | `model_names` | 100 | 99.0% | 0.0% | `QN image 2.1` (`parakeet-ultra`, `parakeet-tdt` x12); `QN Image 2.1` (`distil-large-v3.5`, `parakeet-tdt` x6); `Q when image two point one` (`nemotron-3.5`, `nemotron-en` x6) |
| 9 | `Qwen3.8-Flash-Next` | `model_names` | 78 | 98.7% | 0.0% | `Quen 3.8 Flash Next` (`distil-large-v3.5`, `parakeet-tdt` x4); `QN three point eight flash next` (`nemotron-3.5`, `nemotron-en` x3); `point eight flash max` (`nemotron-en`, `nemotron-3.5` x3) |
| 10 | `Gemini 3.5 Flash-Lite` | `model_names` | 64 | 98.4% | 0.0% | `Gemini 3.5 flashlight` (`parakeet-ultra`, `whisper-large-v3-turbo` x11); `Gemini three point five flashlight` (`nemotron-en`, `nemotron-3.5` x10); `Jamini 3.5 flashlight` (`parakeet-tdt`, `parakeet-ultra` x4) |
| 11 | `Qwen3.8` | `model_names` | 64 | 98.4% | 0.0% | `eight` (`nemotron-3.5`, `nemotron-en` x9); `Quen 3.8` (`distil-large-v3.5`, `parakeet-tdt` x6); `QN 3.8` (`parakeet-ultra`, `parakeet-tdt` x6) |
| 12 | `L40S` | `hardware` | 55 | 98.2% | 1.8% | `L4S` (`parakeet-tdt`, `parakeet-ultra` x5); `LS` (`gigaam-v3-e2e-rnnt`, `parakeet-ultra` x2); `LSRS` (`gigaam-v3-e2e-ctc`) |
| 13 | `Ollama Modelfile` | `ai_tools` | 44 | 97.7% | 0.0% | `Olama model file` (`nemotron-en`, `nemotron-3.5` x16); `Olama Model file` (`parakeet-tdt`, `gigaam-v3-e2e-ctc` x4); `Alama model file` (`nemotron-3.5`, `parakeet-tdt` x4) |
| 14 | `Vercel AI Gateway` | `cloud_services` | 122 | 97.5% | 2.5% | `Versal AI Gateway` (`distil-large-v3.5`, `parakeet-tdt`, `whisper-large-v3-turbo` x51); `Versal AI gateway` (`nemotron-3.5`, `nemotron-en` x21); `Versel AI Gateway` (`nemotron-3.5`, `parakeet-tdt` x3) |
| 15 | `Distil-Whisper large-v3.5` | `model_names` | 37 | 97.3% | 0.0% | `distill whisper large V three point` (`nemotron-en`, `parakeet-tdt` x6); `Distill Whisper Large V 3.5` (`parakeet-tdt`, `whisper-large-v3-turbo` x4); `distilled whisper large V three point` (`nemotron-3.5` x2) |
| 16 | `LLaMA-Factory` | `ai_ml_jargon` | 64 | 96.9% | 0.0% | `Lama Factory` (`parakeet-ultra`, `gigaam-v3-e2e-ctc` x10); `LMA factory` (`nemotron-3.5`, `nemotron-en` x6); `Лама Фактори` (`nemotron-3.5`, `parakeet-tdt` x5) |
| 17 | `Phi-4-mini` | `model_names` | 64 | 96.9% | 0.0% | `five four mini` (`nemotron-en`, `nemotron-3.5` x8); `Fi4 Mini` (`distil-large-v3.5`, `parakeet-ultra` x4); `five for mini` (`nemotron-3.5`, `nemotron-en` x4); `5.4 Mini` (`distil-large-v3.5`, `parakeet-ultra` x2) |
| 18 | `Gemini 3.8 Flash` | `model_names` | 56 | 96.4% | 0.0% | `Jamini 38 Flash` (`gigaam-v3-e2e-rnnt` x2); `Джимини 3. Осень — флащ` (`gigaam-v3-e2e-rnnt` x2); `Джемини 38 флеш` (`nemotron-3.5` x2) |
| 19 | `Claude Sonnet 5` | `model_names` | 28 | 96.4% | 0.0% | `Cloud Sonnet 5` (`gigaam-v3-e2e-rnnt`, `gigaam-v3-e2e-ctc` x6); `Cloud Sonned 5` (`gigaam-v3-e2e-ctc`, `gigaam-v3-e2e-rnnt` x2); `CloudSonnet 5.5` (`parakeet-tdt`, `parakeet-ultra` x2) |
| 20 | `Qwen3.8 Max` | `model_names` | 78 | 96.2% | 0.0% | `Quen 3.8 Max` (`distil-large-v3.5`, `parakeet-tdt` x7); `eight max` (`nemotron-en`, `nemotron-3.5` x7); `QN 3.8 Max` (`distil-large-v3.5`, `whisper-large-v3-turbo` x4) |
| 21 | `Pydantic AI` | `cloud_services` | 42 | 95.2% | 0.0% | `Pedantic AI` (`gigaam-v3-e2e-rnnt`, `parakeet-ultra` x13); `педантик AI` (`nemotron-3.5`, `gigaam-v3-e2e-rnnt` x9); `Pedantik AI` (`gigaam-v3-e2e-ctc`) |
| 22 | `Mistral Large 4` | `model_names` | 42 | 95.2% | 4.8% | `мистера Лардж четыре` (`nemotron-3.5` x2); `Mistralarge 4` (`parakeet-tdt`, `parakeet-ultra` x2); `Mr. Large 4` (`whisper-large-v3-turbo` x2); `Mistro Large4` (`gigaam-v3-e2e-ctc`) |
| 23 | `ExLlamaV3` | `ai_tools` | 100 | 95.0% | 0.0% | `X Lama V3` (`parakeet-ultra`, `parakeet-tdt` x11); `XLAMA V3` (`whisper-large-v3-turbo`, `distil-large-v3.5` x7); `XLama V3` (`parakeet-ultra`, `distil-large-v3.5` x7) |
| 24 | `GigaAM v3` | `model_names` | 100 | 95.0% | 0.0% | `Giga MV3` (`distil-large-v3.5`, `parakeet-tdt` x7); `Giga MV Three` (`nemotron-3.5`, `nemotron-en` x6); `Giga AMV3` (`parakeet-ultra`, `whisper-large-v3-turbo` x5) |
| 25 | `Grok 4.7` | `model_names` | 42 | 90.5% | 0.0% | `Gro 47` (`gigaam-v3-e2e-rnnt` x2); `Грок 4-7` (`whisper-large-v3-turbo` x2); `Groc 4.7` / `Grok 47` (`gigaam-v3-e2e-ctc`) |
| 26 | `QDoRA` | `ai_ml_jargon` | 122 | 90.2% | 0.0% | `QRA` (`nemotron-3.5`, `nemotron-en` x14); `Q2RA` (`parakeet-ultra`, `whisper-large-v3-turbo` x13); `Кьюдора` (`gigaam-v3-e2e-ctc`, `gigaam-v3-e2e-rnnt` x4) |
| 27 | `засабмитить` | `dev_slang_ru` | 336 | 88.7% | 11.3% | `засобмитить` (`gigaam-v3-e2e-ctc`, `nemotron-3.5` x97); `засобметить` (`gigaam-v3-e2e-rnnt`, `parakeet-ultra` x59); `засабметить` (`parakeet-ultra`, `parakeet-tdt` x34); `засобитить` (`gigaam-v3-e2e-rnnt` x12) |
| 28 | `TPU v7` | `hardware` | 42 | 88.1% | 0.0% | `TPUV7` (`parakeet-tdt`, `parakeet-ultra` x3); `TP` (`gigaam-v3-e2e-ctc`, `gigaam-v3-e2e-rnnt` x2); `Типи Ювиси им` (`gigaam-v3-e2e-rnnt`, `whisper-large-v3-turbo` x2) |
| 29 | `Llama 4 Maverick` | `model_names` | 100 | 88.0% | 3.0% | `Lama 4 Maverick` (`parakeet-ultra`, `distil-large-v3.5` x21); `Lama for Maverick` (`parakeet-tdt`, `parakeet-ultra` x10); `Lama Four Maverick` (`nemotron-en`, `qwen3-asr` x7) |
| 30 | `Trainium 3` | `hardware` | 78 | 87.2% | 6.4% | `Tranium 3` (`distil-large-v3.5`, `whisper-large-v3-turbo` x12); `Tranium three` (`nemotron-3.5`, `nemotron-en` x12); `Training 3` (`parakeet-tdt`, `parakeet-ultra` x8); `трейнем 3` (`nemotron-3.5`, `gigaam-v3-e2e-rnnt` x3) |
| 31 | `LoRA rank` | `ai_ml_jargon` | 122 | 86.9% | 0.0% | `low RA rank` (`nemotron-en`, `distil-large-v3.5` x38); `Laura rank` (`nemotron-3.5`, `nemotron-en` x18); `low R Ray rank` (`parakeet-tdt`, `parakeet-ultra` x6) |
| 32 | `Q8_0` | `ai_ml_jargon` | 78 | 84.6% | 0.0% | `Q80` (`distil-large-v3.5`, `parakeet-ultra` x9); `key eight zero` (`nemotron-en`, `nemotron-3.5` x5); `Q eight zero` (`parakeet-tdt`, `qwen3-asr` x4); `Киоси Моро` (`gigaam-v3-e2e-rnnt`) |
| 33 | `Vast.ai` | `cloud_services` | 100 | 84.0% | 5.0% | `Vast.i` (`parakeet-tdt`, `parakeet-ultra` x6); `vast data I` (`nemotron-en`, `nemotron-3.5` x5); `Vast, а и` (`parakeet-ultra`, `parakeet-tdt` x5) |

## 6. Recurring Error Patterns Driving Dataset v3 Design

1. **Real-word homophone traps**: `Pydantic AI -> Pedantic AI`, `Claude -> Cloud`, `Flash-Lite -> flashlight`, `LoRA -> Laura`, `Mistral -> Mr.`, `Muon -> Moon`, `Phi-4 -> five four / 5.4`, `Trainium -> Training`, `Vercel -> Versal`. Without OCR context, the cleanup LLM must keep the transcript word (trained via `context_counterpart`); with OCR context, it must restore the exact term (`context_resolution`).
2. **Version-digit collapse and drift**: GigaAM v3 e2e collapses decimals (`3.8 -> 38`, `4.7 -> 47`, `5.5 -> 5 5`), and Parakeet/GigaAM occasionally drift to a sibling version (`Claude Sonnet 5 -> CloudSonnet 5.5`, `GPT-5.6 Sol -> GPT-6, сол`). Dataset v3 explicitly pairs sibling versions as `near_miss` distractors so the model keeps the spoken version rather than blindly copying an on-screen sibling.
3. **Concatenated model+size tokens**: `Qwen3.8 27B -> QN 3.827B`, `LFM2.5-1.2B -> LFM 2.51.2B`, `LFM2.5-24B-A2B -> LFM 2.524B, a 2B`. Restoring exact spacing, hyphens, and underscores (`IQ2_XXS`, `Q8_0`) requires training on real mined manglings paired with real screen OCR.
4. **Russian IT verb inflection**: `засабмитить` (88.7% error across all Russian-capable models, 100% on GigaAM v3 e2e RNNT) and `ресёрчить` / `зафайнтюнить` / `промптик` show vowel reduction (`засобмитить`, `промтик`) even in pure Russian speech.

## 7. Dataset v3.1 Phone-Channel Hardening (2026-12-13)

Studio-clean TTS mining and the initial simulated noise channel left non-term Russian/mixed transcripts overly clean (GigaAM rows averaged 0.70 noise events/row, `word_noise_scale.v1.json` damped GigaAM `mixed` to `0.612`, and 56.1% of secondary Latin tech terms such as `GPU`/`API`/`VPN`/`S3`/`Slack` remained untouched in Latin).

Dataset v3.1 (`ml/data/harden_real_asr.py`) replaces synthetic text-only noise with **real TTS → degraded phone-microphone audio (`phone_noisy` 55% / `phone` 30% / `far` 15% from `ml/roundtrip/channel.py`) → real ONNX ASR** across all 4 splits (`train`, `dev`, `test`, `hard_test`), plus upgraded simulated fallback noise (`ml/data/synth/channel.py`, `ml/data/synth/build.py`, `ml/data/probe/word_noise_scale.v1.json` >= 1.40 for GigaAM `ru`/`mixed`, secondary well-known Latin tech mangling, and GigaAM punctuation perturbations):

- **Real degraded-audio ASR coverage**: **3,532 / 4,768 rows (74.1% of all rows; 91.5% of the 3,861 eligible rows)** across `phone_noisy` (1,845), `phone` (1,154), and `far` (533); `no_op`, `near_no_op`, `noise_only`, `asr_artifact`, and `context_counterpart` no-invention targets remain intact.
- **GigaAM v3 share**: **2,583 / 4,768 rows (54.2% of all rows)** — `1,992` `gigaam-v3-e2e-rnnt@onnx-int8` + `591` `gigaam-v3-e2e-ctc@onnx-int8`, of which **2,194 (84.9%)** are real degraded-audio ONNX transcripts.
- **Realism lift (before → after)**:
  - Raw `WER(target, transcript)`: `21.36% → 24.69%` overall (`23.10% → 25.05%` on GigaAM `ru`/`mixed`); `plain` WER `13.11% → 17.25%`.
  - Pure ASR corruption `WER(spoken, transcript)`: `14.60% → 21.62%` overall (`16.64% → 23.47%` on GigaAM `ru`/`mixed`).
  - Secondary Latin tech terms (`GPU`/`API`/`VPN`/`S3`/`Slack`/etc.) left clean in RU/mixed transcripts: `56.1% (222/396) → 27.0% (107/396)` overall, and `50.2% (116/231) → 24.5% (87/355)` on GigaAM.
- **Invariants preserved**: **0** strict schema errors, **0** near-eval contamination hits (`ml.data.contam`), and **0** group/scenario/pair/entity/hard-term/family leaks across splits.
