# دليل المشروع بالعربي — تعلّم، شغّل، واحكي عنه بالمقابلة

## المشروع بجملة

مساعد ذكي بيقرأ ملفات الشركة (PDF وWord ونص)، وبيجاوب على الأسئلة منها بالعربي والإنجليزي. وكل إشي بيشتغل **على جهاز الشركة**، فما في ولا معلومة بتطلع على الإنترنت.

**بالإنجليزي للمقابلة:**
> "I built an on-premise RAG assistant: Qwen 2.5 and BGE-M3 on Ollama, ChromaDB, FastAPI, all in Docker. It answers Arabic and English questions from internal documents with citations, and nothing leaves the server."

---

## 1) شغّله على جهازك (ويندوز)

1. نزّل وثبّت **Docker Desktop** من docker.com، وافتحه وخليه شغّال.
2. فك ضغط المجلد `private-rag-assistant` على سطح المكتب مثلًا.
3. افتح **PowerShell** جوا المجلد: كبسة يمين على المجلد ← Open in Terminal.
4. اكتب:
   ```
   copy .env.example .env
   docker compose up -d --build
   ```
5. أول مرة رح ينزّل الموديلات (حوالي 7 جيجا). بتقدر تتابع التنزيل بـ:
   ```
   docker compose logs -f model-pull
   ```
6. لما يخلص، افتح بالمتصفح: **http://localhost:8000**
7. ارفع الملفين اللي بمجلد `sample_docs`، وجرّب:
   - How many days of sick leave do I get?
   - كم حرف لازم تكون كلمة المرور؟
   - What is the capital of Brazil? ← لازم يحكي "ما لقيت بالمستندات". هيك بتتأكد إنه ما بيألّف.

**إذا جهازك ضعيف** (رام 8 جيجا وما في كرت شاشة)، غيّر بملف `.env`:
```
CHAT_MODEL=qwen2.5:3b
FALLBACK_MODEL=qwen2.5:1.5b
```
وبعدها `docker compose up -d` مرة ثانية.

أوامر مهمة:

| الأمر | شو بيعمل |
|---|---|
| `docker compose ps` | شو الخدمات الشغّالة وصحتها |
| `docker compose logs -f app` | سجل التطبيق (بتشوف الأخطاء والـ retries) |
| `docker compose down` | وقّف كل إشي (البيانات بتضل محفوظة) |
| `docker compose stop ollama` | جرّب: وقّف الموديل وشوف كيف التطبيق ما بيوقع |

---

## 2) كيف بيشتغل؟ (هاد قلب الـ RAG)

**لما ترفع ملف (Ingestion):**
1. `ingest.py` بيقرأ النص من الملف.
2. بيقسمه لقطع (**chunks**) كل وحدة تقريبًا 800 حرف، وفي تداخل (**overlap**) 150 حرف بين كل قطعتين، عشان ما تنقطع جملة بالنص.
3. `llm.py` ببعت القطع لموديل **bge-m3**، وهو بيحوّل كل قطعة لـ **embedding**: قائمة أرقام بتمثل المعنى.
4. `store.py` بيخزّنهم بـ **ChromaDB** على الهارد.

**لما تسأل سؤال (Retrieval + Generation):**
1. السؤال كمان بيتحوّل لـ embedding.
2. ChromaDB بيلاقي أقرب 4 قطع بالمعنى (**top-k**) بحساب **cosine similarity**.
3. القطع اللي أقل من 0.5 تشابه بتنشال (**min_score**). وإذا ما ضل إشي، بنرجّع "ما لقيت" **بدون ما نسأل الموديل أصلًا**. هيك بنمنع التأليف (**hallucination**).
   - ليش 0.5؟ بالتجربة الحقيقية مع bge-m3، القطع الصحيحة جابت 0.56 لـ 0.67، وسؤال مالوش علاقة بالمستندات ("راتب المدير") جاب 0.44. فـ 0.5 بتفصل بينهم. هاد اسمه **threshold calibration**، وهي قصة ممتازة للمقابلات.
4. القطع بتنحط مرقّمة [1] [2] مع السؤال، ومعهم تعليمات (**system prompt**): جاوب بس من النص، وبنفس لغة السؤال، وحط رقم المصدر.
5. **Qwen 2.5** بيكتب الجواب.

---

## 3) كل ملف شو بيعمل

| الملف | شو فيه | السطر اللي لازم تفهمه |
|---|---|---|
| `app/config.py` | كل الإعدادات من متغيرات البيئة | ليش؟ عشان تغيّر الموديل أو الإعدادات بدون ما تلمس الكود |
| `app/ingest.py` | قراءة الملفات وتقسيمها | `chunk_text`: التقسيم على الفقرات، وبعدين الجمل (بيعرف علامة الاستفهام العربية ؟) |
| `app/llm.py` | الحكي مع Ollama | `_post`: الـ timeout والـ retry والـ backoff. و`chat`: الـ fallback |
| `app/store.py` | قاعدة البيانات الشعاعية | `hnsw:space: cosine` و`anonymized_telemetry=False` |
| `app/rag.py` | قلب النظام | `ask`: الفلترة بالـ min_score قبل استدعاء الموديل |
| `app/main.py` | الـ API والصفحة | `safe_filename` و`require_api_key` وحد الحجم |
| `docker-compose.yml` | تشغيل كل إشي بأمر واحد | الـ healthcheck والـ restart، والبورت `127.0.0.1` بس |
| `tests/` | 23 اختبار | `FakeOllama`: بيقلّد Ollama، فالاختبارات بتشتغل بدون موديل |
| `eval/run_eval.py` | قياس الجودة | hit rate و answer match و latency |

---

## 4) مصطلحات لازم تحفظها

| بالإنجليزي | يعني |
|---|---|
| RAG — Retrieval-Augmented Generation | الموديل بيجاوب من مستنداتك، مش من ذاكرته |
| Embedding | تحويل النص لأرقام بتمثل المعنى |
| Vector database | قاعدة بيانات بتدوّر بالمعنى، مش بالكلمة |
| Chunking / overlap | التقسيم لقطع / التداخل بين القطع |
| Top-k | عدد القطع اللي بنجيبها |
| Cosine similarity | مقياس قرب المعنى بين نصين |
| Hallucination | لما الموديل يألّف معلومة |
| Grounding / citations | ربط الجواب بمصدر |
| On-premise / self-hosted | على سيرفرات الشركة |
| Fallback | خطة بديلة لما الإشي الأساسي يفشل |
| Exponential backoff | الانتظار بين المحاولات بيتضاعف (0.5 ثانية، 1، 2) |
| Health check | فحص دوري إنه النظام شغّال |

---

## 5) أسئلة المقابلة وأجوبتها (بالإنجليزي)

**How do you make the system reliable?** ← هاد السؤال اللي علقت فيه بمقابلة Forvis
> "Four layers. First, every model call has a timeout, so nothing hangs. Second, temporary errors are retried with exponential backoff. I don't retry errors like 404, because retrying won't fix them. Third, if the main model fails, a smaller fallback model answers. Fourth, health checks: Docker checks the app and Ollama, restarts them if they crash, and the API returns a clear 503 instead of crashing. And I have tests that simulate each failure."

**How do you keep the data secure?**
> "Everything runs on-premise, so no data goes to external APIs. The model server isn't exposed outside Docker, and the app only listens on localhost. I added an optional API key, file type and size limits, filename sanitizing against path traversal, and a non-root container. I also turned off telemetry. In production I'd add HTTPS, user-level access control and audit logs."

**How do you prevent hallucinations?**
> "Three things. I filter by similarity score, and if nothing is relevant, the model isn't called at all. The system prompt says to answer only from the context. And every answer cites its sources, so the user can check them."

**Why Qwen and BGE-M3?**
> "Qwen 2.5 is open-source, strong in Arabic, and runs well locally. I use 7B as the main model and 3B as the fallback. BGE-M3 is a multilingual embedding model, so an Arabic question can find an Arabic document, and it works across languages too."

**How do you evaluate it?**
> "I have an evaluation set of Arabic and English questions with the expected source and fact. The script measures retrieval hit rate, answer accuracy, whether it refuses out-of-scope questions, and latency. So when I change the chunk size or the model, I can measure the effect instead of guessing."

**How would you scale it for 500 users?**
> "I'd serve the model with vLLM instead of Ollama for better throughput on GPUs, add a queue, move to a server-based vector database, and add hybrid search with a re-ranker for better retrieval."

**Python?** ← لا تحكي "عادي"
> "I use Python daily: FastAPI for APIs, RAG pipelines, integrations with REST APIs, CRMs and ERPs, data work with pandas, and testing with pytest. This project is a good example: I can walk you through the code."

---

## 6) تمارين عشان تتعلّم بإيدك (بالترتيب)

1. شغّل الاختبارات: `pip install -r requirements.txt pytest` وبعدين `pytest -q`. لازم يطلع 23 passed.
2. غيّر `TOP_K` لـ 2 بملف `.env`، وشغّل `python eval/run_eval.py`. شو تغيّر بالنتيجة؟
3. وقّف Ollama (`docker compose stop ollama`) واسأل سؤال. شوف رسالة الخطأ والـ logs. وبعدين رجّعه بـ `docker compose start ollama`.
4. ارفع PDF حقيقي عندك (مش سري)، وجرّب أسئلة عليه.
5. افتح http://localhost:8000/docs وجرّب الـ API من هناك.
6. تحدّي: ضيف سؤالين جداد لـ `eval/questions.json`.

---

## 7) ارفعه على GitHub

1. ثبّت **Git** من git-scm.com.
2. ادخل على github.com بحسابك ← **New repository** ← الاسم `private-rag-assistant` ← Public ← **لا** تعلّم على Add README ← Create.
3. بالـ PowerShell جوا المجلد:
   ```
   git init
   git add .
   git commit -m "Private RAG assistant: on-prem Arabic/English document Q&A"
   git branch -M main
   git remote add origin https://github.com/hamza-foutah-ai/private-rag-assistant.git
   git push -u origin main
   ```
   أول مرة رح يفتحلك نافذة تسجيل دخول لـ GitHub، سجّل إنت.
4. بصفحة الريبو، كبسة ⚙️ جنب About ← حط وصف قصير وهاي الـ topics: `rag` `llm` `ollama` `qwen` `fastapi` `arabic-nlp` `on-premise` `docker`.
5. **مهم:** خذ سكرين شوت للصفحة وهي بتجاوب سؤال عربي وإنجليزي، وحطها بالـ README وبوست LinkedIn.
