# گزارش تغییرات DEV-ST-ID-v2 از R2 به R3

این گزارش صرفاً مستندسازی اصلاحات implementation است. هیچ test، simulation، تولید نمونهٔ تصادفی، pilot یا evaluation اجرا نشده است. preregistration و شواهد تاریخی تغییر نکرده‌اند.

## ۱. پاسخ به دستورهای مستقیم ممیزی R2

### R2-01 — مانع قطعی مسیر geometric/no-audit

**وضعیت در R2:** محاسبهٔ `audit_arrival_time(0, world.timing)` بدون توجه به `timing="not_applicable"` انجام می‌شد و مسیر geometric می‌توانست با `KeyError` متوقف شود.

**اصلاح R3:**

- در `src/harness.py` فقط وقتی `audit_allowed=True` است delay محاسبه می‌شود.
- برای `timing="not_applicable"` یا `audit_channel="not_used"` مقدار `expected_delay=None` و `audit_allowed=False` است.
- اگر policy یا corruption hook در چنین مسیری `D12` بدهد، harness با خطای صریح متوقف می‌شود، نه KeyError.
- تست simulation-scope `tests/test_geometric_no_audit_path.py` برای regression همین مسیر نوشته شده است؛ اجرا نشده است.

### R2-02 — اثبات کامل‌بودن ماتریس شواهد

**اصلاح R3:**

- در `src/runner.py` تابع `expected_performance_episode_keys` ماتریس expected episode keyها را مستقل از row ساخته و با actual keyها مقایسه می‌کند.
- `key_coverage_status` فقط equality مجموعه‌ها را pass می‌داند و missing/unexpected count را گزارش می‌کند.
- `PerformanceRawProcessor` برای هر row موارد زیر را control می‌کند:
  - episode keyها؛
  - placebo provenance control keyها؛
  - paired invariance keyها؛
  - duplicate keyها.
- `process_nsym` کامل‌بودن pair idها و episode keyهای base/inverted را control می‌کند.
- `process_geometric_raw` وجود دقیق هشت حالت noiseless geometric و duplicate را control می‌کند.
- `analyze_performance_row` نیز هنگام streaming مصرف `raw/episodes.jsonl` duplicate و mismatch coverage را reject می‌کند؛ missing cell/arm/policy نمی‌تواند بی‌صدا overwrite یا average شود.
- تست‌های کدنویسی‌شده در `tests/test_coverage_controls.py` برای missing cell، unexpected key، duplicate episode، NSYM خالی و geometric ناقص اضافه شده‌اند؛ اجرا نشده‌اند.

## ۲. نگاشت به شناسه‌های باقی‌مانده از R1/R2

### A-01 — تناقض‌های کد تست و scope اجرا

- تست‌های calibration مطابق قاعدهٔ فریزشده اصلاح شدند: overlap و تماس دقیق با خارج `CALIBRATION-UNCERTAIN` است، نه FAIL.
- تست source-order اکنون با AST و در بدنهٔ `run_all` انجام می‌شود، نه `source.index` کلی که تعریف تابع را با call اشتباه می‌گرفت.
- `pytest.ini` دارای `addopts = -m "not performance_noise and not simulation"` است تا تست‌های performance/simulation به‌صورت پیش‌فرض در scope محدود اجرا نشوند.
- negative runner tests مسیر `generate_raw_evidence` را block می‌کنند تا control failure به‌اشتباه وارد تولید evidence نشود.
- تست STOP پیش از evaluation اضافه شده است: integrity failure باید analysis/confirmatory labels را متوقف و finalization مشترک را حفظ کند.
- تست meaningless import/marker حذف و با کنترل‌های AST/entrypoint مفیدتر جایگزین شده است.

### A-02 — provenance، dependency lock و نگاشت RNG

- strict dependency lock اکنون دقیقاً مجموعهٔ `{numpy==2.2.6, pytest==9.2.0, pyflakes==4.0.3}` را می‌طلبد؛ duplicate، کمبود یا pin اضافی reject است.
- output path باید non-existent باشد؛ symlink نیز پذیرفته نمی‌شود.
- `validate_rng_contract_constants` نگاشت‌های public seed، purpose، family، timing و noise channel را با قرارداد مستقل مقایسه و نمونهٔ stream id دقیق را کنترل می‌کند.
- extraction پیام placebo/informative در fixture با count دقیق یک انجام می‌شود؛ duplicate/missing پیام fail است، نه `next` silent.
- مبنای provenance evaluator-side همان R2 حفظ شده و تغییر معنادار نکرده است.

### A-03 — حفظ علت شکست و finalization مشترک

- `write_protocol_and_rng` داخل `try` قرار گرفت؛ load/validate preregistration پیش از ساخت output انجام می‌شود.
- `failure_registry` در `generate_raw_evidence`، `PerformanceRawProcessor`، `process_nsym`، `process_geometric_raw` و `run_integrity_controls` تزریق شده است.
- علت‌های شکست هنگام کشف append می‌شوند و در exceptionهای بعدی از دست نمی‌روند.
- exceptionها با label، stage و نوع/پیام exception ثبت می‌شوند.
- پس از STOP هیچ paired difference، CI، calibration یا interpretation جدید محاسبه نمی‌شود.
- `classification.json` fallback در run invalid/stopped فقط علت‌های موجود و فیلدهای null را منتشر می‌کند.
- خروجی ایجادشده به finalization مشترک و manifest نهایی می‌رسد.

### A-04 — پوشش دقیق action/audit/feedback و زمان‌ها

- action history باید دقیقاً `0..decision_time-1` را بدون gap پوشش دهد.
- feedback باید action متناظر داشته باشد و feedback رسیدهٔ ordinary نمی‌تواند missing باشد.
- audit message باید request `D12` متناظر و delay دقیق row را داشته باشد.
- audit due در decision_time جاری نمی‌تواند missing باشد.
- در no-audit row هیچ D12 یا audit message قانونی نیست.
- equalityهای pre-information و visible history با control طول انجام می‌شوند و truncation ناشی از `zip` equality نیست.
- placebo missing/duplicate به‌جای skip، failure است.
- identifiability برای `geometric3_diagnostic` استفادهٔ واقعی decision 3 و برای `oracle_best` ماهیت `ANALYTIC-NOT-POLICY` را گزارش می‌کند. تصمیم منتور دربارهٔ مرز placebo/اطلاعات متمایزکننده عمداً باز نگه داشته شده است.

### A-05 — قفل وابستگی و مسیر output

- پذیرش دایرکتوری output موجود/خالی حذف شد.
- lock exact-match شد و digest آن همان‌طور که در R2 بود در source lock ثبت می‌شود.
- validation ورودی فریزشده و ماتریس/RNG پیش از ایجاد output انجام می‌شود.

### A-06 — قواعد آماری و تست calibration

- قاعدهٔ calibration در `src/statistical_rules.py` همان مقایسهٔ مستقیم CI با `[C*-delta_cal,C*+delta_cal]` باقی مانده است.
- خطاهای تست R2 اصلاح شدند:
  - overlap جزئی ⇒ `CALIBRATION-UNCERTAIN`
  - تماس دقیق `U_C=lower` یا `L_C=upper` ⇒ `CALIBRATION-UNCERTAIN`
  - کاملاً بیرون از بازه ⇒ `CALIBRATION-FAIL`

## ۳. کنترل‌های منفی جدید نوشته‌شده

کد تست برای موارد زیر اضافه یا اصلاح شد؛ هیچ‌کدام اجرا نشده‌اند:

1. missing cell/unexpected key در coverage helper؛
2. duplicate performance episode key؛
3. NSYM evidence ناقص/خالی؛
4. geometric evidence ناقص/خالی؛
5. duplicate/missing audit message در provenance extraction؛
6. missing due audit در visible packet؛
7. action history gap؛
8. audit بدون D12 متناظر با معنای دقیق خطا؛
9. no-audit row با D12 ممنوع؛
10. integrity failure و STOP پیش از evaluation با finalization مشترک؛
11. simultaneous failure priority برای leakage/protocol/harness؛
12. regression مسیر `timing=not_applicable` در pytest scope مخصوص simulation.

## ۴. مواردی که عمداً تغییر نکرده‌اند

- preregistration byte-frozen و hash آن؛
- seed، budget، contrastها، thresholdها و تعداد block/cell؛
- قواعد PASS/FAIL/UNCERTAIN calibration؛
- قرارداد RNG/coupling؛
- شواهد FMRB یا هر evidence تاریخی؛
- تصمیم تفسیری منتور دربارهٔ مرز استفاده از مشاهدهٔ placebo و اطلاعات متمایزکننده.

## ۵. محدودیت صادقانه

R3 صرفاً کد اصلاحی و test code است. چون execution ممنوع بوده، هیچ runtime correctness، statistical correctness یا readiness ادعا نمی‌شود. تنها evidence موجود از سمت پیاده‌سازی‌کننده، موفقیت static `py_compile` و `pyflakes` است.
