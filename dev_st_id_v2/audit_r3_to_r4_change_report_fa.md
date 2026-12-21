# گزارش تغییرات DEV-ST-ID-v2 از R3 به R4

این گزارش صرفاً مستندسازی اصلاحات implementation است. هیچ unit test، random sample generation، simulation، pilot، evaluation یا official validation اجرا نشده است. preregistration، seed، budget، contrastها، thresholdها و شواهد تاریخی تغییر نکرده‌اند.

## ۱. پاسخ به یافته‌های ممیزی مستقل R3

### R3-01 — امکان ورود اختلاف زوجی ناقص به تحلیل

**اصلاح R4:**

`analyze_performance_row` دیگر فرض نمی‌کند رکوردهای یک cell پشت‌سرهم یا به ترتیب خاصی در `raw/episodes.jsonl` قرار گرفته‌اند. تابع اکنون:

1. هر record را با کلید کامل `(block, cell, arm, policy)` می‌خواند؛
2. duplicate و unexpected key را همان لحظه reject می‌کند؛
3. utilityها را در نگاشت order-independent ذخیره می‌کند؛
4. exact coverage کل ماتریس episode را پیش از ساخت هر contrast احراز می‌کند؛
5. برای هر block/contrast مجموعهٔ دقیق cellهای مشارکت‌کننده را با cellهای لازم مقایسه می‌کند؛
6. فقط پس از equality کامل، مجموع وزنی و `paired_differences` را می‌نویسد.

بنابراین interleaving یا ordering غیرمنتظره به‌خودی‌خود معتبر نیست مگر اینکه exact matrix کامل باشد، و missing cell/arm/policy نمی‌تواند به‌صورت silent در contrast لحاظ نشود.

کد تست جدید `test_analysis_accepts_interleaved_but_complete_episode_order` نشان می‌دهد ترتیب عمداً درهم‌ریخته اما complete باید پذیرفته شود؛ این تست execution نشده است.

### R3-02 — تناقض قطعی در تست audit بدون D12

**اصلاح R4:**

در `tests/test_integrity.py::test_schema_rejects_audit_without_corresponding_request` feedback مربوط به action زمان صفر نیز اضافه شد. بنابراین fixture دیگر پیش از رسیدن به شرط مورد نظر به‌خاطر missing feedback reject نمی‌شود و تنها تخلف باقی‌مانده audit بدون request متناظر است.

این تست اجرا نشده است؛ اصلاح از روی ترتیب static validator انجام شده است.

### R3-03 — نهایی‌سازی مشترک هنوز تمام مسیرهای شکست را پوشش نمی‌دهد

**اصلاح R4:**

1. رزرو انحصاری output root از ساخت زیرشاخه‌ها جدا شد:
   - `reserve_exclusive_output_dir`
   - `create_output_subdirs`
2. اگر root با موفقیت رزرو شود ولی ساخت زیرشاخه یا مراحل بعدی شکست بخورد، runner وارد finalization مشترک می‌شود.
3. اگر output هرگز رزرو نشده باشد، finalization روی آن مسیر انجام نمی‌شود تا مسیر غیرمتعلق یا pre-existing دست‌نخورده باقی بماند.
4. `FileExistsError` همچنان propagate می‌شود و مسیر موجود بازنویسی نمی‌شود.
5. fallback مربوط به `classification.json` فقط existence را بررسی نمی‌کند؛ JSON معتبر و وجود کلیدهای لازم از جمله `artifact_validity` کنترل می‌شود.
6. انتشار JSON و CSV با write atomic در همان directory و `os.replace` انجام می‌شود تا partial target کمتر شود.
7. `artifact_validity.analysis_outputs_valid` در classification و run status صراحت می‌کند آیا مصنوعات تحلیلی قابل مصرف‌اند یا خیر.
8. تست کدنویسی‌شدهٔ `test_output_subdir_creation_failure_reaches_common_finalization` مسیر شکست زیرشاخه‌ها و finalization مشترک را پوشش می‌دهد؛ اجرا نشده است.

محدودیت صادقانه: atomicity چند فایل مستقل به‌صورت یک تراکنش واحد فیزیکی ممکن نیست؛ بنابراین منبع تصمیم برای مصرف‌پذیری، وضعیت نهایی و `artifact_validity` است، نه صرفاً وجود فایل‌های analysis.

### R3-04 — استقلال کنترل RNG کامل نشده است

**اصلاح R4:**

1. نگاشت دقیق شناسهٔ cellهای AT/N0 و T/NSYM در `validate_rng_contract_constants` با جدول مستقل مقایسه می‌شود.
2. entropy ordering مورد انتظار با `independent_stream_entropy` و سپس با `SeedSequence.entropy` مقایسه می‌شود.
3. توابع validator-side مستقل در `src/integrity.py` اضافه شدند:
   - `independent_generator`
   - `independent_reconstruct_eta`
   - `independent_reconstruct_placebo_r`
4. reconstruction مورد استفاده در performance provenance و integrity fixture دیگر از helperهای generation-side `reconstruct_eta`/`reconstruct_placebo_r` استفاده نمی‌کند.
5. ثابت‌های validator-side در `integrity.py` جداگانه و صریح کد شده‌اند تا control از implementation مشترک تولید جدا باشد.

محدودیت صادقانه: استقلال کد validator از generation بهتر شده، اما هر دو از یک مشخصهٔ فریزشده و یک کتابخانهٔ NumPy استفاده می‌کنند؛ استقلال سخت‌افزاری یا پیاده‌سازی زبان متفاوت هنوز وجود ندارد و ادعا هم نمی‌شود.

## ۲. وضعیت موضوعات باز منتور

هیچ تصمیم تفسیری جدید صادر نشده است. همچنان باز است:

- مرز استفادهٔ سیاست از مشاهدهٔ غیرمطلع placebo و استفاده از اطلاعات متمایزکننده؛
- قرارداد زمان برنامه‌ریزی‌شدهٔ ۱۲ در برابر عدم تحویل پیام در افق تصمیم‌گیری.

## ۳. موارد حفظ‌شده

- R2-01 همچنان statically resolved است و در R4 بازنشانی نشده است.
- exact matrix coverage R3 حفظ و در analysis order-independent تقویت شده است.
- strict dependency lock، exclusive output reservation، calibration boundary semantics و pytest scope separation حفظ شده‌اند.
- preregistration و freeze manifest byte-identical باقی مانده‌اند.

## ۴. محدودیت اجرایی

R4 صرفاً کد اصلاحی و test code است. compile/pyflakes static evidence صحت runtime، correctness آماری یا readiness for execution را ثابت نمی‌کند. هیچ freeze یا execution مجاز نشده است.
