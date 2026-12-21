# گزارش نگاشت ممیزی R5 به اصلاحات R6 — DEV-ST-ID-v2

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
این سند فقط اصلاحات implementation/failure-path را توضیح می‌دهد. هیچ test execution، random sample generation، simulation، pilot، evaluation execution، implementation freeze یا official validation انجام نشده است.

## R5-01 — موفقیت کاذب هنگام classification fallback نامعتبر

**وضعیت ادعایی R6:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/runner.py` مسیر finalization اکنون پیش از ساخت `final_status` اعتبار classification را بررسی می‌کند. اگر classification مفقود، ناخوانا یا از نظر ساختاری نامعتبر باشد:

- شکست `INCONCLUSIVE-HARNESS` با location صریح `classification_validation` در registry ثبت می‌شود؛
- `failure_causes` بازسازی می‌شود؛
- `exit_status` با `terminal_status` دوباره تعیین می‌شود؛
- classification fallback با `analysis_outputs_valid=False` و برچسب‌های تفسیری null نوشته می‌شود؛
- چون علت harness ثبت شده است، این مسیر دیگر نمی‌تواند `COMPLETED`، artifact validity مثبت یا exit code صفر بسازد.

تست منفی `test_invalid_classification_fallback_can_never_complete` همین مسیر را با کنترل مستقیم validator پوشش می‌دهد؛ اجرا نشده است.

## R5-02 — ناسازگاری وضعیت‌های پایدار و اولویت شکست‌ها

**وضعیت ادعایی R6:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/runner.py`:

- تابع `terminal_status` اضافه شد و اولویت مصوب `LEAKAGE-INVALID`، `PROTOCOL-INVALID`، `INCONCLUSIVE-HARNESS`، `CALIBRATION-FAIL`، `CALIBRATION-UNCERTAIN` را روی همهٔ علت‌های ثبت‌شده اعمال می‌کند.
- در شکست finalization، علت اولیه و علت finalization هر دو در registry حفظ می‌شوند، اما وضعیت اصلی با اولویت مصوب تعیین می‌شود.
- `run.log` در مسیر شکست finalization best-effort بازنویسی می‌شود تا `exit_status` اصلاح‌شده را نشان دهد.
- `run_status.json` و `classification.json` نیز در تلاش‌های مستقل بازنویسی می‌شوند؛ شکست نوشتن یک marker مانع تلاش برای marker دیگر نمی‌شود.
- classification نامعتبر دیگر برچسب‌های تفسیری قبلی را حفظ نمی‌کند؛ `identifiability`، `timing`، `structural_status`، `direction` و `magnitude` برابر null می‌شوند و شواهد شکست در `failure_evidence` باقی می‌مانند.
- خروجی‌های خام یا محاسبه‌شدهٔ قبلی حذف نمی‌شوند؛ فقط مصرف‌پذیری آن‌ها با artifact validity صریح نامعتبر اعلام می‌شود.

## R5-03 — تست منفی finalization مسیر موفق را پوشش نمی‌داد

**وضعیت ادعایی R6:** اصلاح شد، در انتظار ممیزی مستقل.

در `tests/test_runner_failure_paths.py` تست قبلی بازنویسی شد:

- helper صریح `_patch_controlled_success_path` نسخه‌های غیرتصادفی و غیرشبیه‌سازی‌شدهٔ generation، integrity و analysis را می‌سازد.
- نتیجهٔ fixture calibration به‌صورت صریح در بازهٔ PASS قرار دارد.
- `finalize_run` واقعی حفظ شده و فقط `artifacts.write_hash_manifest` شکست تزریق می‌کند؛ بنابراین ترتیب واقعی «نوشتن run_status سپس انتشار manifest» حفظ می‌شود.
- داخل تابع شکست‌خورده خوانده می‌شود که run_status اولیه واقعاً `COMPLETED` بوده است؛ در غیر این صورت assertion اصلی معنا ندارد.
- سپس نتیجهٔ بازگشتی، run_status پایدار، run.log و classification باید همه وضعیت نامعتبر را نشان دهند و `exit_status=COMPLETED` در run.log باقی نماند.
- محافظ autouse مربوط به generation واقعی حفظ شده است.

این تست نوشته شده اما اجرا نشده است.

## R5-04 — نوشتن marker بدون رزرو موفق output

**وضعیت ادعایی R6:** اصلاح شد، در انتظار ممیزی مستقل.

اگر رزرو اولیهٔ مسیر خروجی با exception غیر از `FileExistsError` شکست بخورد، run اکنون پیش از هر تلاش برای finalization یا نوشتن marker برمی‌گردد. نتیجهٔ بازگشتی دارای `artifact_validity.reason="output_not_reserved"` است و هیچ فایل/دایرکتوری marker روی مسیر رزرو نشده نوشته نمی‌شود.

تست منفی `test_reserve_failure_other_than_file_exists_never_writes_output` این قرارداد را برای `PermissionError` پوشش می‌دهد؛ اجرا نشده است.

## محدودیت‌های باقی‌مانده

- اصلاحات صرفاً implementation-only هستند و runtime correctness را اثبات نمی‌کنند.
- هیچ تست، simulation، pilot یا evaluation اجرا نشده است.
- implementation freeze مجاز نیست.
- تصمیم تفسیری منتور همچنان باز است.
- FMRB-4 همچنان `INCONCLUSIVE` است.
