# گزارش نگاشت ممیزی R6 به اصلاحات R7 — DEV-ST-ID-v2

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
این سند فقط اصلاحات محدود implementation/failure-path را توضیح می‌دهد. هیچ test execution، random sample generation، simulation، pilot، evaluation execution، implementation freeze یا official validation انجام نشده است.

## R6-01 — اعتبارسنجی classification صرفاً وجود کلیدها را بررسی می‌کرد

**وضعیت ادعایی R7:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/runner.py` تابع `classification_file_valid` بازنویسی شد:

- علاوه بر وجود کلیدها، نوع `failure_causes`، `failure_evidence` و `artifact_validity` کنترل می‌شود.
- اگر payload مورد انتظار runner موجود باشد، محتوای JSON روی دیسک باید دقیقاً با `jsonable(expected_payload)` برابر باشد.
- در نبود payload مورد انتظار، وضعیت `COMPLETED` اصلاً قابل اثبات نیست و validator آن را نمی‌پذیرد.
- برای مسیر نامعتبر، `analysis_outputs_valid` باید False باشد و برچسب‌های تفسیری `identifiability`، `timing`، `structural_status`، `direction` و `magnitude` باید null باشند.
- `failure_causes` و `failure_evidence` در صورت ارائه باید دقیقاً با registry جاری runner سازگار باشند.
- در finalization، payload مورد انتظار، وضعیت جاری، علت‌ها و registry به validator داده می‌شوند؛ بنابراین classification دارای کلیدهای کامل ولی اعتبار متناقض نمی‌تواند مسیر موفق را معتبر کند.

دو تست مستقیم validator اضافه شدند: یکی classification complete-but-contradictory را برای `COMPLETED` رد می‌کند و دیگری exact expected payload را می‌پذیرد. این تست‌ها اجرا نشده‌اند.

## R6-02 — امکان از دست رفتن علت اصلی شکست هنگام خطای نوشتن شواهد

**وضعیت ادعایی R7:** اصلاح شد، در انتظار ممیزی مستقل.

ترتیب detection → registration → persistence در `src/runner.py` اصلاح شد:

- در `run_integrity_controls.emit` نتیجهٔ ناموفق کنترل پیش از append کردن رکورد در فایل در failure registry ثبت می‌شود.
- در `PerformanceRawProcessor` نتیجهٔ ناموفق `placebo_provenance_check` پیش از نوشتن رکورد provenance ثبت می‌شود.
- duplicate keyهای performance، NSYM و geometric نیز پیش از append شواهد ثبت می‌شوند.
- در NSYM، mismatchهای action/visible-input پیش از نوشتن invariance record ثبت می‌شوند.
- در calibration، `calibration_status` بلافاصله پس از `calibration_decision` استخراج می‌شود و اگر غیر از PASS باشد پیش از نوشتن `calibration.json` در registry ثبت می‌شود. خطای نوشتن به‌عنوان علت اضافی harness حفظ می‌شود و جایگزین علت calibration نمی‌شود.

دو تست منفی غیرتولیدی اضافه شدند: یکی ترکیب `CALIBRATION-FAIL` با شکست نوشتن calibration را بررسی می‌کند و دیگری ثبت `placebo_provenance_failure` را پیش از شکست I/O احراز می‌کند. این تست‌ها اجرا نشده‌اند.

## R6-03 — نبود assertion مستقیم برای exit code

**وضعیت ادعایی R7:** اصلاح شد، در انتظار ممیزی مستقل.

در `tests/test_runner_static.py` تست مستقیم نگاشت terminal status به exit code اضافه شد. با جایگزین کنترل‌شدهٔ `run_all` و بدون ورود به generation/evaluation بررسی می‌شود:

- `COMPLETED → 0`
- `INCONCLUSIVE-HARNESS → 2`
- `PROTOCOL-INVALID → 2`
- `LEAKAGE-INVALID → 2`
- `CALIBRATION-FAIL → 2`
- `CALIBRATION-UNCERTAIN → 2`

این تست اجرا نشده است.

## محدودیت‌های باقی‌مانده

- اصلاحات صرفاً implementation-only هستند و runtime correctness را اثبات نمی‌کنند.
- هیچ تست، simulation، pilot یا evaluation اجرا نشده است.
- implementation freeze مجاز نیست.
- تصمیم تفسیری منتور همچنان باز است.
- FMRB-4 همچنان `INCONCLUSIVE` است.
