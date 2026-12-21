# یادداشت پیاده‌سازی DEV-ST-ID-v2 — نسخهٔ R4

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
پیش‌ثبت فریزشده: `e67bce8b09e77290755a5941e57bb94c428b9c40975166509ca63c7f35f01f36`  
مانفیست فریز: `643ea7a9fe8ebe4cf44dd0f9471a03f2e55d5c3a53fe4ddd123f831dc1b964d9`

## ۱. وضعیت اجرا

این فضای کاری نسخهٔ اصلاحی R4 است. نسخه‌های R1، R2 و R3 در آرشیوهای مستقل و تاریخچهٔ مخزن حفظ شده‌اند و هیچ‌کدام بازنویسی نشده‌اند. در R4 طبق مجوز:

- هیچ unit test یا pytest ای اجرا نشده است.
- هیچ نمونهٔ تصادفی performance تولید نشده است.
- هیچ simulation، pilot، evaluation یا اجرای رسمی انجام نشده است.
- هیچ preregistration، seed، budget، contrast، threshold یا evidence تاریخی تغییر نکرده است.
- هیچ دادهٔ مالی، credential یا trading involvement وجود نداشته است.
- فریز implementation انجام نشده است؛ این نسخه فقط کاندیدای بازبینی است.

تنها بررسی‌های انجام‌شده تحلیل ایستای syntax با `py_compile` و بررسی ایستای نام‌ها/importها با `pyflakes` بوده‌اند و هر دو بدون خطا گزارش شده‌اند. این نتیجه اثبات صحت runtime نیست. تغییر کد طبق دستور مالک برای بازبینی در مخزن push می‌شود؛ این override صرفاً repository versioning است و هیچ مجوز اجرایی ایجاد نمی‌کند.

## ۲. مبنای نسخه

R4 بر پایهٔ R3 و کامیت ادغام‌شدهٔ مربوط به آن ساخته شده است. تغییرات عمدتاً در `src/artifacts.py`، `src/integrity.py`، `src/evaluator.py`، `src/runner.py` و کد تست هستند. نگاشت کامل به شناسه‌های ممیزی R3 در `audit_r3_to_r4_change_report_fa.md` آمده است؛ گزارش R2→R3 نیز برای حفظ lineage در بسته باقی مانده است.

## ۳. اصلاحات کلیدی R4

خلاصهٔ R4: مصرف `raw/episodes.jsonl` در analysis دیگر به ترتیب/پیوستگی رکوردها وابسته نیست؛ utilityها ابتدا با کلید کامل episode ذخیره و پس از احراز exact coverage مصرف می‌شوند. fixture تست audit بدون D12 اصلاح شد. رزرو output از ساخت زیرشاخه‌ها جدا شد و مسیرهای شکست پس از رزرو تا حد امکان به finalization مشترک می‌رسند. خروجی‌های JSON/CSV با write atomic منتشر می‌شوند و `artifact_validity` صراحت می‌کند که آیا مصنوعات تحلیلی قابل مصرف‌اند. کنترل RNG اکنون cell map، entropy ordering و بازسازی validator-side مستقل از helperهای generation را نیز شامل می‌شود.

فهرست اصلاحات زیرمجموعهٔ R3 که در R4 حفظ شده‌اند:

1. مسیر geometric/no-audit دیگر audit delay را برای `timing=not_applicable` محاسبه نمی‌کند و action ممنوعهٔ `D12` در چنین مسیرهایی با خطای صریح متوقف می‌شود.
2. visible packet باید action history را دقیقاً برای زمان‌های `0..t-1` پوشش دهد؛ gap، duplicate، truncation و missing feedback/audit مورد انتظار reject می‌شود.
3. feedback رسیده باید دقیقاً با ordinary action متناظر سازگار باشد و audit رسیده باید request متناظر و delay دقیق همان row را داشته باشد.
4. در حالت no-audit، وجود audit request یا audit message در history قانونی نیست.
5. برابری visible/action histories دیگر با truncation ناشی از `zip` به‌عنوان equality پذیرفته نمی‌شود.
6. dependency lock باید دقیقاً شامل سه pin مستقیم فریزشده باشد؛ پذیرفتن دایرکتوری موجود/خالی یا pinهای اضافی/ناقص مجاز نیست.
7. output path باید انحصاری و از پیش‌موجود نباشد. preregistration و manifest پیش از ساخت output validate می‌شوند.
8. ماتریس timing/channel و نگاشت‌های RNG با ثابت‌های مستقل فریزشده قبل از execution validate می‌شوند.
9. کامل‌بودن ماتریس evidence در raw generation و analysis control می‌شود: episode keyهای performance، کنترل‌های placebo/invariance، pairهای NSYM و هشت حالت geometric باید دقیقاً مطابق expected matrix باشند؛ missing، unexpected یا duplicate record شکست است.
10. failure registry علت‌ها را هنگام کشف و پیش از interpretation نگه می‌دارد. مسیرهای exception نیز علت، stage و evidence را ثبت می‌کنند و خروجی ایجادشده از finalization مشترک عبور می‌کند.
11. classification fallback در invalid/stopped run فقط علت‌های شناخته‌شده را منتشر می‌کند؛ هیچ contrast/CI یا برچسب علمی جدیدی پس از STOP محاسبه نمی‌شود.
12. شناسه‌های geometric/oracle در identifiability اصلاح شده‌اند: `geometric3_diagnostic` در decision سوم استفادهٔ واقعی دارد و `oracle_best` صرفاً مرجع تحلیلی و نه policy اجرایی است. تصمیم منتور دربارهٔ مرز placebo/اطلاعات متمایزکننده همچنان باز است.
13. pytest default scope طوری محدود شده است که تست‌های `performance_noise` و `simulation` بدون مجوز صریح اجرا نشوند. negative runner tests مسیر generation را block می‌کنند.
14. contradictionهای calibration test برطرف شده‌اند: overlap با مرز `[C*-delta_cal,C*+delta_cal]` و تماس دقیق با خارج هر دو `CALIBRATION-UNCERTAIN` هستند.

## ۴. قراردادهای حفظ‌شده

- RNG همچنان NumPy `2.2.6`، PCG64DXSM، public seed `20261221` و entropy order فریزشده است.
- هیچ stream identifierی شامل arm، policy، mirror یا hidden outcome نیست.
- eta بین paired informative/placebo مشترک و R فقط از stream مستقل `placebo_R` است.
- provenance واقعی evaluator-side با شناسه‌های مستقل بازسازی‌شده مقایسه می‌شود و missing/duplicate audit message fail است.
- integrity controls و performance evidence پیش از paired differences، CI، calibration و هر برچسب علمی کامل می‌شوند.
- خروجی‌های confirmatory فقط پس از `CALIBRATION-PASS` نوشته می‌شوند.

## ۵. خروجی مورد انتظار هنگام اجرای آینده

`runner.run_all` در صورت اجرای صریح ساختار قرارداد را تولید می‌کند، از جمله `protocol/`، `rng/manifest.json`، `raw/`، `analysis/`، `logs/run.log`، `logs/run_status.json` و `manifest/sha256_manifest.json`. در run نامعتبر یا stopped، `classification.json` وضعیت علت‌ها را با برچسب‌های null منتشر می‌کند و performance interpretation غایب یا null می‌ماند؛ با صفر synthetic پر نمی‌شود.

## ۶. محدودیت‌های صادقانه

- صحت R4 هنوز توسط mentor audit تأیید نشده است.
- compile/pyflakes evidence صحت runtime، correctness آماری یا readiness for execution را ثابت نمی‌کند.
- هنوز هیچ اجرای تست، simulation، pilot یا evaluation مجاز نیست.
- این پیاده‌سازی هیچ ادعایی دربارهٔ هوشمندی، انتقال دانش، profitability یا توانایی MarketZero ایجاد نمی‌کند.
- FMRB-4 همچنان `INCONCLUSIVE` است.
