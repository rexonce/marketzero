# یادداشت پیاده‌سازی DEV-ST-ID-v2 — نسخهٔ R9

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
پیش‌ثبت فریزشده: `e67bce8b09e77290755a5941e57bb94c428b9c40975166509ca63c7f35f01f36`  
مانفیست فریز: `643ea7a9fe8ebe4cf44dd0f9471a03f2e55d5c3a53fe4ddd123f831dc1b964d9`

## ۱. وضعیت اجرا

این فضای کاری نسخهٔ اصلاحی R9 است. نسخه‌های R1، R2، R3، R4، R5، R6، R7 و R8 در آرشیوهای مستقل و تاریخچهٔ مخزن حفظ شده‌اند و هیچ‌کدام بازنویسی نشده‌اند. در R8 طبق مجوز:

- هیچ unit test یا pytest ای اجرا نشده است.
- هیچ نمونهٔ تصادفی performance تولید نشده است.
- هیچ simulation، pilot، evaluation یا اجرای رسمی انجام نشده است.
- هیچ preregistration، seed، budget، contrast، threshold یا evidence تاریخی تغییر نکرده است.
- هیچ دادهٔ مالی، credential یا trading involvement وجود نداشته است.
- فریز implementation انجام نشده است؛ این نسخه فقط کاندیدای بازبینی است.

تنها بررسی‌های انجام‌شده تحلیل ایستای syntax با `py_compile` و بررسی ایستای نام‌ها/importها با `pyflakes` بوده‌اند و هر دو بدون خطا گزارش شده‌اند. این نتیجه اثبات صحت runtime نیست. تغییر کد طبق دستور مالک برای بازبینی در مخزن push می‌شود؛ این override صرفاً repository versioning است و هیچ مجوز اجرایی ایجاد نمی‌کند.

## ۲. مبنای نسخه

R9 بر پایهٔ R8 و کامیت pushشدهٔ مربوط به آن ساخته شده است. تغییرات اختصاصی R9 محدود به `src/runner.py` و `tests/test_runner_failure_paths.py` است. نگاشت کامل به شناسهٔ ممیزی R8 در `audit_r8_to_r9_change_report_fa.md` آمده است؛ گزارش‌های قبلی نیز برای حفظ lineage در بسته باقی مانده‌اند.

## ۳. اصلاحات کلیدی انباشته تا R9

خلاصهٔ وضعیت انباشته: مصرف `raw/episodes.jsonl` در analysis دیگر به ترتیب/پیوستگی رکوردها وابسته نیست؛ utilityها ابتدا با کلید کامل episode ذخیره و پس از احراز exact coverage مصرف می‌شوند. fixture تست audit بدون D12 اصلاح شد. رزرو output از ساخت زیرشاخه‌ها جدا شد و مسیرهای شکست پس از رزرو تا حد امکان به finalization مشترک می‌رسند. خروجی‌های JSON/CSV با write atomic منتشر می‌شوند و `artifact_validity` صراحت می‌کند که آیا مصنوعات تحلیلی قابل مصرف‌اند. کنترل RNG اکنون cell map، entropy ordering و بازسازی validator-side مستقل از helperهای generation را نیز شامل می‌شود.

فهرست اصلاحات ارثی R2 تا R4 که در R9 حفظ شده‌اند:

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


## ۳.۱ اصلاحات اختصاصی R5 پس از ممیزی R4

1. fixture تحلیل درهم‌ریخته حداقل دو بلوک مستقل دارد و معادل بودن نتیجهٔ تحلیل برای ورودی مرتب و درهم‌ریخته با مقدار دقیق contrast، تعداد بلوک و خروجی paired بررسی می‌شود.
2. موفقیت نهایی فقط پس از اتمام موفق finalization و انتشار manifest معتبر است. در شکست finalization وضعیت بازگشتی هرگز `COMPLETED` نیست، run_status و classification تا حد امکان به حالت نامعتبر بازنویسی می‌شوند و CLI نمی‌تواند مسیر شکست finalization را موفق تلقی کند.
3. `FileExistsError` فقط برای رزرو اولیهٔ مسیر خروجی مستقیماً re-raise می‌شود؛ شکست‌های post-reservation وارد finalization مشترک می‌شوند.
4. شناسه‌های مورد انتظار provenance در evaluator و integrity fixture با `independent_stream_identifier` در validator ساخته می‌شوند، نه helper تولید.
5. نمونهٔ کنترل ایستای entropy/stream-id از مؤلفه‌های متمایز `[20261221,1,4,3,7,6,5]` استفاده می‌کند تا جابه‌جایی ترتیب مؤلفه‌ها قابل‌تشخیص باشد و سازگاری generator/validator فقط در همان کنترل ایستا بررسی شود.


## ۳.۲ اصلاحات اختصاصی R6 پس از ممیزی R5

1. classification مفقود/نامعتبر پیش از ساخت وضعیت نهایی به شکست رسمی `INCONCLUSIVE-HARNESS` تبدیل می‌شود و دیگر نمی‌تواند با `COMPLETED` یا exit code صفر همراه شود.
2. تعیین وضعیت پایانی با `terminal_status` از همهٔ علت‌های ثبت‌شده و با اولویت `LEAKAGE-INVALID`، `PROTOCOL-INVALID`، `INCONCLUSIVE-HARNESS`، سپس calibration انجام می‌شود.
3. در شکست finalization فایل `run.log` نیز best-effort با وضعیت corrected بازنویسی می‌شود و classification نامعتبر با برچسب‌های تفسیری null منتشر می‌شود.
4. تست منفی finalization اکنون مسیر موفق کنترل‌شده را بدون تولید دادهٔ واقعی فراهم می‌کند، `finalize_run` واقعی را حفظ می‌کند و شکست را در لایهٔ `write_hash_manifest` تزریق می‌کند؛ پیش از شکست اثبات می‌شود که run_status اولیه `COMPLETED` بوده است.
5. پیش از رزرو موفق output هیچ marker روی مسیر خروجی نوشته نمی‌شود؛ شکست رزرو فقط در نتیجهٔ بازگشتی گزارش می‌شود.


## ۳.۳ اصلاحات اختصاصی R7 پس از ممیزی R6

1. اعتبارسنجی classification دیگر به وجود کلیدها بسنده نمی‌کند؛ در مسیر دارای payload مورد انتظار، محتوای JSON خوانده‌شده دقیقاً با payload مورد انتظار runner مقایسه می‌شود و در نبود payload، مسیر `COMPLETED` قابل اثبات نیست.
2. برای run نامعتبر، `analysis_outputs_valid=False`، null بودن برچسب‌های تفسیری و تطابق `failure_causes`/`failure_evidence` با registry کنترل می‌شود.
3. علت‌های شناخته‌شده پیش از عملیات I/O ثبت می‌شوند؛ این ترتیب برای integrity controls، placebo provenance، duplicate episode/control keyها، NSYM/geometric records و calibration failure اعمال شده است.
4. تست‌های منفی جدید بدون تولید دادهٔ واقعی بررسی می‌کنند که classification متناقض پذیرفته نشود، علت calibration پس از شکست نوشتن حفظ شود، علت provenance پیش از شکست I/O در registry باشد و نگاشت terminal status به CLI exit code صریح بماند.


## ۳.۴ اصلاحات اختصاصی R8 پس از ممیزی R7

1. ترتیب validator اصلاح شد: ابتدا ساختار و نوع داده، سپس سازگاری با terminal state، علت‌ها و registry و invariantهای موفق/نامعتبر، و فقط در پایان مقایسهٔ با expected payload انجام می‌شود.
2. مقایسهٔ payload و causes/evidence اکنون با `json_type_sensitive_equal` انجام می‌شود تا `True/1` یا `1.0/1` اشتباهاً معادل تلقی نشوند.
3. برای `COMPLETED` وجود payload، `integrity="PASS"`، `analysis_outputs_valid is True`، خالی بودن علت‌ها/شواهد و نوع معتبر برچسب‌های الزامی اجباری است؛ برای run نامعتبر artifact validity باید False و برچسب‌های تفسیری null باشند.
4. امضای monkeypatch تست fallback به `lambda path, **kwargs: False` اصلاح شد و تست‌های مستقل برای ناسازگاری payload با terminal state و حساسیت نوعی اضافه شدند.


## ۳.۵ اصلاح اختصاصی R9 پس از ممیزی R8

پیش از membership در مجموعهٔ برچسب‌های مجاز، string بودن `direction` و `magnitude` کنترل شد تا JSON خوانا با list/dict در این فیلدها به `TypeError` تبدیل نشود و validator تصمیم کنترل‌شدهٔ `False` بدهد. یک تست پارامتری صرفاً نوشته شد که هر چهار حالت `direction=[]`، `direction={}`، `magnitude=[]` و `magnitude={}` را پوشش دهد؛ این تست اجرا نشده است.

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

- صحت R9 هنوز توسط mentor audit تأیید نشده است.
- compile/pyflakes evidence صحت runtime، correctness آماری یا readiness for execution را ثابت نمی‌کند.
- هنوز هیچ اجرای تست، simulation، pilot یا evaluation مجاز نیست.
- این پیاده‌سازی هیچ ادعایی دربارهٔ هوشمندی، انتقال دانش، profitability یا توانایی MarketZero ایجاد نمی‌کند.
- FMRB-4 همچنان `INCONCLUSIVE` است.
