# گزارش تغییرات R1 → R2 در پاسخ به ممیزی AUTH-002

این سند فقط گزارش تغییر کد است؛ هیچ تست، تولید نمونهٔ تصادفی، simulation، pilot یا evaluation اجرا نشده است. تنها بررسی‌های انجام‌شده `py_compile` و `pyflakes` ایستا بوده‌اند.

## A-01 — ترتیب کنترل‌ها و انتشار نتیجه

**تغییر:** مسیر runner بازطراحی شد. ابتدا raw episode/history/invariance/provenance evidence برای همهٔ ردیف‌ها تولید می‌شود، سپس همهٔ fixtureها و شکست‌های performance/NSYM جمع‌آوری و وضعیت integrity تعیین می‌شود. `analyze_performance_rows` فقط پس از `integrity == PASS` فراخوانی می‌شود.

**تغییر:** contrastها و CIها دیگر هنگام تولید episode محاسبه نمی‌شوند؛ پس از integrity از `raw/episodes.jsonl` خوانده و ساخته می‌شوند. `analysis/contrast_summary.json`، `analysis/reference_table.csv`، تحلیل geometric/oracle و برچسب‌های direction/magnitude فقط پس از `CALIBRATION-PASS` نوشته می‌شوند. در `CALIBRATION-FAIL` یا `CALIBRATION-UNCERTAIN` فقط `calibration.json` و classification تهی/بدون برچسب نتیجه باقی می‌ماند.

**تغییر:** contrast تأییدی فقط در `AT_TARGET_AUDIT1` نام `primary_informative_minus_placebo` دارد؛ در سایر ردیف‌های informative-vs-placebo همان ساختار با نام `diagnostic_informative_minus_placebo` ثبت می‌شود تا تأییدی جلوه نکند.

## A-02 — اثبات منشأ placebo

**تغییر:** برای هر پیام audit در harness، منشأ مصرف واقعی و غیرقابل‌مشاهده برای policy شامل `eta_stream_id`، `eta_draw_index`، `r_stream_id` و `r_draw_index` ثبت می‌شود. این فیلدها وارد visible packet نمی‌شوند.

**تغییر:** validator دیگر `shared_eta=True` را فرض نمی‌کند. شناسهٔ کامل stream و draw index مورد انتظار را مستقل از مختصات قرارداد می‌سازد و با رکورد واقعی هر دو بازو و R مقایسه می‌کند. عدم تطابق cell/replicate/draw/channel، رکورد مفقود یا تکراری و reconstruction مفقود fail است.

**تغییر:** در performance، اگر پیام informative یا placebo مفقود/تکراری باشد، زوج کنترل حذف نمی‌شود بلکه رکورد provenance با `pass=false` و علت `missing_or_duplicate_audit_message` نوشته می‌شود. پیام late نیز در artifact سمت validator باقی می‌ماند، هرچند به دلیل خارج‌افق‌بودن به policy نمی‌رسد.

## A-03 — علت‌های هم‌زمان، اولویت و مسیر توقف

**تغییر:** بازگشت زودهنگام fixture حذف شد. همهٔ کنترل‌ها پس از تولید raw evidence اجرا و علت‌های fixture، provenance، invariance و NSYM با هم جمع‌آوری می‌شوند. انتخاب وضعیت اصلی علت‌های دیگر را حذف نمی‌کند؛ همه در `failure_causes` باقی می‌مانند.

**تغییر:** اولویت صریح `LEAKAGE-INVALID > PROTOCOL-INVALID > INCONCLUSIVE-HARNESS` پیاده‌سازی شد. کلاس `LeakageViolation` برای شاهد مستقل آینده وجود دارد؛ رد ورودی ممنوع پیش از policy به‌خودی‌خود leakage محسوب نمی‌شود.

**تغییر:** مسیر پایانی مشترک برای runهای ایجادشده log، `run_status.json` و manifest نهایی بدون self-hash می‌سازد. خطاهای schema به `PROTOCOL-INVALID` و خطاهای غیرمنتظره به `INCONCLUSIVE-HARNESS` نگاشت می‌شوند.

## A-04 — زمان‌های شناسایی‌پذیری و اعتبارسنجی history

**تغییر:** `identifiability_report` اکنون زمان‌ها را به تفکیک policy و arm/condition و فقط با مقدار integer یا null گزارش می‌کند. زمان scheduled late (`12`) از عدم تحویل در افق جدا شده است.

**تغییر:** اعتبارسنجی visible packet اکنون وجود D12 متناظر، عدم تکرار پیام، تأخیر audit، تطابق feedback با action ثبت‌شده و کامل‌بودن feedback رسیده را کنترل می‌کند. harness تأخیر دقیق ردیف فعال (`3/6/12`) را به validator می‌دهد، بنابراین پیام با تأخیر مجاز اما متفاوت از ردیف جاری reject می‌شود.

**تغییر:** first differential information time برای paired auditها از نخستین تفاوت واقعی محتوای پیام‌ها ساخته می‌شود؛ اگر دو پیام exactly identical باشند، صرف delivery آن‌ها پایان invariance نیست.

**تغییر:** در performance pre-information invariance علاوه بر actionها، برابری visible historyهای قانونی قبل از ورود اطلاعات differential بررسی می‌شود. در NSYM نیز برابری کامل visible inputهای زوج coupled ثبت و برای pass لازم شده است. ترتیب پیمایش NSYM به replicate بیرونی/cell داخلی اصلاح شد تا block numeric حفظ شود.

**تعلیق عمدی:** ابهام `MENTOR_DECISION_REQUIRED` دربارهٔ مرز «استفاده از مشاهدهٔ بی‌اطلاع placebo» و «استفاده از اطلاعات متمایزکننده» حل نشده است. R2 تعریف موفقیت جدیدی جایگزین نکرده و در گزارش، این ابهام صریح باقی مانده است؛ فقط الزام نوع integer/null و تفکیک policy اصلاح شده است.

## A-05 — قفل ورودی و حفاظت از شواهد قبلی

**تغییر:** پیش از ایجاد یا نوشتن output، digest فایل preregistration باید دقیقاً با هش مصوب `e67bce...` و digest freeze manifest با `643e...` مطابقت داشته باشد. نبود یا ناهماهنگی این فایل‌ها run را قبل از تولید داده متوقف می‌کند.

**تغییر:** dependency lock باید موجود باشد، همهٔ خطوط pin دقیق داشته باشد و `numpy==2.2.6` را شامل شود. زنجیرهٔ اعتماد کامل implementation/dependency همچنان نیازمند فریز مستقل آینده است و در این نسخه ادعا نشده است.

**تغییر:** مسیر output باید تازه و انحصاری باشد. اگر مسیر قبلاً هر فایل یا شیئی داشته باشد، runner پیش از تغییر حتی یک فایل با `FileExistsError` متوقف می‌شود.

## A-06 — مرز تصمیم کالیبراسیون

**تغییر:** تصمیم کالیبراسیون دیگر پس از تفریق `C_star` در مقیاس خطا انجام نمی‌شود. انتهای CI مستقیماً با مرزهای از پیش تعیین‌شدهٔ `C_star ± 0.10` در مقیاس C مقایسه می‌شود. تماس دقیق از داخل یا خارج `CALIBRATION-UNCERTAIN` می‌ماند و هیچ tolerance علمی یا آستانهٔ جدیدی اضافه نشده است.

**تغییر:** کد تست برای تماس دقیق هر دو مرز، نقاط مجاور داخل/خارج و FAIL کامل نوشته شده است؛ اجرا نشده است.

## اصلاحات تکمیلی ممیزی

- ماژول `statistics.py` به `statistical_rules.py` تغییر نام داد تا با کتابخانهٔ استاندارد Python برخورد نکند.
- تست‌های noise oracle به دو دستهٔ static و `performance_noise` جدا شدند؛ تست‌های performance با marker جدا هستند.
- تست import runner به بررسی AST تبدیل شد تا فراخوانی top-level واقعی `run_all` را رد کند، نه اینکه فقط موفقیت import را بسنجد.
- assertionهای float دقیق در تست environment به `pytest.approx` تبدیل شدند.
- کد تست منفی برای provenance stream/draw اشتباه، R مفقود، reconstruction مفقود، پیام missing، audit بدون request، تأخیر اشتباه، feedback missing/ناهماهنگ، مسیر output موجود، preregistration نامعتبر، اولویت علت‌ها و calibration fail اضافه شد؛ هیچ‌کدام اجرا نشده‌اند.
- نقش ردیف geometric اکنون در خروجی row result حفظ می‌شود.

## عدم اجرا و وضعیت علمی

هیچ runtime correctness، implementation freeze، experiment execution یا نتیجهٔ علمی جدیدی ادعا نمی‌شود. FMRB-4 همچنان `INCONCLUSIVE` است و این تغییرات فقط اصلاح ابزار سنجش DEV-ST-ID-v2 هستند.
