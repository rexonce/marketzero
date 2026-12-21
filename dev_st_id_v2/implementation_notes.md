# یادداشت پیاده‌سازی DEV-ST-ID-v2 — نسخهٔ R2

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
پیش‌ثبت فریزشده: `e67bce8b09e77290755a5941e57bb94c428b9c40975166509ca63c7f35f01f36`  
مانفیست فریز: `643ea7a9fe8ebe4cf44dd0f9471a03f2e55d5c3a53fe4ddd123f831dc1b964d9`

## ۱. وضعیت اجرا

این فضای کاری نسخهٔ اصلاحی R2 است و شامل پیاده‌سازی، کد تست، قفل وابستگی، سند تطابق، گزارش تغییرات R1→R2 و مانفیست هش است. نسخهٔ R1 در آرشیو مستقل قبلی و تاریخچهٔ git حفظ شده است. طبق مجوز:

- هیچ تست واحدی اجرا نشده است.
- هیچ نمونهٔ تصادفی performance تولید نشده است.
- هیچ simulation، pilot یا evaluation اجرا نشده است.
- هیچ evidence تاریخی یا پروتکل فریزشده‌ای تغییر نکرده است. بنابر دستور مستقیم مالک، revision کد در مخزن برای بازبینی ثبت/push می‌شود؛ این override مالک بر ممنوعیت repository modification منتور است، اما هیچ مجوز اجرایی ایجاد نمی‌کند.
- هیچ دادهٔ مالی، credential یا trading involvement وجود نداشته است.

تنها بررسی‌های انجام‌شده، تحلیل ایستای syntax با `py_compile` و بررسی ایستای import/نام‌ها با `pyflakes` بوده است؛ هر دو بدون خروجی خطا بودند. این بررسی‌ها execution آزمایش یا تست محسوب نشده‌اند.

## ۲. نگاشت معماری به اجزای فریزشده

- `src/environment.py`: تعریف افق، actionها، وضعیت پنهان، کیفیت‌ها، زمان‌بندی رسیدن feedback/audit، ساختار legal visible history و محاسبهٔ oracle تحلیلی.
- `src/world_generator.py`: ساخت جداگانهٔ hidden state/cellهای ماتریس در سمت evaluator، بدون ورود به packet سیاست.
- `src/noise_oracle.py`: قرارداد RNG با `NumPy PCG64DXSM` و نسخهٔ فریزشدهٔ `2.2.6`، نگاشت‌های عددی purpose/family/timing/cell/replicate/channel، ماتریس `12x4 float64`، دنبالهٔ eta در ترتیب درخواست audit، R و بازسازی provenance.
- `src/policies.py`: فقط سیاست‌های مجاز فریزشده؛ هیچ مرجع حافظه‌ای یا سیاست مستثنی‌شده‌ای پیاده‌سازی نشده است.
- `src/harness.py`: ساخت visible packet، اعتبارسنجی schema پیش از تماس با policy، ثبت action/feedback/audit، جداسازی policy action از applied action و fixture فساد behavioral control.
- `src/evaluator.py`: تولید raw evidence ماتریس ارزیابی، coupled paired arms، ثبت provenance واقعی پیام‌ها، کنترل NSYM، noiseless geometric و validator-side provenance reconstruction؛ contrast/CI در این ماژول و پیش از integrity ساخته نمی‌شود.
- `src/integrity.py`: whitelist schema، ممنوعیت کلیدهای hidden/provenance/seed/RNG، کنترل بازسازی float64، tolerance گردکردن و comparator مسیرها.
- `src/statistical_rules.py`: قاعدهٔ دقیق `mean +/- 1.96*s_D/sqrt(n)` با `ddof=1`، direction/magnitude با `delta=0.25` و calibration حول `C*=1.5559808476` با `delta_cal=0.10`.
- `src/artifacts.py`: تولید فرمت‌های خروجی قرارداد، history subsample، hash manifest بدون self-hash و finalization مشترک.
- `src/runner.py`: تنها نقطهٔ اجرای صریح. import ماژول هیچ آزمایشی را اجرا نمی‌کند؛ `run_all` فقط با فراخوانی مستقیم و پس از مجوز اجرا قابل استفاده است.

## ۲.۱ خلاصهٔ اصلاحات ممیزی R1

نگاشت کامل شناسه‌های A-01 تا A-06 در `audit_r1_to_r2_change_report_fa.md` آمده است. مهم‌ترین تغییرها: گیت‌بندی integrity/calibration پیش از انتشار برچسب، provenance مستقل و کامل، جمع‌آوری هم‌زمان علت‌ها، قفل digest ورودی، مسیر output انحصاری، مقایسهٔ مستقیم مرز calibration در مقیاس C، و تفکیک زمان‌ها بر اساس policy/arm.

## ۳. تطابق‌های کلیدی قرارداد

### RNG و coupling

- ترتیب entropy دقیقاً `[public_seed, purpose_id, family_id, timing_id, cell_id, replicate_id, noise_channel_id]` است.
- هیچ stream identifierی شامل arm، policy، mirror یا hidden outcome نیست.
- epsilon کامل potential-outcome برای همهٔ actionهای ordinary و همهٔ زمان‌ها یک بار در هر replicate/cell تولید و بین armها و policyهای همان replicate مشترک است.
- etaها از یک stream مشترک و به ترتیب audit-request order تولید می‌شوند؛ برای paired informative/placebo همان eta استفاده می‌شود.
- R فقط از stream مستقل `placebo_R` و یک بار در هر paired replicate تولید می‌شود.
- noiseهای performance، integrity fixture و history metadata با purposeهای جدا از هم separated هستند.

### legal history و جداسازی اطلاعات

- policy فقط packet شامل context عمومی، actionهای قبلی قابل‌مشاهده، feedback رسیده، audit رسیده و budget دریافت می‌کند.
- feedback انتخاب زمان `t` قبل از decision زمان `t+1` وارد history می‌شود، نه قبل از آن.
- audit درخواست‌شده در زمان `t` در زمان `t+d` و قبل از decision همان index وارد history می‌شود؛ برای late رسیدن در داخل افق رخ نمی‌دهد.
- packet پیش از policy با whitelist دقیق key و type validation بررسی می‌شود.
- packet قبل از تحویل به policy deep-copy می‌شود تا context عمومی اشتراکی قابل‌جهت‌دهی یا mutation نباشد.

### placebo و provenance

- validator شناسهٔ کامل stream و draw index مورد انتظار را مستقل از مختصات قرارداد بازسازی می‌کند.
- منشأ مصرف واقعی هر پیام informative/placebo و R به‌صورت evaluator-side ثبت و با شناسه‌های مستقل مقایسه می‌شود؛ `shared_eta` فرض نیست.
- برای هر بازو، پیام recorded با reconstructed مقایسه می‌شود و پیام missing/duplicate به‌جای skip، fail است.
- اختلاف `(Z_I-Z_P)-0.6*(s_m-R)` با tolerance مبتنی بر `8*epsilon64*max(...)` کنترل می‌شود.
- NaN/nonfinite، eta provenance ناهماهنگ، R provenance ناقص یا residual خارج tolerance fail است.

### کنترل‌های integrity

- schema positive control: تزریق key غیرمجاز باید پیش از ورود به policy reject شود.
- behavioral positive control: fixture مستقل AT-target با corruption در `t=1` باید mismatch همان زمان را گزارش کند.
- clean coupled negative control: fixture بدون corruption نباید divergence ایجاد کند.
- placebo provenance control: بازسازی جبری و provenance باید pass شود.
- در performance rows نیز pre-differential-information invariance برای paired informative/placebo ثبت می‌شود.
- ابتدا raw episode/history/provenance/invariance evidence و همهٔ کنترل‌های integrity تکمیل می‌شوند و همهٔ علت‌های شکست هم‌زمان حفظ می‌شوند. فقط پس از `integrity=PASS` اختلاف‌ها، CIها و calibration از raw episodes ساخته می‌شوند. reference table، contrast summary، geometric/oracle analysis و برچسب‌های direction/magnitude فقط پس از `CALIBRATION-PASS` نوشته می‌شوند؛ در غیر این صورت performance interpretation کاملاً skip می‌شود.

## ۴. تعبیرهای عملیاتی غیرمؤثر بر نتیجهٔ علمی

این موارد برای operationalize کردن مشخصات انتخاب شده‌اند و تصمیم confirmatory را تغییر نمی‌دهند:

1. در AT/N0، چون rho physically irrelevant است و در cell performance وجود ندارد، rho صرفاً برای provenance با parity replicate دقیقاً متوازن می‌شود. این مقدار در estimand وارد نمی‌شود.
2. «first information time» در `raw/invariance.csv` به معنای نخستین اطلاعات **differential بین دو بازوی paired** است. ordinary feedback مشترک، چون در هر دو بازو یکسان وارد history می‌شود، نمی‌تواند خودش arms را از هم جدا کند.
3. برای N0 هیچ contrast تشخیصی اختصاصیِ جدید اختراع نشده است؛ رفتار negative control از raw episodes/action history قابل بازرسی است و فقط contrastهای مستند در زبان estimand فریزشده emit می‌شوند.
4. سیاست‌های فریزشدهٔ فعلی حداکثر یک audit request دارند، ولی noise oracle دنبالهٔ کامل 12 eta draw در request order را پشتیبانی می‌کند.
5. در noiseless geometric، epsilon/eta صفرِ fixture است و هیچ Monte Carlo یا performance replicate نیست؛ این همان استثنای noiseless فریزشده است.
6. tie ordering در geometric از ترتیب قطعی جفت‌ها و global tie order پیروی می‌کند. در هشت حالت پایهٔ noiseless فریزشده tie مؤثر رخ نمی‌دهد.

یک ابهام تفسیری ممیزی R1 همچنان عمداً حل‌نشده باقی است: مرز «استفاده از مشاهدهٔ placebo بی‌اطلاع» و «استفاده از اطلاعات متمایزکننده» با عنوان `MENTOR_DECISION_REQUIRED` معلق مانده و در R2 هیچ تعریف موفقیت جدیدی جایگزین نشده است. الزام نوع integer/null و تفکیک policy/arm اصلاح شده است. نکتهٔ documentary این است که متن byte-frozen preregistration همچنان status داخلیِ `FREEZE_CANDIDATE_NOT_FROZEN` را دارد، چون تغییر آن متن hash فریز را باطل می‌کرد؛ وضعیت freezing فقط از `prereg/freeze_manifest.json` با `status=FROZEN` و AUTH-001 اثبات می‌شود. runner این manifest را در کنار preregistration کپی و digest آن را در `source_lock.json` ثبت می‌کند.

## ۵. خروجی مورد انتظار هنگام اجرای آینده

`runner.run_all` در صورت اجرای صریح، ساختار قرارداد را تولید می‌کند:

- `protocol/preregistration.json`
- `protocol/source_lock.json`
- `rng/manifest.json`
- `raw/episodes.jsonl`
- `raw/paired_differences.jsonl`
- `raw/integrity_controls.jsonl`
- `raw/invariance.csv`
- `raw/history_subsample.jsonl`
- `analysis/reference_table.csv`
- `analysis/contrast_summary.json`
- `analysis/calibration.json`
- `analysis/classification.json`
- `logs/run.log`
- `manifest/sha256_manifest.json`

`raw/placebo_provenance.jsonl` نیز به‌عنوان evidence تکمیلی provenance نوشته می‌شود. خروجی‌های محاسبه‌نشده با صفر synthetic پر نمی‌شوند؛ در صورت invalid/stopped run یا absent می‌مانند یا null گزارش می‌شوند.

## ۶. محدودیت‌های صادقانه

- صحت implementation R2 هنوز توسط mentor audit تأیید نشده است؛ R1 رسماً `CHANGES_REQUIRED` بود.
- هیچ execution evidence وجود ندارد، چون اجرای تست/آزمایش هنوز مجاز نیست.
- این پیاده‌سازی هیچ ادعایی دربارهٔ هوشمندی، انتقال دانش، profitability یا توانایی MarketZero ایجاد نمی‌کند.
- FMRB-4 همچنان `INCONCLUSIVE` است.
