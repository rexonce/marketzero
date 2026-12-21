# گزارش نگاشت ممیزی R4 به اصلاحات R5 — DEV-ST-ID-v2

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
منظور از این سند فقط توضیح اصلاحات implementation است. هیچ test execution، random sample generation، simulation، pilot، evaluation execution، freeze یا official validation انجام نشده است.

## R4-01 — تناقض قطعی در تست جدید پوشش تحلیل

**وضعیت ادعایی R5:** اصلاح شد، در انتظار ممیزی مستقل.

در `tests/test_coverage_controls.py` تست قبلی بازنویسی شد:

- fixture اکنون `independent_blocks=2` دارد و بنابراین با شرط حداقل دو مشاهدهٔ `paired_summary` ناسازگار نیست.
- تست دیگر صرفاً وجود contrast را بررسی نمی‌کند.
- دو ورودی complete با ترتیب متفاوت ساخته می‌شوند: یکی ordered و یکی interleaved.
- هر دو از `analyze_performance_row` عبور داده می‌شوند و نتیجه باید از نظر `n_blocks`، مقدار دقیق `mean` contrast و محتوای paired output یکسان باشد.
- شرط frozen حداقل دو مشاهده در `paired_summary` هیچ تغییری نکرده و بودجهٔ واقعی ۸۱۹۲ بلوکی نیز تغییر نکرده است.

## R4-02 — امکان گزارش COMPLETED و exit code صفر پس از شکست نهایی‌سازی

**وضعیت ادعایی R5:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/runner.py`:

- اگر `finalize_run` شکست بخورد، وضعیت بازگشتی دیگر نمی‌تواند `COMPLETED` بماند؛ چنین وضعیتی به `INCONCLUSIVE-HARNESS` تبدیل می‌شود.
- شکست finalization در failure registry با stage صریح `finalization` ثبت می‌شود.
- `artifact_validity` همیشه در مسیر شکست finalization برابر `analysis_outputs_valid=False` و `reason="finalization_error"` است.
- پس از شکست finalization، runner تا حد امکان `analysis/classification.json` و `logs/run_status.json` را با همان وضعیت نامعتبر بازنویسی می‌کند. اگر حتی بازنویسی marker نیز شکست بخورد، خطای آن در فیلد `status_marker_write_error` نتیجهٔ بازگشتی ظاهر می‌شود.
- چون `main` فقط بر اساس `result["status"] == "COMPLETED"` صفر برمی‌گرداند، شکست finalization نمی‌تواند از مسیر عادی CLI به exit code صفر برسد.
- `FileExistsError` فقط زمانی مستقیماً re-raise می‌شود که در stage رزرو اولیهٔ output رخ دهد. شکست‌های FileExists پس از رزرو دیگر finalization مشترک را دور نمی‌زنند و به failure registry می‌رسند.
- تست منفی جدیدی در `tests/test_runner_failure_paths.py` نوشته شد که با monkeypatch کردن `finalize_run`، انتشار manifest را شکست می‌دهد و بررسی می‌کند نتیجه، run_status پایدار و classification هرگز وضعیت موفق/معتبر گزارش نکنند. این تست اجرا نشده است.

## R4-03 — استقلال ناکامل بازسازی شناسه‌های provenance

**وضعیت ادعایی R5:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/integrity.py` تابع مستقل `independent_stream_identifier` اضافه شد که نگاشت‌ها و ترتیب مؤلفه‌ها را مستقیماً بر اساس قرارداد frozen بازسازی می‌کند و هیچ helper تولیدی را فراخوانی نمی‌کند.

در `src/evaluator.py` و fixture مربوط به integrity در `src/runner.py`:

- بازسازی `stream_id` مورد انتظار برای `eta` و `R` دیگر از `noise_oracle.stream_identifier` استفاده نمی‌کند.
- مقادیر عددی eta/R همچنان از reconstruction مستقل validator-side استفاده می‌کنند.
- در `validate_rng_contract_constants` نمونهٔ ایستای جدید با entropy `[20261221,1,4,3,7,6,5]` استفاده می‌شود. چون همهٔ مؤلفه‌ها متمایزند، جابه‌جایی ترتیب مؤلفه‌ها از طریق همان نمونه قابل‌تشخیص است.
- سازگاری generator/validator برای همان نمونهٔ ایستا بررسی می‌شود، اما مسیر validation واقعی دیگر برای ساخت expected provenance به helper تولید وابسته نیست.

هیچ تغییری در seed عمومی، الگوریتم RNG، بودجه، قرارداد streamها یا جداسازی arm/policy/hidden outcome ایجاد نشده است.

## محدودیت‌های باقی‌مانده

- این اصلاحات فقط static implementation correction هستند.
- هیچ runtime correctness اثبات نشده است.
- هیچ تست، simulation یا evaluation اجرا نشده است.
- implementation freeze هنوز مجاز نیست.
- تصمیم تفسیری منتور دربارهٔ مرز placebo و معنای audit scheduled-at-12 همچنان باز است.
- FMRB-4 همچنان `INCONCLUSIVE` است.
