# گزارش نگاشت ممیزی R7 به اصلاحات R8 — DEV-ST-ID-v2

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
این سند فقط اصلاحات محدود اعتبارسنجی classification و تست‌های وابسته را توضیح می‌دهد. هیچ test execution، random sample generation، simulation، pilot، evaluation execution، implementation freeze یا official validation انجام نشده است.

## R7-01 — مقایسهٔ payload جایگزین اعتبارسنجی مستقل وضعیت شده بود

**وضعیت ادعایی R8:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/runner.py` ترتیب منطقی `classification_file_valid` بازنویسی شد:

1. خواندن و parse کردن classification؛
2. کنترل ساختار و نوع فیلدهای الزامی؛
3. کنترل سازگاری با `expected_status`؛
4. کنترل سازگاری `failure_causes` و `failure_evidence` با registry؛
5. کنترل invariantهای مسیر موفق/نامعتبر؛
6. در پایان مقایسهٔ expected payload با مقایسهٔ بازگشتی حساس به نوع.

برای `COMPLETED` اکنون همهٔ موارد زیر اجباری است:

- وجود `expected_payload`؛
- `integrity == "PASS"`؛
- `analysis_outputs_valid is True` با نوع واقعی bool؛
- خالی بودن `failure_causes` و `failure_evidence`؛
- dict بودن `identifiability`، `timing` و `structural_status`؛
- معتبر بودن مقدار `direction` و `magnitude` در مجموعهٔ برچسب‌های مصوب؛
- تطابق type-sensitive فایل با payload مورد انتظار.

برای وضعیت نامعتبر:

- `analysis_outputs_valid is False` با نوع واقعی bool؛
- null بودن برچسب‌های تفسیری؛
- nonempty بودن علت‌های شکست؛
- تطابق `integrity` با نوع شکست؛ برای failure صرف calibration، مقدار `integrity` همچنان `PASS` است و با شکست integrity اشتباه گرفته نمی‌شود؛
- تطابق علت‌ها و شواهد با registry جاری.

`json_type_sensitive_equal` اضافه شد تا برابری‌های پایتونی مانند `True == 1` یا `1.0 == 1` در validation پذیرفته نشوند. همین مقایسه برای payload و نیز causes/evidence استفاده می‌شود.

دو تست مستقل اضافه شدند:

- payload موفق‌نما که با terminal state ناسازگار است باید حتی در صورت برابری با expected payload رد شود؛
- مقدار `True` در فیلدی که باید integer `1` باشد نباید با payload مورد انتظار معادل شمرده شود. تست عمداً نشان می‌دهد equality معمول Python این تفاوت را collapse می‌کند.

این تست‌ها اجرا نشده‌اند.

## R7-02 — ناسازگاری امضای تست fallback با validator جدید

**وضعیت ادعایی R8:** اصلاح شد، در انتظار ممیزی مستقل.

در `tests/test_runner_failure_paths.py` monkeypatch تست fallback به شکل زیر اصلاح شد:

```python
lambda path, **kwargs: False
```

بنابراین تست همان مسیر رد شدن classification را هدف می‌گیرد و با keyword argumentهای validator جدید ناسازگار نیست.

## محدودیت‌های باقی‌مانده

- اصلاحات صرفاً implementation-only هستند و runtime correctness را اثبات نمی‌کنند.
- هیچ تست، simulation، pilot یا evaluation اجرا نشده است.
- implementation freeze مجاز نیست.
- تصمیم تفسیری منتور همچنان باز است.
- FMRB-4 همچنان `INCONCLUSIVE` است.
