# گزارش نگاشت ممیزی R8 به اصلاح R9 — DEV-ST-ID-v2

شناسهٔ مجوز: `DEV-ST-ID-v2-AUTH-002`  
این سند فقط اصلاح محدود R8-01 را توضیح می‌دهد. هیچ test execution، random sample generation، simulation، pilot، evaluation execution، implementation freeze یا official validation انجام نشده است.

## R8-01 — استثنای membership برای JSON غیررشته‌ای

**وضعیت ادعایی R9:** اصلاح شد، در انتظار ممیزی مستقل.

در `src/runner.py` و پیش از membership در مجموعهٔ برچسب‌های مجاز، نوع `direction` و `magnitude` به‌صورت صریح کنترل شد:

```python
if not isinstance(data["direction"], str) or data["direction"] not in {...}:
    return False

if not isinstance(data["magnitude"], str) or data["magnitude"] not in {...}:
    return False
```

بنابراین JSON خوانا اما نامعتبر با مقادیر list/dict دیگر validator را به `TypeError` تبدیل نمی‌کند و به‌صورت کنترل‌شده `False` بازمی‌گرداند. هیچ `except Exception` گسترده‌ای اضافه نشد.

در `tests/test_runner_failure_paths.py` یک تست پارامتری صرفاً نوشته شد که چهار حالت زیر را با validator واقعی پوشش می‌دهد:

- `direction=[]`
- `direction={}`
- `magnitude=[]`
- `magnitude={}`

در همهٔ حالت‌ها انتظار دقیقاً `False` بدون استثنا است. این تست اجرا نشده است.

تغییری در الگوریتم `json_type_sensitive_equal`، قواعد تشخیص direction/magnitude، اولویت شکست، ساختار `run_all`، `finalize_run`، فرمت manifest، قرارداد آماری، seed، budget، contrast یا threshold انجام نشده است.

## محدودیت‌ها

- اصلاح صرفاً implementation-only است و runtime correctness را اثبات نمی‌کند.
- هیچ تست، simulation، pilot یا evaluation اجرا نشده است.
- implementation freeze مجاز نیست.
- تصمیم تفسیری منتور همچنان باز است.
- FMRB-4 همچنان `INCONCLUSIVE` است.
