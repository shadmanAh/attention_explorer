# Attention Explorer

پروژه‌ای برای بررسی و مقایسه Self-Attention و Multi-Head Attention روی دیتاست‌های گراف.

## دیتاست‌های پشتیبانی‌شده
- PubMed, CoraFull, Computer, Photo, CS, Physics
- ogbn-arxiv, ogbn-products

## نصب
```bash
pip install -r requirements.txt
```

## اجرا
```bash
# اجرا روی یک دیتاست خاص
python main.py --dataset pubmed --heads 4 --d_model 64

# اجرا روی همه دیتاست‌ها
python main.py --all_datasets
```

## خروجی
- مقایسه Self-Attention vs Multi-Head Attention
- نمایش ماتریس‌های Q, K, V, Attention Weight
- نمایش ماتریس پیچیدگی (complexity matrix)
- ذخیره نتایج در پوشه `results/`
