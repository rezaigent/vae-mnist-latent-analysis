# VAE Latent Space Analysis on MNIST

تمرین جامع پایان دوره (سوال ۳): پیاده‌سازی یک مدل ساده **Variational Autoencoder (VAE)** با فضای نهفته ۲ بعدی روی دیتاست **MNIST** و بررسی ساختار خوشه‌ها، فاصله بین مراکز کلاس‌ها، درون‌یابی و بصری‌سازی با `PCA` و `t-SNE`.

## ساختار پروژه
* `vae_mnist_analysis.ipynb` / `vae_mnist_analysis.py`: کد آموزش و تحلیل فضای نهفته در Google Colab
* `images/latent_space.png`: نمودار پراکندگی فضای نهفته ۲ بعدی (`mu`) و مراکز کلاس‌ها
* `images/pca_tsne_latent.png`: مقایسه `PCA` و `t-SNE` روی ۳۰۰۰ نمونه اول تست از فضای نهفته
* `images/distance_matrix.png`: ماتریس فاصله اقلیدسی بین مراکز میانگین ارقام ۰ تا ۹
* `images/interpolation.png`: درون‌یابی خطی بین مرکز رقم `0` و مرکز رقم `1`
* `images/morphing_digits.gif`: انیمیشن تغییر شکل تدریجی بین ارقام
* `images/latent_grid.png`: شبکه تصویری تولیدشده از فضای نهفته (`Latent Space Manifold`)
* `README.md`: مستندسازی و جمع‌بندی نتایج

## روش کار
1. **بارگذاری داده و آماده‌سازی:** دریافت دیتاست `MNIST` (آموزش و تست) با `batch_size=128` برای آموزش و `batch_size=256` برای تست و ساخت پوشه `images/`.
2. **معماری و آموزش VAE:** تعریف مدل با فضای نهفته ۲ بعدی (`784 -> 256 -> 2` برای `mu` و `logvar` و بازسازی به `784`)، تابع خطای ترکیبی `BCE + KLD`، بهینه‌ساز `Adam` با نرخ یادگیری `1e-3` و آموزش در ۱۰ ایپاک.
3. **تحلیل و بصری‌سازی:** استخراج بردارهای `mu` روی داده‌های تست، محاسبه میانگین هر کلاس، ماتریس فاصله اقلیدسی بین مراکز، مقایسه `PCA` و `t-SNE`، درون‌یابی و تولید انیمیشن و شبکه فضای نهفته.

## نتایج آموزش
میانگین خطای آموزش در ۱۰ ایپاک به‌صورت پیوسته کاهش یافت:

| Epoch | Avg Loss |
| :--- | :--- |
| 1 | 195.55 |
| 2 | 169.68 |
| 3 | 164.60 |
| 4 | 161.93 |
| 5 | 160.11 |
| 6 | 158.81 |
| 7 | 157.79 |
| 8 | 156.97 |
| 9 | 156.34 |
| 10 | 155.65 |

## خروجی‌های بصری
### انیمیشن تغییر شکل ارقام
![Morphing Digits](https://github.com/rezaigent/vae-mnist-latent-analysis/blob/main/morphing_digits.gif)

### فضای نهفته ۲ بعدی و مراکز کلاس‌ها
![VAE 2D Latent Space](https://github.com/rezaigent/vae-mnist-latent-analysis/blob/main/latent_space.png)

### شبکه تولیدی فضای نهفته
![Latent Space Manifold](https://github.com/rezaigent/vae-mnist-latent-analysis/blob/main/latent_grid.png)

### مقایسه PCA و t-SNE روی فضای نهفته
![PCA vs t-SNE on Latent Space](https://github.com/rezaigent/vae-mnist-latent-analysis/blob/main/pca_tsne_latent.png)

### ماتریس فاصله اقلیدسی بین مراکز کلاس‌ها
![Pairwise Distance Matrix](https://github.com/rezaigent/vae-mnist-latent-analysis/blob/main/distance_matrix.png)

### درون‌یابی بین رقم ۰ و ۱
![Latent Space Interpolation](https://github.com/rezaigent/vae-mnist-latent-analysis/blob/main/interpolation.png)

## برداشت‌ها و محدودیت‌ها
* فشرده‌سازی تصاویر ۲۸×۲۸ به فضای نهفته ۲ بعدی باعث می‌شود برخی دست‌خط‌ها هم‌پوشانی داشته باشند، در حالی که مرزهای محلی در `t-SNE` نسبت به `PCA` خواناتر دیده می‌شوند.
* مسیر درون‌یابی و انیمیشن تغییر شکل نشان می‌دهد دیکودر برای انتقال‌های بینابینی تا حد زیادی پیوسته عمل می‌کند، هرچند در نقاط میانیِ شلوغ یا پرتراکم ممکن است تصویر کمی محو شود.
