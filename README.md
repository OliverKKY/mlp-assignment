# Report: Vliv hloubky a šířky MLP na klasifikaci MNIST

## 1. Cíl
Cílem bylo zjistit, jak změna hloubky a šířky plně propojené neuronové sítě ovlivní přesnost klasifikace datasetu MNIST.

## 2. Metodika
Experiment byl proveden ve skriptu `nn_size_test.py`.

* Model: `FlexibleMLP` s ReLU aktivací
* Dataset: MNIST
* Normalizace: `((0.1307,), (0.3081,))`
* Optimizer: Adam
* Learning rate: `0.001`
* Batch size: `64`
* Epochs: `5`

Testované konfigurace:

* Hloubka: `1, 2, 3, 4`
* Šířka: `1, 2, 3, 4, 8, 16, 32, 512`

Celkem bylo otestováno `32` modelů.

## 3. Výsledky

### Přesnost podle architektury
![Accuracy heatmap](1_heatmap_accuracy.png)

### Čas trénování podle architektury
![Time heatmap](2_heatmap_time.png)

### Počet parametrů vs. přesnost
![Parameters vs accuracy](3_params_vs_accuracy.png)

### Matice záměn nejlepší konfigurace
![Confusion matrix](4_best_model_confusion_matrix.png)

### Predikce nejmenšího modelu
![Smallest model predictions](5_smallest_model_viz.png)

## 4. Hlavní pozorování

* Nejsilnější vliv na přesnost má šířka sítě.
* Velmi úzké modely se šířkou `1-4` mají nízkou přesnost.
* Od šířky `8` přesnost výrazně roste.
* Vliv hloubky je menší než vliv šířky.
* U širších sítí už další zvyšování kapacity přináší menší zlepšení.

Příklady z heatmapy:

* `Depth=1, Width=1` dosahuje `33.1 %`
* `Depth=4, Width=1` dosahuje `11.3 %`
* nejlepší nalezená konfigurace `Depth=3, Width=512` dosáhla `98.05 %`

Čas trénování se v tomto experimentu pohyboval přibližně mezi `10.5 s` a `12.3 s`.

## 5. Omezení

* každý model byl spuštěn jen jednou,
* experiment běžel pouze `5` epoch,
* nejlepší architektura byla vybírána podle testovací sady,
* nebyla použita validační sada.

Proto je vhodné výsledky brát hlavně jako srovnání trendů, ne jako přesné finální benchmarky.

## 6. Závěr
Experiment ukázal, že pro MLP na MNIST je v tomto nastavení důležitější šířka než hloubka. Samotné přidávání vrstev bez dostatečné šířky nepomáhá, zatímco širší modely dosahují výrazně lepších výsledků.

Je také potřeba počítat s tím, že heatmapa přesnosti nemusí při každém běhu vyjít úplně stejně, protože trénování není zcela deterministické a malé rozdíly mezi běhy jsou normální.

Neformální poznámka:
Zajímavý je i nejhorší výsledek `11.3 %`, který je mírně vyšší než intuitivně očekávaných `10 %` při náhodném hádání jedné z deseti tříd.
