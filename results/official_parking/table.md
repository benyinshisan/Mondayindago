# Official Parking reproduction (pretrained agent + surrogate)

| Method | Failures / 100 | Mean ± s.d. per 10 seeds | Input coverage | Input entropy | Output coverage | Output entropy | Ratio vs sampling |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 4 | 0.40 ± 0.52 | 0.500 | 0.000 | 1.000 | 0.811 | 0.22x |
| sampling | 18 | 1.80 ± 1.48 | 0.500 | 0.000 | 0.500 | 0.000 | 1.00x |
| hc_saliency_rnd | 1 | 0.10 ± 0.32 | 0.500 | 0.000 | 0.500 | 0.000 | 0.06x |
| hc_saliency_failure | 20 | 2.00 ± 0.94 | 1.000 | 0.722 | 0.500 | 0.000 | 1.11x |
| ga_saliency_rnd | 5 | 0.50 ± 0.53 | 0.500 | 0.000 | 0.500 | 0.000 | 0.28x |
| ga_saliency_failure | 16 | 1.60 ± 1.07 | 0.500 | 0.000 | 0.500 | 0.000 | 0.89x |
