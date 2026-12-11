# Software environment

Versions were not pinned across the whole project. The lists below come from the imports in the code. Known versions: PyTorch 2.9.1 (transformer); Python ≥ 3.10.

## Python

`requirements-python.txt` covers the Python code. `12-pseudotime/code/requirements.txt` pins the exact versions used for that stage.

## R

`R-packages.txt` lists CRAN/Bioconductor packages used by the R scripts. `qvalue` is from Bioconductor. The DeepFeats app (`02-deepfeats_modules/code/deepFeats-master_b0cba36/`) also needs `Rcpp` and a C++ compiler for `igp_cpp.cpp`.
